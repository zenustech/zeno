#include "TextureMemoryRetirement.h"
#include "BatchedTextureUpload.h"
#include "DemandLoaderImpl.h"
#include "Memory/DeviceMemoryManager.h"
#include "PagingSystem.h"
#include "PageMappingsContext.h"
#include <OptiXToolkit/Error/cuErrorCheck.h>
#include <condition_variable>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <algorithm>

namespace demandLoading {
void PagingSystem::stageTextureBudgetPages(std::deque<StagedMapping>& mappings) {
    const auto target=m_deviceMemoryManager->textureMemoryTarget()/m_deviceMemoryManager->getTilePoolArenaSize();
    auto page=m_pageTable.lower_bound(std::max(m_budgetCursor,m_options->numPageTableEntries));
    if(page==m_pageTable.end())page=m_pageTable.lower_bound(m_options->numPageTableEntries);
    unsigned int visited=0;
    while(page!=m_pageTable.end() && visited++<4096 && mappings.size()<64 &&
          getNumStagedPages()<m_options->maxStagedPages &&
          m_pageMappingsContext->numInvalidatedPages<m_options->maxInvalidatedPages-1) {
        const auto id=page->first;auto& value=page->second;++page;m_budgetCursor=id+1;
        const otk::TileBlockDesc block(value.entry);
        if(block.arenaId<target || !value.resident || value.inStagedList || m_deviceMemoryManager->protectedTextureBlock(block))continue;
        mappings.emplace_back(PageMapping{id,0,value.entry},value.generation);
        value.resident=false;value.staged=true;value.inStagedList=true;
        m_pageMappingsContext->invalidatedPages[m_pageMappingsContext->numInvalidatedPages++]=id;
    }
}
void DeviceMemoryManager::setTextureMemoryTarget(size_t bytes) {
    std::lock_guard<std::mutex> lock(m_textureMemoryMutex);
    if(!m_tilePool)return;
    m_textureTarget.store(bytes,std::memory_order_relaxed);
    m_tilePool->setMaxSize(bytes,false);
}
size_t DeviceMemoryManager::trimEmptyTextureArenas() {
    std::lock_guard<std::mutex> lock(m_textureMemoryMutex);
    if(!m_tilePool)return 0;
    const auto released=m_tilePool->trimEmptyTextureTail(m_textureTarget.load(std::memory_order_relaxed),m_textureArenaTiles);
    m_textureBacking.store(m_tilePool->trackedSize(),std::memory_order_relaxed);
    return size_t(released);
}
}

namespace zeno::cluster { namespace {
thread_local void* retirementOwner=nullptr;
class Retirement {
    demandLoading::DemandLoaderImpl* loader;
    CUcontext context{};
    CUstream requestStream{};
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    bool stopping=false,pending=false;
    uint64_t target=0;
    TextureRetirementStats stats{};
    std::exception_ptr error;
    void maintain(CUstream stream,uint64_t bytes) {
        auto* memory=loader->getDeviceMemoryManager();
        memory->setTextureMemoryTarget(bytes);
        // freeStagedPage queries the SDK invalidation event; it never waits
        // for a render. Batched unmap completion owns the actual tile frees.
        if(memory->textureMemoryOverTarget()) {
            retirementOwner=loader;
            try{loader->freeStagedTiles(stream);}catch(...){retirementOwner=nullptr;throw;}
            retirementOwner=nullptr;
        }
        memory->trimEmptyTextureArenas();
        std::lock_guard<std::mutex> lock(mutex);
        stats.backing=memory->getTextureTileMemory();
    }
    void run() noexcept {
        try {
            OTK_ERROR_CHECK(cuCtxSetCurrent(context));
            for(;;) {
                uint64_t bytes{};
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait(lock,[&]{return stopping||pending;});
                    if(stopping)break;
                    bytes=target;pending=false;
                }
                if(usePreparedTextureUploads(loader)) {
                    // Preserve map/unmap ordering on the prepared submitter's
                    // stream. The sentinel coalesces repeated maintenance jobs.
                    enqueuePreparedTextureUpload(loader,~0u,{},[this,bytes](CUstream stream){maintain(stream,bytes);});
                } else maintain(textureUploadStream(loader,requestStream),bytes);
            }
            OTK_ERROR_CHECK(cuCtxSetCurrent(nullptr));
        } catch(...) {
            std::lock_guard<std::mutex> lock(mutex);error=std::current_exception();
        }
    }
public:
    Retirement(void* owner,CUstream stream):loader(static_cast<demandLoading::DemandLoaderImpl*>(static_cast<demandLoading::DemandLoader*>(owner))),requestStream(stream) {
        OTK_ERROR_CHECK(cuCtxGetCurrent(&context));
    }
    ~Retirement() {
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}wake.notify_all();
        if(worker.joinable())worker.join();
        // Prepared jobs capture this object. Drain before its last owner goes.
        if(usePreparedTextureUploads(loader))drainPreparedTextureUploads(loader);
    }
    void request(uint64_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        if(error)std::rethrow_exception(error);
        target=bytes;pending=true;
        if(!worker.joinable())worker=std::thread([this]{run();});
        wake.notify_one();
    }
    TextureRetirementStats snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        if(error)std::rethrow_exception(error);
        return stats;
    }
};
std::mutex registryMutex;
std::map<void*,std::shared_ptr<Retirement>> registry;
}
bool retiringTextureMemory(void* loader){return retirementOwner==loader;}
void requestTextureMemoryBudget(void* owner,uint64_t bytes,CUstream stream) {
    std::shared_ptr<Retirement> state;
    {std::lock_guard<std::mutex> lock(registryMutex);auto& entry=registry[owner];
        if(!entry)entry=std::make_shared<Retirement>(owner,stream);state=entry;}
    state->request(bytes);
}
TextureRetirementStats textureRetirementStats(void* owner) {
    std::shared_ptr<Retirement> state;
    {std::lock_guard<std::mutex> lock(registryMutex);const auto it=registry.find(owner);if(it!=registry.end())state=it->second;}
    return state?state->snapshot():TextureRetirementStats{};
}
void releaseTextureMemoryRetirement(void* owner) {
    std::shared_ptr<Retirement> state;
    {std::lock_guard<std::mutex> lock(registryMutex);const auto it=registry.find(owner);
        if(it==registry.end())return;state=std::move(it->second);registry.erase(it);}
    state.reset();
}
}
