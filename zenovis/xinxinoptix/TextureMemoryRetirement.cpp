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
// Inspect the first completed invalidation without giving up its ownership.
// No page lock is taken while holding the paging mutex.
bool PagingSystem::peekTextureRetirement(TextureRetirement& token) {
    std::unique_lock<std::mutex> lock(m_mutex);
    while(!m_stagedPages.empty() && m_stagedPages.front().event->query()==CUDA_SUCCESS) {
        auto& pages=m_stagedPages.front().mappings;
        if(pages.empty()){m_stagedPages.pop_front();continue;}
        const auto& head=pages.front();
        const auto p=m_pageTable.find(head.id);
        if(p==m_pageTable.end()) {
            // Bulk invalidation owns disposal or migration, as in the SDK.
            pages.pop_front();continue;
        }
        const auto& current=p->second;
        if(current.generation==head.generation && current.entry==head.page &&
           current.resident && !current.staged) {
            // A cancelled invalidation has no block to retire. The normal
            // restoreMapping path also advances the generation below.
            p->second.inStagedList=false;
            pages.pop_front();continue;
        }
        if(current.generation!=head.generation) {
            // A restore can retain the very same physical block. If it was
            // staged again, only its latest invalidation may release it.
            bool retained=current.entry==head.page;
            if(!retained) {
                for(const auto& list:m_stagedPages) {
                    for(const auto& later:list.mappings)
                        if(later.id==head.id && later.page==head.page && later.generation>head.generation) {
                            retained=true;break;
                        }
                    if(retained)break;
                }
            }
            if(retained){pages.pop_front();continue;}
        }
        token={head,head.generation,current.generation};
        return true;
    }
    return false;
}

// The caller holds this page's exclusion and has reserved its unmap marker.
// Host publication or second-chance restoration can race the initial peek.
bool PagingSystem::claimTextureRetirement(const TextureRetirement& token) {
    std::unique_lock<std::mutex> lock(m_mutex,std::try_to_lock);
    if(!lock || m_stagedPages.empty() || m_stagedPages.front().mappings.empty())return false;
    auto& pages=m_stagedPages.front().mappings;
    const auto& head=pages.front();
    if(head.id!=token.mapping.id || head.page!=token.mapping.page || head.generation!=token.generation)return false;
    const auto p=m_pageTable.find(head.id);
    if(p==m_pageTable.end() || p->second.generation!=token.observed)return false;
    const auto& current=p->second;
    if(token.unmap()) {
        if(!current.staged || !current.inStagedList || current.resident || current.entry!=head.page)return false;
        m_pageTable.erase(p);
    } else if(current.entry==head.page)return false;
    pages.pop_front();
    return true;
}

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
size_t DeviceMemoryManager::setTextureMemoryTarget(size_t bytes,bool growthOnly) {
    std::lock_guard<std::mutex> lock(m_textureMemoryMutex);
    if(!m_tilePool)return 0;
    // Protect even an arena acquired after the sample or by another SDK
    // fill path. Allocation, this check and setMaxSize share the same lock.
    if(growthOnly)bytes=std::max(bytes,size_t(m_tilePool->trackedSize()));
    m_textureTarget.store(bytes,std::memory_order_relaxed);
    m_tilePool->setMaxSize(bytes,false);
    return bytes;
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
    bool stopping=false,pending=false,growthOnly=false;
    uint64_t target=0;
    TextureRetirementStats stats{};
    std::exception_ptr error;
    void maintain(CUstream stream,uint64_t bytes,bool protect=false) {
        auto* memory=loader->getDeviceMemoryManager();
        bytes=memory->setTextureMemoryTarget(bytes,protect);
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
                uint64_t bytes{};bool protect=false;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    wake.wait(lock,[&]{return stopping||pending;});
                    if(stopping)break;
                    bytes=target;protect=growthOnly;pending=false;
                }
                if(usePreparedTextureUploads(loader)) {
                    // Preserve map/unmap ordering on the prepared submitter's
                    // stream. The sentinel coalesces repeated maintenance jobs.
                    enqueuePreparedTextureUpload(loader,~0u,{},[this,bytes,protect](CUstream stream){
                        maintain(stream,bytes,protect);
                    });
                } else if(!protect) maintain(textureUploadStream(loader,requestStream),bytes);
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
    void request(uint64_t bytes,bool protect) {
        std::lock_guard<std::mutex> lock(mutex);
        if(error)std::rethrow_exception(error);
        target=bytes;growthOnly=protect;pending=true;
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
static void requestTarget(void* owner,uint64_t bytes,CUstream stream,bool protect) {
    std::shared_ptr<Retirement> state;
    {std::lock_guard<std::mutex> lock(registryMutex);auto& entry=registry[owner];
        if(!entry)entry=std::make_shared<Retirement>(owner,stream);state=entry;}
    state->request(bytes,protect);
}
void requestTextureMemoryBudget(void* owner,uint64_t bytes,CUstream stream) {
    requestTarget(owner,bytes,stream,false);
}
void requestTextureGrowthLimit(void* owner,uint64_t bytes,CUstream stream) {
    requestTarget(owner,bytes,stream,true);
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
