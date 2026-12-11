# Extend the existing private SDK overlay, never the pinned submodule.
function(_zeno_otk_budget_replace variable old new)
    string(FIND "${${variable}}" "${old}" _found)
    if(_found EQUAL -1)
        message(FATAL_ERROR "OTK texture-budget adapter no longer matches: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" _next "${${variable}}")
    set(${variable} "${_next}" PARENT_SCOPE)
endfunction()

function(zeno_otk_texture_budget_compat)
    set(_root "${CMAKE_CURRENT_BINARY_DIR}/otk_sync")
    set(_path "${_root}/src/Memory/DeviceMemoryManager.h")
    file(READ "${_path}" _text)
    string(PREPEND _text "#include <atomic>\n#include <mutex>\n#include <limits>\n")
    _zeno_otk_budget_replace(_text "        return m_tilePool->allocTextureTiles( numBytes );" [=[        std::lock_guard<std::mutex> lock(m_textureMemoryMutex);
        auto block=m_tilePool->allocTextureTiles(numBytes);
        if(block.block.isGood()) {
            if(m_textureArenaTiles.size()<=block.block.arenaId)m_textureArenaTiles.resize(block.block.arenaId+1);
            m_textureArenaTiles[block.block.arenaId]+=block.block.numTiles;
        }
        m_textureBacking.store(m_tilePool->trackedSize(),std::memory_order_relaxed);
        return block;]=])
    _zeno_otk_budget_replace(_text "        // Do not free coalesced white/black tiles" "        std::lock_guard<std::mutex> lock(m_textureMemoryMutex);\n        // Do not free coalesced white/black tiles")
    _zeno_otk_budget_replace(_text "TileBlockHandle bh = TileBlockHandle{ getTileBlockHandle( blockDesc ), blockDesc };" "TileBlockHandle bh = TileBlockHandle{ m_tilePool->getAllocationHandle(blockDesc.arenaId), blockDesc };")
    _zeno_otk_budget_replace(_text "        m_tilePool->freeTextureTiles( blockDesc );" [=[        OTK_ASSERT(blockDesc.arenaId<m_textureArenaTiles.size() && m_textureArenaTiles[blockDesc.arenaId]>=blockDesc.numTiles);
        m_tilePool->freeTextureTiles(blockDesc);
        m_textureArenaTiles[blockDesc.arenaId]-=blockDesc.numTiles;]=])
    _zeno_otk_budget_replace(_text "        return m_tilePool->getAllocationHandle( blockDesc.arenaId );" "        std::lock_guard<std::mutex> lock(m_textureMemoryMutex);\n        return m_tilePool->getAllocationHandle(blockDesc.arenaId);")
    _zeno_otk_budget_replace(_text "        if( !m_tilePool || m_tilePool->trackedSize() < m_tilePool->maxSize() )" "        std::lock_guard<std::mutex> lock(m_textureMemoryMutex);\n        if(textureMemoryOverTarget())return true;\n        if( !m_tilePool || m_tilePool->trackedSize() < m_tilePool->maxSize() )")
    _zeno_otk_budget_replace(_text "    void setMaxTextureTileMemory( size_t maxMemory );" [=[    void setMaxTextureTileMemory( size_t maxMemory );
    void setTextureMemoryTarget(size_t bytes);
    size_t trimEmptyTextureArenas();
    bool textureMemoryOverTarget() const {return m_textureBacking.load(std::memory_order_relaxed)>m_textureTarget.load(std::memory_order_relaxed);}
    size_t textureMemoryTarget() const {return m_textureTarget.load(std::memory_order_relaxed);}
    bool protectedTextureBlock(const otk::TileBlockDesc& block) {
        return getWhiteBlackTileType({getTileBlockHandle(block),block})!=WB_NONE;
    }]=])
    _zeno_otk_budget_replace(_text "return m_tilePool ? m_tilePool->trackedSize() : 0;" "return m_textureBacking.load(std::memory_order_relaxed);")
    _zeno_otk_budget_replace(_text "    std::unique_ptr<TilePool> m_tilePool;" [=[    mutable std::mutex m_textureMemoryMutex;
    std::vector<unsigned int> m_textureArenaTiles;
    std::atomic<size_t> m_textureTarget{std::numeric_limits<size_t>::max()},m_textureBacking{0};
    std::unique_ptr<TilePool> m_tilePool;]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_callbacks/DeviceMemoryManager.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text "void DeviceMemoryManager::setMaxTextureTileMemory( size_t maxMemory )\n{" "void DeviceMemoryManager::setMaxTextureTileMemory( size_t maxMemory )\n{\n    std::lock_guard<std::mutex> lock(m_textureMemoryMutex);")
    _zeno_otk_budget_replace(_text "    uint64_t numArenas = m_tilePool->numAllocations();" "    uint64_t numArenas = m_tilePool->numAllocations();\n    m_textureArenaTiles.resize(size_t(numArenas));\n    m_textureTarget.store(maxMemory,std::memory_order_relaxed);\n    m_textureBacking.store(m_tilePool->trackedSize(),std::memory_order_relaxed);")
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${_root}/include/OptiXToolkit/Memory/MemoryPool.h")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text "    /// Reduce the size of the pool by about rsize, releasing the memory to the OS" [=[    // Caller serializes tile allocations/frees. Counts reach zero only after
    // physical unmaps complete; this path never waits for GPU work.
    uint64_t trimEmptyTextureTail(uint64_t target,const std::vector<unsigned int>& live) {
        std::unique_lock<std::mutex> lock(m_mutex);
        if(!m_allocator || !m_allocator->allocationIsHandle() || !m_suballocator || !m_stagedBlocks.empty())return 0;
        uint64_t released=0;
        while(!m_allocations.empty() && m_allocations.size()*m_allocationGranularity>target) {
            const auto index=m_allocations.size()-1;
            if(index>=live.size() || live[index])break;
            const auto allocation=m_allocations.back();
            m_suballocator->untrack(getArenaStartAddress(index),allocation.size);
            m_allocator->free(allocation.ptr);m_allocations.pop_back();released+=allocation.size;
        }
        return released;
    }

    /// Reduce the size of the pool by about rsize, releasing the memory to the OS]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${_root}/src/PagingSystem.h")
    file(READ "${_path}" _text)
    string(PREPEND _text "#include <atomic>\n")
    _zeno_otk_budget_replace(_text "    bool evictionIsActive() { return m_evictionActive; }" [=[    bool evictionIsActive() { return m_evictionActive; }
    bool hasMapping(unsigned int page) {std::unique_lock<std::mutex> lock(m_mutex);return m_pageTable.count(page)!=0;}]=])
    string(REGEX REPLACE "bool([ \t]+)m_evictionActive" "std::atomic<bool>\\1m_evictionActive" _text "${_text}")
    _zeno_otk_budget_replace(_text "    struct HostPageTableEntry" "    unsigned int m_budgetQuiet=0,m_budgetCursor=0;\n    void stageTextureBudgetPages(std::deque<PageMapping>& mappings);\n    struct HostPageTableEntry")
    _zeno_otk_budget_replace(_text "    unsigned int m_budgetQuiet" [=[    struct StagedMapping : PageMapping {
        uint64_t generation;
        StagedMapping(PageMapping page={},uint64_t serial=0):PageMapping(page),generation(serial){}
    };
    uint64_t m_nextGeneration=0;
    unsigned int m_budgetQuiet]=])
    _zeno_otk_budget_replace(_text "bool               inStagedList;" "uint64_t generation;\n        bool               inStagedList;")
    string(REPLACE "std::deque<PageMapping>" "std::deque<StagedMapping>" _text "${_text}")
    _zeno_otk_write_changed("${_path}" "${_text}")
    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_callbacks/PagingSystem.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text "if( m_evictionActive && getNumStagedPages() < m_options->maxStagedPages" "if( (m_evictionActive || m_deviceMemoryManager->textureMemoryOverTarget()) && getNumStagedPages() < m_options->maxStagedPages")
    _zeno_otk_budget_replace(_text "&& (!zeno::cluster::retainTextureStandby() ||" "&& (m_deviceMemoryManager->textureMemoryOverTarget() || !zeno::cluster::retainTextureStandby() ||")
    string(REPLACE "std::deque<PageMapping>" "std::deque<StagedMapping>" _text "${_text}")
    _zeno_otk_budget_replace(_text "stagedMappings.emplace_back( PageMapping{sp.pageId, sp.lruVal, p->second.entry} );" "stagedMappings.emplace_back(PageMapping{sp.pageId,sp.lruVal,p->second.entry},p->second.generation);")
    _zeno_otk_budget_replace(_text "HostPageTableEntry{entry, true, false, false}" "HostPageTableEntry{entry,true,false,++m_nextGeneration,false}")
    _zeno_otk_budget_replace(_text "    m_pageMappingsContext->filledPages[m_pageMappingsContext->numFilledPages++] = PageMapping{pageId, lruVal, entry};" [=[    // A completed refill supersedes an invalidation queued for its previous
    // mapping. Otherwise pushMappings would publish and immediately clear it.
    for(unsigned int i=0;i<m_pageMappingsContext->numInvalidatedPages;) {
        if(m_pageMappingsContext->invalidatedPages[i]==pageId)
            m_pageMappingsContext->invalidatedPages[i]=m_pageMappingsContext->invalidatedPages[--m_pageMappingsContext->numInvalidatedPages];
        else ++i;
    }
    m_pageMappingsContext->filledPages[m_pageMappingsContext->numFilledPages++] = PageMapping{pageId,lruVal,entry};]=])
    _zeno_otk_budget_replace(_text "        *m = m_stagedPages[0].mappings.front();" "        const auto generation=m_stagedPages[0].mappings.front().generation;\n        *m = m_stagedPages[0].mappings.front();")
    _zeno_otk_budget_replace(_text "        p->second.inStagedList = false;" [=[        // An old staged entry can outlive restore/refill and a later staging
        // of the same page ID. Never apply its old fence to the new mapping.
        if(p->second.generation!=generation) {
            if(p->second.entry!=m->page) {m->lruVal=~0u;return true;}
            continue; // The restored mapping still owns this same block.
        }
        p->second.inStagedList = false;]=])
    _zeno_otk_budget_replace(_text "    updateLruThreshold( numStalePages, pinnedRequestContext->maxStalePages, medianLruVal );" [=[    // Prefer the SDK's cold-page list. Sustained pressure may require some
    // active detail to fall back too: otherwise one hot tile can pin an arena
    // forever. Keep that work bounded and behind the same invalidation fence.
    if(m_deviceMemoryManager->textureMemoryOverTarget()) {
        if(++m_budgetQuiet>=12 && getNumStagedPages()<m_options->maxStagedPages) {
            m_stagedPages.emplace_back(StagedPageList{m_pushMappingsEvent,{}});
            stageTextureBudgetPages(m_stagedPages.back().mappings);
            if(m_stagedPages.back().mappings.empty())m_stagedPages.pop_back();
        }
    } else {m_budgetQuiet=0;m_budgetCursor=0;}
    updateLruThreshold( numStalePages, pinnedRequestContext->maxStalePages, medianLruVal );]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_callbacks/DemandLoaderImpl.cpp")
    file(READ "${_path}" _text)
    string(PREPEND _text "#include \"TextureMemoryRetirement.h\"\n")
    _zeno_otk_budget_replace(_text "            unmapTileResource( stream, mapping.id );" "            if(mapping.lruVal!=~0u)unmapTileResource(stream,mapping.id);")
    _zeno_otk_budget_replace(_text "    zeno::cluster::releasePreparedTextureUploads(this);" "    zeno::cluster::releaseTextureMemoryRetirement(this);\n    zeno::cluster::releasePreparedTextureUploads(this);")
    _zeno_otk_write_changed("${_path}" "${_text}")
    target_sources(DemandLoading PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/TextureMemoryRetirement.cpp")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_callbacks/TextureRequestHandler.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text "m_loader->setMaxTextureMemory( deviceMemoryManager->getTextureTileMemory() );" "if(!deviceMemoryManager->textureMemoryOverTarget())\n                m_loader->setMaxTextureMemory(deviceMemoryManager->getTextureTileMemory());")
    _zeno_otk_budget_replace(_text "    if( pagingSystem->isResident( pageId ) )\n        return;" [=[    if(pagingSystem->hasMapping(pageId) || zeno::cluster::textureUploadPending(m_loader,pageId))return;
    // Keep the per-page exclusion after MutexArrayLock is released: batched
    // unmaps have not been submitted yet, and direct unmaps are still on GPU.
    if(!zeno::cluster::beginTexturePageUnmap(m_loader,pageId))return;
    zeno::cluster::afterTextureUnmaps(m_loader,stream,[owner=m_loader,pageId]{zeno::cluster::endTexturePageUnmap(owner,pageId);});]=])
    _zeno_otk_write_changed("${_path}" "${_text}")
endfunction()
