# Apply to the generated private OTK overlay after the budget adapter has run.
# Ticket producers and consumers must all see the same private layout.
function(zeno_otk_pending_tiles_compat)
    target_include_directories(DemandLoading PRIVATE "${CMAKE_SOURCE_DIR}/projects/rtxmg")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_sync/src/TicketImpl.h")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[//

#pragma once

#include <OptiXToolkit/DemandLoading/Ticket.h>
]=] [=[//

#pragma once
#include "PendingTileIds.h"

#include <OptiXToolkit/DemandLoading/Ticket.h>
]=])
    _zeno_otk_budget_replace(_text [=[    }

    /// The ticket is updated when the number of tasks are known.
    void update( unsigned int numTasks )
    {
        {
]=] [=[    }

    /// The ticket is updated when the number of tasks are known.
    void update( unsigned int numTasks );
    void update( unsigned int numTasks, const unsigned int* ids )
    {
        {
]=])
    _zeno_otk_budget_replace(_text [=[            m_numTasksTotal     = numTasks;
            m_numTasksRemaining = numTasks;
        }
        // If there are no tasks, notify any threads waiting on the condition variable.
]=] [=[            m_numTasksTotal     = numTasks;
            m_numTasksRemaining = numTasks;
            m_haveIds = ids && numTasks <= IdCapacity;
            if(m_haveIds)std::copy_n(ids,numTasks,m_activeIds);
        }
        // If there are no tasks, notify any threads waiting on the condition variable.
]=])
    _zeno_otk_budget_replace(_text [=[    /// Decrement the number of tasks remaining, notifying any waiting threads
    /// when all the tasks are done.
    void notify()
    {
        std::unique_lock<std::mutex> lock( m_mutex );
]=] [=[    /// Decrement the number of tasks remaining, notifying any waiting threads
    /// when all the tasks are done.
    // Identity hints follow the ticket, including queued and decoding work.
    // Disabling a hint never fabricates a completion.
    void invalidateIds() {
        std::lock_guard<std::mutex> guard(m_mutex);
        m_haveIds=false;
    }
    zeno::cluster::PendingStatus appendIds(zeno::cluster::PendingTileSnapshot& out) const {
        using zeno::cluster::PendingStatus;
        std::unique_lock<std::mutex> guard(m_mutex,std::try_to_lock);
        if(!guard)return PendingStatus::Busy;
        if(m_numTasksRemaining<0)return PendingStatus::Unknown;
        if(!m_numTasksRemaining)return PendingStatus::Exact;
        if(!m_haveIds)return m_numTasksTotal>int(IdCapacity)?PendingStatus::Overflow:PendingStatus::Invalid;
        for(int i=0;i<m_numTasksRemaining;++i)
            if(auto s=out.add(m_activeIds[i]);s!=PendingStatus::Exact)return s;
        return PendingStatus::Exact;
    }
    void notify();
    void notify( unsigned int id )
    {
        std::unique_lock<std::mutex> lock( m_mutex );
]=])
    _zeno_otk_budget_replace(_text [=[        // Atomically decrement the number of tasks remaining.
        OTK_ASSERT( m_numTasksRemaining > 0 );
        --m_numTasksRemaining;

]=] [=[        // Atomically decrement the number of tasks remaining.
        OTK_ASSERT( m_numTasksRemaining > 0 );
        if(m_haveIds) {
            auto end=m_activeIds+m_numTasksRemaining;
            auto pos=std::find(m_activeIds,end,id);
            if(pos==end)m_haveIds=false;
            else *pos=end[-1]; // remove one occurrence, including duplicate requests
        }
        --m_numTasksRemaining;

]=])
    _zeno_otk_budget_replace(_text [=[    mutable std::mutex      m_mutex;
    std::condition_variable m_isDone;
};

]=] [=[    mutable std::mutex      m_mutex;
    std::condition_variable m_isDone;
    static constexpr unsigned IdCapacity=64;
    unsigned m_activeIds[IdCapacity];
    bool m_haveIds=false;
};

]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_sync/src/RequestQueue.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[        std::unique_lock<std::mutex> lock( m_mutex );
        m_isShutDown = true;
    }
    m_requestAvailable.notify_all();
]=] [=[        std::unique_lock<std::mutex> lock( m_mutex );
        m_isShutDown = true;
        for(auto& pending:m_requests)
            TicketImpl::getImpl(pending.ticket)->invalidateIds();
    }
    m_requestAvailable.notify_all();
]=])
    _zeno_otk_budget_replace(_text [=[        numPageIds = static_cast<unsigned int>( m_maxQueueSize - m_requests.size() );

    // Update the ticket, now that the number of tasks is known.
    TicketImpl::getImpl( ticket )->update( numPageIds );

    if( numPageIds == 0 )
        return;

    for( unsigned int i = 0; i < numPageIds; ++i )
    {
        m_requests.emplace_back( pageIds[i], ticket );
    }

]=] [=[        numPageIds = static_cast<unsigned int>( m_maxQueueSize - m_requests.size() );

    // Update the ticket, now that the number of tasks is known.
    TicketImpl::getImpl( ticket )->update( numPageIds, pageIds );

    if( numPageIds == 0 )
        return;

    try {
        for(unsigned int i=0;i<numPageIds;++i)m_requests.emplace_back(pageIds[i],ticket);
    } catch(...) {
        TicketImpl::getImpl(ticket)->invalidateIds();
        throw;
    }

]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_sync/src/ThreadPoolRequestProcessor.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[                return;  // Exit thread when queue is shut down.

            // Ask the PageTableManager for the request handler associated with the range of pages in
            // which the request occurred.
            RequestHandler* handler = m_pageTableManager->getRequestHandler( request.pageId );
            OTK_ASSERT_MSG( handler != nullptr, "Invalid page requested (no associated handler)" );

            // Use the CUDA context associated with the stream in the ticket.
            std::shared_ptr<TicketImpl>& ticket = TicketImpl::getImpl( request.ticket );
            CUcontext                    context;
            OTK_ERROR_CHECK( cuStreamGetCtx( ticket->getStream(), &context ) );
            OTK_ERROR_CHECK( zeno::cluster::setTextureContext( context ) );

            // Process the request.  Page table updates are accumulated in the PagingSystem.
            handler->fillRequest( ticket->getStream(), request.pageId );

            // Notify the associated Ticket that the request has been filled.
            ticket->notify();
            ticket.reset();
        }
]=] [=[                return;  // Exit thread when queue is shut down.

            std::shared_ptr<TicketImpl>& ticket = TicketImpl::getImpl( request.ticket );
            try {
                // Ask the PageTableManager for the request handler associated with the range of pages in
                // which the request occurred.
                RequestHandler* handler = m_pageTableManager->getRequestHandler( request.pageId );
                OTK_ASSERT_MSG( handler != nullptr, "Invalid page requested (no associated handler)" );

                // Use the CUDA context associated with the stream in the ticket.
                CUcontext                    context;
                OTK_ERROR_CHECK( cuStreamGetCtx( ticket->getStream(), &context ) );
                OTK_ERROR_CHECK( zeno::cluster::setTextureContext( context ) );

                // Process the request.  Page table updates are accumulated in the PagingSystem.
                handler->fillRequest( ticket->getStream(), request.pageId );

                // Notify the associated Ticket that the request has been filled.
                ticket->notify(request.pageId);
            } catch(...) {
                ticket->invalidateIds();
                throw;
            }
            ticket.reset();
        }
]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_sync/src/PagingSystem.h")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[//

#pragma once

#include <OptiXToolkit/DemandLoading/DeviceContext.h>  // for PageMapping
]=] [=[//

#pragma once
#include "PendingTileIds.h"

#include <OptiXToolkit/DemandLoading/DeviceContext.h>  // for PageMapping
]=])
    _zeno_otk_budget_replace(_text [=[    /// Returns whether eviction is turned on or off
    bool evictionIsActive() { return m_evictionActive; }
    bool hasMapping(unsigned int page) {std::unique_lock<std::mutex> lock(m_mutex);return m_pageTable.count(page)!=0;}

]=] [=[    /// Returns whether eviction is turned on or off
    bool evictionIsActive() { return m_evictionActive; }
    zeno::cluster::PendingStatus appendUnpushedTiles(zeno::cluster::PendingTileSnapshot& out);
    bool hasMapping(unsigned int page) {std::unique_lock<std::mutex> lock(m_mutex);return m_pageTable.count(page)!=0;}

]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_callbacks/PagingSystem.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[    std::unique_lock<std::mutex> lock( m_mutex );
    addMappingBody( pageId, lruVal, entry );
}

]=] [=[    std::unique_lock<std::mutex> lock( m_mutex );
    addMappingBody( pageId, lruVal, entry );
}

// A worker can publish after launchPrepare but before the next rank.
zeno::cluster::PendingStatus PagingSystem::appendUnpushedTiles(zeno::cluster::PendingTileSnapshot& out)
{
    using zeno::cluster::PendingStatus;
    std::unique_lock<std::mutex> guard(m_mutex,std::try_to_lock);
    if(!guard)return PendingStatus::Busy;
    if(!m_pageMappingsContext)return PendingStatus::Invalid;
    const auto count=m_pageMappingsContext->numFilledPages;
    if(count>zeno::cluster::PendingTileIds::Capacity)return PendingStatus::Overflow;
    for(unsigned i=0;i<count;++i) {
        const auto& item=m_pageMappingsContext->filledPages[i];
        if(item.id<out.firstTile || item.id>=out.pageLimit)continue;
        const auto page=m_pageTable.find(item.id);
        if(page==m_pageTable.end() || !page->second.resident || page->second.staged ||
           page->second.entry!=item.page)continue;
        if(auto s=out.add(item.id);s!=PendingStatus::Exact)return s;
    }
    return PendingStatus::Exact;
}

]=])
    _zeno_otk_write_changed("${_path}" "${_text}")

    set(_path "${CMAKE_CURRENT_BINARY_DIR}/otk_sync/src/Ticket.cpp")
    file(READ "${_path}" _text)
    _zeno_otk_budget_replace(_text [=[#include <OptiXToolkit/DemandLoading/Ticket.h>


namespace demandLoading {

int Ticket::numTasksTotal() const
]=] [=[#include <OptiXToolkit/DemandLoading/Ticket.h>


namespace demandLoading {

void TicketImpl::notify() { notify(~0u); }
void TicketImpl::update( unsigned int numTasks ) { update(numTasks,nullptr); }

int Ticket::numTasksTotal() const
]=])
    _zeno_otk_write_changed("${_path}" "${_text}")
endfunction()
