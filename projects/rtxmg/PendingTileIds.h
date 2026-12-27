#pragma once
#include <cstdint>
#include <algorithm>
#include <mutex>

namespace zeno::cluster {
// Immutable launch parameter. One full interactive queue and one publication batch.
struct PendingTileIds {
    static constexpr unsigned Capacity = 192;
    unsigned count;
    unsigned pages[Capacity];
};
static_assert(sizeof(PendingTileIds)==193*sizeof(unsigned));

enum class PendingStatus : unsigned { Exact, Unsupported, Unknown, Busy, Overflow, Invalid };

// Host-only scratch, discarded after each rank decision. No ownership or residency changes.
struct PendingTileSnapshot {
    PendingTileIds& ids;
    unsigned firstTile, pageLimit;

    PendingStatus add(uint64_t key) {
        // This also excludes release keys (bit 63), bootstrap metadata and the maintenance sentinel.
        if(key<firstTile || key>=pageLimit)return PendingStatus::Exact;
        auto* end=ids.pages+ids.count;
        auto* at=std::lower_bound(ids.pages,end,unsigned(key));
        if(at!=end && *at==key)return PendingStatus::Exact;
        if(ids.count==PendingTileIds::Capacity)return PendingStatus::Overflow;
        std::move_backward(at,end,end+1);
        *at=unsigned(key);++ids.count;
        return PendingStatus::Exact;
    }

    template<class Set> PendingStatus append(const Set& source) {
        if(source.size()>PendingTileIds::Capacity)return PendingStatus::Overflow;
        for(auto id:source)if(auto s=add(id);s!=PendingStatus::Exact)return s;
        return PendingStatus::Exact;
    }

    template<class Owners> PendingStatus appendOwner(std::mutex& mutex,Owners& owners,void* owner) {
        std::unique_lock<std::mutex> lock(mutex,std::try_to_lock);
        if(!lock)return PendingStatus::Busy;
        auto it=owners.find(owner);
        return it==owners.end()?PendingStatus::Exact:append(it->second);
    }
};
PendingStatus appendPreparedTiles(void* owner,PendingTileSnapshot& out);
PendingStatus appendTransferTiles(void* owner,PendingTileSnapshot& out);
}
