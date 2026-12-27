#pragma once
#include "AllocatorBudget.h"
#include <algorithm>
#include <cstdint>

namespace zeno::cluster {
// Limits sparse backing. Effective headroom already includes
// live geometry/CLAS, AS banks, render targets and other processes: do not charge
// those allocations a second time. Reserve covers future build/scratch growth.
struct TextureBudgetPolicy {
    uint64_t ceiling=0,quantum=0,limit=0;
    unsigned int hotSamples=0,coolSamples=0;
    bool pressured=false;
    uint64_t floor() const {return std::min(ceiling,std::max(quantum,uint64_t(256)<<20));}
    uint64_t reserve(uint64_t total,uint64_t buildGrowth) const {
        return std::max(uint64_t(512)<<20,total/20)+std::min(buildGrowth,uint64_t(2)<<30);
    }
    uint64_t initial(uint64_t free,uint64_t total) {
        const auto keep=reserve(total,0);
        pressured=free<keep;
        limit=std::clamp(free>keep?(free-keep)/quantum*quantum:floor(),floor(),ceiling);
        return limit;
    }
    // Bound new sparse arenas before the shared headroom policy has to
    // coarsen geometry. Existing tiles are never a credit for new backing.
    // update() owns emergency retirement and the paced recovery hysteresis.
    void limitGrowth(uint64_t free,uint64_t total,uint64_t buildGrowth,uint64_t backing) {
        const auto keep=zeno::gpu_memory::cacheHeadroom(total)+std::min(buildGrowth,uint64_t(2)<<30);
        const auto current=std::min(backing,ceiling);
        const auto extra=std::min(free>keep?free-keep:0,ceiling-current);
        limit=std::min(limit,std::max(floor(),current+extra/quantum*quantum));
    }
    // One decision per fresh memory sample, never one per rendered frame.
    uint64_t update(uint64_t free,uint64_t total,uint64_t buildGrowth,uint64_t backing=0) {
        const auto keep=reserve(total,buildGrowth);
        if(free<keep){++hotSamples;coolSamples=0;pressured=true;}
        else if(free>keep+(uint64_t(256)<<20)){++coolSamples;hotSamples=0;}
        else hotSamples=coolSamples=0;
        // This is a target, not an SDK resize. Cold pages retire behind their
        // invalidation fence; camera motion must not defer that reclamation.
        if(hotSamples>=2 && limit>floor()) {
            hotSamples=0;
            const auto deficit=(keep-free+quantum-1)/quantum*quantum;
            const auto allocated=backing?backing:limit;
            // Count a pending retirement once. Do not repeatedly cut the
            // target while its already requested frees are still in flight.
            limit=std::max(floor(),std::min(limit,allocated>deficit?allocated-deficit:floor()));
        }
        // Growth changes only the lazy allocator ceiling. No eager VRAM grab.
        if(coolSamples>=3) {
            coolSamples=0;pressured=false;
            if(limit<ceiling) {
                const auto spare=(free-keep)/2/quantum*quantum;
                const auto step=std::max(quantum,std::min(uint64_t(512)<<20,spare));
                limit=std::min(ceiling,limit+step);
            }
        }
        return limit;
    }
};
}
