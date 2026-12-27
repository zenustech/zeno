#pragma once
#include "WaterFlow.cuh"
#include <array>
#include <cstring>
#include <deque>

namespace zeno::water::flow {
// The two banks belong to the renderer. These two snapshots hold simulation
// state only, on the solver stream. Neither tracing nor motion reads them.
constexpr unsigned checkpoints=2;
inline size_t snapshotBytes(bool render,bool local) {
    return outputBytes+pixels*sizeof(float2)+(render?sizeof(Whitewater):0)+(local?sizeof(flip::History):0);
}
inline size_t workspaceBytes(bool render,bool local) {
    return (render?sizeof(Storage):sizeof(Waves))+
           (local?sizeof(flip::History)+sizeof(flip::Scratch):0)+
           checkpoints*snapshotBytes(render,local);
}

class Timeline {
    std::unique_ptr<Airy> airy;
    Solver live;
    std::array<Solver,checkpoints> saved{};
    std::deque<Frame> history;
    void* allocation=nullptr;
    unsigned next=0;
    auto find(float t) const {
        return std::lower_bound(history.begin(),history.end(),t,[](const Frame& f,float t){return f.time<t;});
    }
public:
    Frame plan(const Settings& s) const {
        if(history.empty())return live.plan(s);
        if(s.time>history.back().time)return Solver::planAfter(s,history.back());
        auto it=find(s.time);
        // Use the original predecessor to distinguish a stopped boat from a
        // stationary ripple even after playing the shot in reverse.
        return Solver::planAfter(s,it!=history.begin()?*std::prev(it):Frame{});
    }

    FlowField update(const Frame& a,void* memory,float4* cells,cudaStream_t stream) {
        const bool render=cells!=nullptr,local=a.flipEnabled!=0;
        auto* grid=static_cast<Waves*>(memory);
        auto* white=render?&static_cast<Storage*>(memory)->white:nullptr;
        auto* cursor=static_cast<char*>(memory)+(render?sizeof(Storage):sizeof(Waves));
        auto* particles=local?reinterpret_cast<flip::History*>(cursor):nullptr;
        auto* scratch=local?reinterpret_cast<flip::Scratch*>(cursor+sizeof(flip::History)):nullptr;
        if(local)cursor+=sizeof(flip::History)+sizeof(flip::Scratch);
        auto snapshot=[&](unsigned index,bool restore) {
            auto* bytes=cursor+index*snapshotBytes(render,local);
            auto transfer=[&](void* state,size_t length) {
                checked(cudaMemcpyAsync(restore?state:bytes,restore?bytes:state,length,cudaMemcpyDeviceToDevice,stream));
                bytes+=length;
            };
            transfer(grid->state[live.phase()],outputBytes);
            transfer(grid->gravity[live.phase()],pixels*sizeof(float2));
            if(white)transfer(white,sizeof(Whitewater));
            if(local)transfer(particles,sizeof(flip::History));
        };
        if(memory!=allocation || live.frame().flipEnabled!=a.flipEnabled) {
            allocation=memory;history.clear();saved={};live={};next=0;
        }
        const auto it=find(a.time);
        const bool known=it!=history.end() && !std::memcmp(&*it,&a,sizeof(Frame));
        if(!known) {
            // A changed pose branches the timeline. Never reuse its old future.
            if(it!=history.end()) {
                history.erase(it,history.cend());
                for(auto& state:saved)if(state.frame().time>=a.time)state={};
            }
            history.push_back(a);
            if(history.size()>512)history.pop_front();
        }
        const auto valid=[](const Solver& s){return s.frame().mask!=0;};
        if(live.frame().time>a.time || (!known && live.frame().time==a.time))live={};
        if(!valid(live) || a.time>live.frame().time+.25f) {
            unsigned best=checkpoints;
            for(unsigned i=0;i<checkpoints;++i) {
                const auto& f=saved[i].frame();
                if(f.mask && f.time<=a.time && (best==checkpoints || f.time>saved[best].frame().time))best=i;
            }
            if(best!=checkpoints && (!valid(live) || saved[best].frame().time>live.frame().time)) {
                live=saved[best];snapshot(best,true);
            }
        }

        auto advance=[&](const Frame& f) {
            if(!airy)airy=std::make_unique<Airy>();
            return live.update(f,grid,cells,stream,*airy,white,particles,scratch);
        };
        // Replay only inputs we have actually seen. Unknown jumps use the
        // normal solver reset instead of inventing intermediate hull poses.
        if(!valid(live) || live.frame().time<a.time) {
            auto k=valid(live)?find(live.frame().time):history.cbegin();
            for(;k!=history.cend() && k->time<a.time;++k)
                if(!valid(live) || k->time>live.frame().time)advance(*k);
        }
        auto result=advance(a);
        const auto& last=saved[(next+checkpoints-1)%checkpoints];
        if(!known && valid(live) && (!valid(last) || a.time-last.frame().time>=.75f)) {
            saved[next]=live;
            snapshot(next,false);
            next=(next+1)%checkpoints;
        }
        return result;
    }
};
}
