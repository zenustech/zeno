#pragma once
#include "WaterFlow.cuh"
#include "WaterSampling.h"

namespace zeno::water::flow {
// Interpolate the same patch at the previous pose, even if other sheets
// were born or died and compacted cluster indices moved in the meantime.
__device__ inline float3 onSheet(const Sheet& s,float2 uv) {
    const float u=__saturatef(uv.x)*8.f,v=__saturatef(uv.y)*8.f;
    const int x=min(int(u),7),y=min(int(v),7);
    const auto* r=s.points+y*9+x;
    const float a=u-x,b=v-y;
    auto interp=[&](float p,float q,float w,float t) {
        return (1.f-b)*((1.f-a)*p+a*q)+b*((1.f-a)*w+a*t);
    };
    return make_float3(interp(r[0].x,r[1].x,r[9].x,r[10].x),
                       interp(r[0].y,r[1].y,r[9].y,r[10].y),
                       interp(r[0].z,r[1].z,r[9].z,r[10].z));
}

// One cohort of nine ballistic parcels supports a curling, detached
// liquid sheet. Thin edges separate first. A spent cohort remains in its
// slot until all motion readers have finished using the previous bank.
static __global__ void expand(Surface s,const Packet* packets,float time,Sheet* out) {
    const unsigned slot=blockIdx.x,v=threadIdx.x;
    const auto& q=packets[slot];
    const float age=time-q.birth;
    const float life=fminf(.62f,q.launch*.185f);
    auto& sheet=out[slot];
    const bool active=q.launch>.48f && age>=0.f && age<life;
    if(!v) {
        sheet.generation=active?q.generation:0;
        sheet.intensity=active?fminf(1.f,q.launch*.36f):0.f;
    }
    if(!active || v>=GridVertices)return;
    const auto pos=q.origin[v%9];
    const auto dir=q.velocity[v%9];
    const float u=(int(v%9)-4)*.25f;
    const float fringe=v/9*.125f;
    const float span=__saturatef(14.f*age)*__saturatef((life-age)*17.f);
    const float weight=span*(1.f-.976f*u*u)*(.75f+.25f*__sinf(8.f*u+pos.w));
    const float t=fmaxf(0.f,age-(1.f-fringe)*.025f*weight);
    const float stretch=(fringe-.5f)*weight;
    const float angle=4.3f*stretch+pos.w;
    const float curl=dir.w*weight*(.42f*__cosf(angle)+.4f*stretch);
    float x=pos.x+dir.x*t+curl*q.rx;
    float z=pos.z+dir.z*t+curl*q.rz;
    float y=s.center[1]+sample<true>(s,pos.x,pos.z,nullptr).height+pos.y+
            t*(dir.y-4.905f*t)+dir.w*weight*(.42f*__sinf(angle)+stretch);
    const float contraction=.06f+.94f*span;
    const auto c=q.origin[4],v0=q.velocity[4];
    const float cx=c.x+age*v0.x,cz=c.z+age*v0.z;
    x=cx+contraction*(x-cx);z=cz+contraction*(z-cz);
    sheet.points[v]=make_float3(x,y,z);
}

// Compact *only* live sheets into the existing grid template build. The
// upper bound is reserved before base tessellation and never grows a GAS.
static __global__ void appendSheets(const Surface* surfaces,unsigned count,Patch* patches,TessellationStats* total) {
    if(threadIdx.x)return;
    unsigned used=total->clusters-total->sheets,base=used;
    for(unsigned i=0;i<count;++i) {
        const auto& f=surfaces[i].flow;
        for(unsigned j=0;j<f.sheetSlots;++j)
            if(f.sheets[j].generation)patches[used++]={j,0,SheetDepth,0,i};
    }
    total->clusters=used;total->sheets=used-base;
}

inline unsigned reservedSheets(const Settings& s) {
    if(s.splashScale<=0.f || s.wakes.empty())return 0;
    // Slots are indexed by source. Only trim trailing analytical events.
    unsigned count=unsigned(s.wakes.size());
    while(count && s.wakes[count-1].impulseDuration>0.f)--count;
    return std::min<unsigned>(count*SheetsPerHull,s.maxClusters/16u);
}
inline size_t publishedBytes(unsigned slots) {
    return outputBytes+slots*sizeof(Sheet);
}
}
