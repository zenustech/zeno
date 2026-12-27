#pragma once
#include "WaterSwash.cuh"

namespace zeno::water::shore {
// Snapshot the quantities needed by ice. The solver's scratch
// terrain and current atlas may be reused while the last bank is in flight.
static __global__ void iceBed(float3* out,unsigned n,const float4* terrain,
                              const float4* riverBed,const float4* guide,const float* influence,
                              float current,float shore,float flow) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n)return;
    const float depth=fmaxf(0.f,terrain[i].x);
    float bias=shore*(.34f/(1.f+depth*2.5f)-.075f);
    float level=0.f;
    if(guide) {
        const float4 v=riverBed[i];
        const float speed=current*sqrtf(v.y*v.y+v.z*v.z);
        bias-=flow*.38f*speed/(speed+1.4f)*(influence?influence[i]:1.f);
        level=guide[2*n+i].x;
    }
    // Keep the excluded-cell sentinel out of the interpolated depth.
    out[i]=make_float3(bias,level,fminf(4.f,fmaxf(-4.f,terrain[i].x)));
}

inline size_t iceBytes(const IceSettings& i,unsigned n) {
    return i.amount>0.f?size_t(n)*n*sizeof(float3)+i.mask.size():0;
}

inline void prepareIce(zeno_water_device::Surface& d,const Settings& s,const Swash* solver,
                       unsigned char* storage,cudaStream_t stream) {
    const auto& i=s.ice;
    if(i.amount<=0.f)return;
    auto& field=d.ice;
    field={i.amount,i.thickness,i.patchSize,i.shore,i.flow,i.slush,i.seed,i.width,i.height,
           nullptr,nullptr,i.clarity,i.bubbles,i.cracks};
    field.snowCover=s.iceSnow();
    if(field.snowCover>0.f) {
        const auto& w=s.weather.wind;
        const float inv=1.f/std::sqrt(.32f+w[0]*w[0]+w[1]*w[1]);
        field.snowWind=make_float2(w[0]*inv,w[1]*inv);
        field.snowSeed=s.weather.seed;
    }
    const unsigned n=d.shore.size;
    if(n) {
        auto* bed=reinterpret_cast<float3*>(storage);
        iceBed<<<(n*n+255)/256,256,0,stream>>>(bed,n,solver->terrain,solver->riverBed,
            solver->river,solver->mix,s.shore.current,i.shore,i.flow);
        Swash::check(cudaGetLastError());
        field.bed=bed;
        storage+=size_t(n)*n*sizeof(float3);
    }
    if(!i.mask.empty()) {
        Swash::check(cudaMemcpyAsync(storage,i.mask.data(),i.mask.size(),cudaMemcpyHostToDevice,stream));
        field.mask=storage;
    }
}
}
