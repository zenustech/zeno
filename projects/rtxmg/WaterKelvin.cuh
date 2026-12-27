#pragma once
#include "WaterSettings.h"
#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace zeno::water::kelvin {
using namespace zeno_water_device;

inline float hull(const Wake& w) { return w.hullLength>0.f?w.hullLength:2.7f*w.width; }
inline float ahead(const Wake& w) { return .5f*hull(w)+w.width; }
inline float across(const Wake& w) { return 2.f*w.width+.65f*(w.length+.5f*hull(w)); }
inline constexpr size_t gridBytes=WakeCols*WakeRows*sizeof(float);
inline bool moving(const Wake& w) { return w.width>0.f && w.speed>0.f && w.amplitude>0.f; }

// Only the wave resistance pattern is steady in the ship frame. Foam is
// evaluated on moving water, never mirrored across the keel with this grid.
namespace {
__device__ float ramp(float t) {
    t=__saturatef(t);
    return t*t*(3.f-2.f*t);
}
constexpr int directions=192;
__global__ void buildKelvin(float* grid,WakeGrid layout,Wake w,float depth,float hullLength) {
    // Integrate the stationary branches of the gravity-wave dispersion
    // relation. k U cos(theta) = sqrt(g k tanh(k depth)). No nonzero root
    // for directions where the projected velocity exceeds shallow wave speed.
    __shared__ float4 modes[directions];
    int i=threadIdx.x;
    if(i<directions) {
        const float theta=(i+.5f)*(1.50f/directions);
        float sn,cs;sincosf(theta,&sn,&cs);
        const float u=w.speed*cs;
        const float deep=9.81f/fmaxf(1.e-8f,u*u);
        const float kd=deep*depth;
        float k=deep;
        if(kd<=1.f)k=0.f;
        else if(kd<9.f) {
            float lo=0.f,hi=deep;
            for(int j=0;j<18;++j) {
                const float mid=.5f*(lo+hi);
                if(mid>deep*tanhf(mid*depth))hi=mid;else lo=mid;
            }
            k=.5f*(lo+hi);
        }
        const float ka=k*cs,kb=k*sn;
        // Finite pressure footprint, with a smooth cutoff before either
        // grid axis undersamples a wave. Narrower hulls radiate finer waves.
        const float r=kb*w.width*.104f,filter=k*w.wavelength*.072f;
        const float limit=fmaxf(ka/layout.alongScale,kb/layout.acrossScale);
        const float weight=(.38f+.62f*sn*sn)/(cs*cs*cs)*expf(-.5f*(r*r+filter*filter))*
                           ramp((1.3f-limit)*2.f)*ramp(k*hullLength);
        modes[i]=make_float4(ka,kb,weight,cosf(kb*.23f*w.width));
    }
    __syncthreads();
    const int col=blockIdx.x*blockDim.x+i;
    const int row=blockIdx.y;
    if(col>=WakeCols)return;
    const float a=(col-1.f)/layout.alongScale-layout.ahead;
    const float b=fabsf(row-1.f)/layout.acrossScale;
    const float bow=a+.44f*hullLength,stern=a-.40f*hullLength;
    const float bowGate=ramp(.5f+bow/w.width),sternGate=ramp(.5f+stern/w.width);
    float sum=0.f,norm=0.f;
    #pragma unroll 4
    for(int j=0;j<directions;++j) {
        const auto m=modes[j];
        // Symmetric +/- angles give transverse crests as well as curved
        // diverging waves. A split stern pressure source interferes with the bow.
        const float source=bowGate*__cosf(m.x*bow)-.81f*sternGate*m.w*__cosf(m.x*stern);
        sum+=m.z*source*__cosf(m.y*b);
        norm+=m.z;
    }
    const float train=sum/fmaxf(norm,.04f*directions);
    // Displaced shoulders and the depression at the transom occupy the
    // near field, where the far-field angular integral alone is insufficient.
    const float v=bow/hullLength,lateral=b/w.width;
    const float shoulder=lateral-.53f*ramp((v+.12f)*2.8f);
    const float nearBow=expf(-19.f*shoulder*shoulder-22.f*(v-.175f)*(v-.175f));
    const float nearStern=expf(-6.f*lateral*lateral-3.f*stern*stern/(w.width*w.width));
    // Taper to zero inside the conservative per-hit rejection boundary.
    const float support=1.55f*w.width+layout.spread*(a+layout.ahead);
    const float edge=ramp((support-b)/(.32f*w.width))*ramp((a+layout.ahead)/w.width)*ramp((w.length-a)/(.42f*w.length))*
                     ramp((WakeRows-3.f-b*layout.acrossScale)/(.18f*WakeRows));
    const float speedScale=ramp(w.speed*rsqrtf(9.81f*w.width)*2.f);
    grid[row*WakeCols+col]=w.amplitude*speedScale*edge*(1.28f*train+.96f*nearBow-.57f*nearStern);
}
}

// The graph and each render bank own their storage. Time, translation,
// heading and underlying FFT animation do not invalidate this local solve.
struct Cache {
    Wake source{};
    float depth=0.f;
    WakeGrid layout{};
    WakeGrid update(const Settings& s,const Wake& w,float* storage,cudaStream_t stream) {
        if(!moving(w))return {};
        const auto shape=[](const Wake& q) {
            return std::tie(q.width,q.hullLength,q.length,q.wavelength,q.speed,q.amplitude);
        };
        if(layout.heights!=storage || depth!=s.depth || shape(source)!=shape(w)) {
            // Allow a broader fan as the depth Froude number approaches one.
            const float spread=.48f+.52f*std::min(1.f,w.speed*w.speed/(9.81f*s.depth));
            const WakeGrid next{storage,ahead(w),(WakeCols-4.f)/(w.length+ahead(w)),(WakeRows-4.f)/across(w),spread};
            buildKelvin<<<dim3(WakeCols/256,WakeRows),256,0,stream>>>(storage,next,w,s.depth,hull(w));
            auto err=cudaGetLastError();
            if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
            source=w;depth=s.depth;layout=next;
        }
        return layout;
    }
};
} // namespace zeno::water::kelvin
