#pragma once
#include "PathSamplingLaunch.h"
#include "SobolBurley.h"

namespace zeno_path_sampling {
__forceinline__ __device__ unsigned hash(unsigned x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
__forceinline__ __device__ float unit(unsigned x) { return float(x>>8)*0x1p-24f; }
__forceinline__ __device__ float sample(const Launch& p,unsigned pixel,unsigned width,unsigned index,unsigned dimension) {
    const unsigned key=hash(pixel^hash((dimension>>2)+p.seed+0x9e3779b9u));
    return unit(sobolBurleyBits(index,key,dimension&3u));
}
__forceinline__ __device__ float2 sample2(const Launch& p,unsigned pixel,unsigned width,unsigned index,unsigned dimension) {
    return make_float2(sample(p,pixel,width,index,dimension),sample(p,pixel,width,index,dimension+1));
}
}
