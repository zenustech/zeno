#pragma once

namespace zeno_water_device {
struct Raindrop {
    // Keep the upstream velocity for shelter rays even at zero exposure.
    float3 start,upstream;
    float radius,weight,seed,untilImpact,shutter,opticalDistance;
#if defined(__CUDACC__)
    __device__ float duration() const {return fminf(untilImpact,shutter);}
    __device__ float3 end() const {
        const float t=duration();
        return {start.x-t*upstream.x,start.y-t*upstream.y,start.z-t*upstream.z};
    }
#endif
};
struct RainLamp {
    float3 direction,energy;
    float radius;
};
struct RainLighting {
    RainLamp lamps[2];
    float3 keyVisibility;
};

// Shared by CUDA projection and the OptiX lighting pass. Only resolved
// drops need a directional radiance map. Limit ray work even in a downpour.
struct RainBatch {
    static constexpr unsigned capacity=32768;
    static constexpr unsigned probes=8, width=96, height=48, texels=width*height;
    static constexpr unsigned launchWidth=(capacity+probes*texels)/2;
    struct Counters {
        unsigned count,nearCount;
        unsigned long long largest[probes+1];
    } counts;
    Raindrop drops[capacity];
    RainLighting lighting[capacity];
    unsigned nearby[capacity];
    float4 maps[probes][texels];
};
}
