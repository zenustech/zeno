#pragma once
#include "DlssMotion.h"
#include "RenderCamera.h"

// One correspondence per pixel. Face coordinates survive retessellation.
// A clear water hit can transfer its record to a transmitted opaque hit.
struct SurfaceMotionHit {
    float3 point;
    unsigned object;
    float2 uv;
    unsigned face, instance, transform;
};
constexpr unsigned SurfaceMotionInvalid=~0u;
constexpr unsigned SurfaceMotionWater=1u<<30;
constexpr unsigned SurfaceMotionRaw=1u<<31;
// A refracted record carries the water transform in instance. For a
// subdivided target, point is already relative to the previous camera.
constexpr unsigned SurfaceMotionRefracted=1u<<29;
constexpr unsigned SurfaceMotionProjected=SurfaceMotionRefracted|(1u<<28);

// Two frames of 8x8 tile counts. The last counter counts supported tiles.
struct RefractionTiles {
    unsigned* current;
    const unsigned* previous;
    unsigned columns, count;
#ifdef __CUDACC__
    __device__ unsigned index(unsigned x,unsigned y) const { return (y/8)*columns+x/8; }
    __device__ void vote(unsigned tile) const {
        if (atomicAdd(current+tile,1u)==1u) atomicAdd(current+count,1u);
    }
    __device__ float transmissionBoost(unsigned tile) const {
        if (previous[tile]<2u) return 0.f;
        // Limit the extra transmission work to the equivalent of boosting
        // 1.2% of the image, even for a close-up filling the frame.
        return fminf(1.f,.012f*count/fmaxf(1.f,float(previous[count])));
    }
#endif
};
struct SurfaceMotionInput {
    const SurfaceMotionHit* hits;
    const DlssMotionRecord* transforms;
    float2* output;
    CameraInfo camera,previousCamera;
    unsigned width,height,historyValid;
    float2 jitter{};
    RefractionTiles refraction{};
};

#ifdef __CUDACC__
__device__ inline void surfaceMotionProject(const SurfaceMotionInput& input,unsigned pixel,float3 previousPoint) {
    const float depth=previousPoint.x*input.previousCamera.front.x+previousPoint.y*input.previousCamera.front.y+previousPoint.z*input.previousCamera.front.z;
    if(!(depth>1.e-6f)){input.output[pixel]={1.e9f,1.e9f};return;}
    const auto projected=dlssProject(input.previousCamera,previousPoint,input.width,input.height);
    const unsigned x=pixel%input.width,y=pixel/input.width;
    // Current samples use the global RR camera jitter. No current-matrix
    // table is required to recover the unjittered current projection.
    input.output[pixel]={projected.x-(float(x)+.5f+input.jitter.x),
        (float(input.height-y)-.5f+input.jitter.y)-projected.y};
}
__device__ inline void surfaceMotionWrite(const SurfaceMotionInput& input,unsigned pixel,
                                         const SurfaceMotionHit& hit,float3 previousPoint) {
    const auto& transform=input.transforms[hit.transform];
    surfaceMotionProject(input,pixel,dlssPreviousPoint(transform,previousPoint,input.previousCamera.eye));
}
#endif
