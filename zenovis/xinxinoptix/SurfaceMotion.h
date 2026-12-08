#pragma once
#include "DlssMotion.h"
#include "RenderCamera.h"

// Screen-sized correspondence records, written only for primary procedural
// hits. Face coordinates survive changes to structured-cluster tessellation.
struct SurfaceMotionHit {
    float3 point;
    unsigned object;
    float2 uv;
    unsigned face, instance, transform;
};
constexpr unsigned SurfaceMotionInvalid=~0u;
constexpr unsigned SurfaceMotionWater=1u<<30;
constexpr unsigned SurfaceMotionRaw=1u<<31;
struct SurfaceMotionInput {
    const SurfaceMotionHit* hits;
    const DlssMotionRecord* transforms;
    float2* output;
    CameraInfo camera,previousCamera;
    unsigned width,height,historyValid;
    float2 jitter{};
};

#ifdef __CUDACC__
__device__ inline void surfaceMotionWrite(const SurfaceMotionInput& input,unsigned pixel,
                                         const SurfaceMotionHit& hit,float3 previousPoint) {
    const auto& transform=input.transforms[hit.transform];
    previousPoint=dlssPreviousPoint(transform,previousPoint,input.previousCamera.eye);
    const float depth=previousPoint.x*input.previousCamera.front.x+previousPoint.y*input.previousCamera.front.y+previousPoint.z*input.previousCamera.front.z;
    if(!(depth>1.e-6f)){input.output[pixel]={1.e9f,1.e9f};return;}
    const auto projected=dlssProject(input.previousCamera,previousPoint,input.width,input.height);
    const unsigned x=pixel%input.width,y=pixel/input.width;
    // Current samples use the global RR camera jitter. No current-matrix
    // table is required to recover the unjittered current projection.
    input.output[pixel]={projected.x-(float(x)+.5f+input.jitter.x),
        (float(input.height-y)-.5f+input.jitter.y)-projected.y};
}
#endif
