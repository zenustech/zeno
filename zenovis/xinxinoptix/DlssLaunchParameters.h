#pragma once
#include <cuda/cstdint.h>
#include <vector_types.h>
#include "DlssMotion.h"
#include "SurfaceMotion.h"
struct DlssGuideSurfaces
{
    unsigned long long diffuse, specular, normalRoughness;
};

// Default RR writes these three NGX arrays during the primary trace.
// Reflected motion uses separate staging to carry data to the second hit.
struct DlssLaunchParameters
{
    float4 *color;
    union {
        const DlssGuideSurfaces *guideSurfaces;
        ushort4 *diffuse; // Reflection flow temporarily uses the two separate alpha channels.
    };
    ushort4 *specular;
    float *depth;
    float *specularHitDistance;
    float2 *motion;
    const DlssMotionRecord *instances;
    uint32_t instanceCount;
    SurfaceMotionHit* surfaceHits;
    uint32_t historyValid;
    float2 jitter; // offset from pixel center, in render pixels
    uint32_t sampleIndex;
    uint32_t frameIndex;
    uint32_t enabled;
    uint32_t materialGuides;
    uint32_t reflectionMotion; // specularHitDistance storage becomes RG16F flow
    RefractionTiles refraction;
};
