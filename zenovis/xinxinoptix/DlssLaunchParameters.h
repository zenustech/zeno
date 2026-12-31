#pragma once
#include <cuda/cstdint.h>
#include <vector_types.h>
#include "DlssMotion.h"

// RR-specific staging buffers. Normal/roughness is shared with OptiX through
// Params::normal_buffer; NGX receives its packed RGBA texture on stream 0.
struct DlssLaunchParameters
{
    float4 *color;
    ushort4 *diffuse;
    ushort4 *specular;
    float *depth;
    float *specularHitDistance;
    float2 *motion;
    const DlssMotionRecord *instances;
    uint32_t instanceCount;
    uint32_t historyValid;
    float2 jitter; // offset from pixel center, in render pixels
    uint32_t sampleIndex;
    uint32_t frameIndex;
    uint32_t enabled;
    uint32_t materialGuides;
    uint32_t reflectionMotion; // specularHitDistance storage becomes RG16F flow
    const float3 *lightPreviousMinusCurrent; // world displacement by analytic light index, null on holds
};
