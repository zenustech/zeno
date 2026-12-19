#pragma once
#include "WaterWake.h"

namespace zeno_water_device {
constexpr unsigned GridSegments = 8;
constexpr unsigned GridVertices = 81;
constexpr unsigned MaxDepth = 12;
// Ocean patches use a deeper dyadic lattice. Keep its coordinates integral
// until after subtracting the midpoint (8 segments x 2^24 patches).
constexpr unsigned OceanMaxDepth = 24;
constexpr unsigned ObjectClusterBits = 18;
constexpr unsigned ObjectClusterSpan = 1u << ObjectClusterBits;
constexpr unsigned MaxSceneSurfaces = 64;
constexpr unsigned MaxCascades = 4;
constexpr unsigned CascadeRatio = 8;
// Stripe the bitset so a full-screen pond does not serialize every hit on one word.
constexpr unsigned HitMaskStripes = 64;
// Water correspondence already stores the placement in transform. Its otherwise
// unused instance field distinguishes a primary ocean glass hit from other water.
constexpr unsigned OceanGlassHit = 1;
struct HitMask {
    unsigned long long detail[HitMaskStripes];
    unsigned long long waves[HitMaskStripes];
};
struct Patch {
    unsigned int x, y, depth, coarseEdges, surface;
};
struct OceanDomain {
    float x, z, width, fadeEnd; // width == 0 for a finite pool
};
struct Surface {
    const float4* field;
    float center[3], size[2];
    OceanDomain ocean;
    float period, amplitude, boundaryWidth;
    float choppiness; // positive if a horizontal field follows the height grid
    float foamThreshold, foamLifetime;
    unsigned int resolution, cascades, ellipse, sbt, clusterIdBase;
    float objectToGeometry[12],geometryToObject[12];
    unsigned int flipWinding,transformed;
    float2 slopeMoments[MaxCascades]; // slope variance, slope-weighted mean k^2
    unsigned wakeCount;
    WakeSource wakes[MaxWakes];
};
struct Launch {
    const Surface* surfaces;
    const Patch* patches;
    unsigned int surfaceCount, patchCount;
};
struct SceneLaunch {
    const Launch* objects;
    unsigned int objectCount;
    HitMask* hits;
};
}
