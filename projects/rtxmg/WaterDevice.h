#pragma once
#include "WaterWake.h"
#include "WaterRain.h"
#include "Waterfall.h"

namespace zeno_water_device {
constexpr unsigned GridSegments = 8;
constexpr unsigned GridVertices = 81;
constexpr unsigned MaxDepth = 12;
// Ocean patches use a deeper dyadic lattice. Keep its coordinates integral
// until after subtracting the midpoint (8 segments x 2^24 patches).
constexpr unsigned OceanMaxDepth = 24;
// 27 levels still fit the signed cell lattice and the 28-bit patch keys.
constexpr unsigned PlanetMaxDepth = 27;
constexpr unsigned ObjectClusterBits = 18;
constexpr unsigned ObjectClusterSpan = 1u << ObjectClusterBits;
constexpr unsigned MaxSceneSurfaces = 64;
constexpr unsigned MaxCascades = 4;
constexpr unsigned CascadeRatio = 8;
// Stripe the bitset so a full-screen pond does not serialize every hit on one word.
constexpr unsigned HitMaskStripes = 64;
// Water uses transform for placement. The low bit of instance identifies
// clear ocean for reconstruction. Other bits hold the relative IOR, if needed.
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
    float radius; // Zero for the planar ocean. The sphere is anchored at the authored center.
};
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
// Fold a square onto an octahedron, then normalize. Opposite halves
// of each outer edge meet in reverse order, including at the south pole.
__device__ __forceinline__ float3 planetDirection(float u,float v,float* stretch=nullptr) {
    const float h=(1.f-fabsf(u))-fabsf(v);
    const float x=h<0.f?copysignf(1.f-fabsf(v),u):u;
    const float z=h<0.f?copysignf(1.f-fabsf(u),v):v;
    const float inv=rsqrtf(x*x+h*h+z*z);
    if(stretch)*stretch=inv;
    return make_float3(x*inv,h*inv,z*inv);
}
// R * (n.y - 1) loses the entire drop close to sea level in float.
__device__ __forceinline__ float planetRise(float radius,float3 n) {
    return radius*(n.y>0.f?-(n.x*n.x+n.z*n.z)/(1.f+n.y):n.y-1.f);
}
#endif
struct RiverGuide {
    const float4* banks; // Left/right XZ, followed by elevation, station and tangent.
    unsigned count,blocks;
};
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
__device__ __forceinline__ float3 riverPosition(const RiverGuide& g,float u,float v) {
    const float along=v*(g.count-1);
    const unsigned i=unsigned(fminf(along,float(g.count-2)));
    const auto a=g.banks[i],b=g.banks[i+1];
    const float x=a.x+u*(a.z-a.x),z=a.y+u*(a.w-a.y),t=along-i;
    const float h=g.banks[g.count+i].x;
    return make_float3(x+t*(b.x+u*(b.z-b.x)-x),h+t*(g.banks[g.count+i+1].x-h),
                       z+t*(b.y+u*(b.w-b.y)-z));
}
#endif
// Coordinates of two overlapping material parcels. The inactive parcel
// can be reseeded without moving any visible bubbles.
struct FoamParcels {
    float2 a,b;
    float phase;
};
struct ShoreField {
    // Height, incident wave gain, foam coverage, then submerged air for
    // render banks or vertical rate for the separate buoyancy query.
    const float4* cells;
    float x,z,scale;
    unsigned size;
    // Per-bank wetness, stranded foam, film and foam speed (1/64 m/s), plus
    // the transported foam displacement in local X/Z (two signed shorts).
    const uint2* contact;
    // Survives in the position-only motion history. Zero for liquid queries.
    float foamLift;
    const float* lakeDepth; // Signed metres for bounded water.
    RiverGuide river;
    // On rivers the speed byte holds freshness. With refinement, contact.y
    // points to a (bankRate+1)^2 block of coverage:16, turbulence:8,
    // freshness:8 and X/Z drift. Zero offset marks open water.
    unsigned bankRate;
    FoamParcels film;
};
constexpr int FlowSize=512;
constexpr int FilmScale=4,FilmSize=FlowSize*FilmScale;
constexpr int BubbleLayers=8;
constexpr float BubbleStep=.035f; // metres below the instantaneous surface
struct FlowField {
    // Immutable per render bank. Height, slopes, packed foam and entrained air.
    const float4* cells;
    float x,z,scale;
    unsigned hulls;
    float blend[MaxWakes];
    float scattering;
    const unsigned char* film; // Fine coverage, for shading only.
    const unsigned* bubbleLayers; // Two planes of four packed extinction samples. Render banks only.
};
// The adaptive cut uses the low four bits for edge stitching. Detached
// pieces reuse a patch slot and an indexed template instead of a grid.
constexpr unsigned PlatePatch=1u<<30,PlateSides=10,PlateTriangles=8*PlateSides;
constexpr unsigned PlateVertices=4*PlateSides+2;
constexpr unsigned PlateMotion=1u<<31;
constexpr unsigned IceRows=24,PlateCount=2*IceRows,ImpactFacets=10;
// Keep the alignment of the float3 bed followed by these records.
struct IcePoint { float x,z; };
struct IcePlate {
    float x,z,radius,c,s;
    float lift,dx,dz;
    float draft,top,snow;
    unsigned seed;
    IcePoint outline[PlateSides]; // Clockwise, in units of area-equivalent radius.
};
struct IceBreak {
    float dx,dz;             // Integrated current from the impact point.
    float radius,life;
    float rowLength,firstRow;
    IcePoint facets[ImpactFacets]; // Boundary n dot (x,z) <= radius.
    IcePlate plates[PlateCount];
};
struct IceField {
    float amount,thickness,patchSize,shore,flow,slush;
    unsigned seed,width,height;
    const float3* bed; // Freeze bias, undisturbed river grade and signed depth.
    const unsigned char* mask;
    float clarity,bubbles,cracks;
    float snowCover;
    float2 snowWind;
    unsigned snowSeed;
    const IceBreak* breaks;
    float refreeze;
    unsigned detached;
    unsigned pack;
    float ridgeHeight;
    float2 drift;
};
struct Surface {
    FallField fall;
    const float4* field;
    float center[3], size[2];
    OceanDomain ocean;
    float period, amplitude, boundaryWidth;
    float choppiness; // positive if a horizontal field follows the height grid
    float foamThreshold, foamLifetime;
    unsigned int resolution, cascades, ellipse, sbt, clusterIdBase;
    float objectToGeometry[12],geometryToObject[12];
    unsigned int flipWinding,transformed;
    float4 slopeMoments[MaxCascades]; // trace, slope-weighted mean k^2, xx - zz, 2*xz
    unsigned wakeCount;
    WakeSource wakes[MaxWakes];
    ShoreField shore;
    FlowField flow;
    unsigned long long foamTexture;
    float2 foamPulse;
    unsigned long long bubbleTexture;
    float bubblePhase;
    float crestDepth;
    Rain rain;
    IceField ice;
};
// Maps are in the water's rest plane. Each texel stores four depths at
// the same flat-interface entry point, so oblique rays interpolate in phase.
constexpr unsigned CausticSize=512;
constexpr unsigned CausticLevels=5;
struct CausticMap {
    const uint2* texels;
    float2 origin;
    float pitch;
    float3 sun;
    float ior;
    float4 depths;
};
// World-space rest plane for the water leg of direct sunlight. X/Z rows
// map a world point into the finite footprint, normalized to [-1,1].
struct SunInterface {
    float4 plane, x, z;
    float3 sun;
    float cosAngle, eta, maxDepth;
    unsigned ellipse;
};
// Slice zero holds the optical surface. The remaining planes accumulate
// reflected flux and its first moments along the flat-water ray direction.
constexpr unsigned ReflectionResolution = 448;
constexpr unsigned ReflectionLayers = 20;
struct ReflectionField {
    const ushort4* rays;
    unsigned width, height, layers;
    float2 origin; // first cell center, relative to the surface center
    float pitch, layerStep, flatFlux;
    float3 light;
    float f0, roughness;
    float4 x, y, z; // world to pool, relative to the rest-plane center
    float3 irradiance;
    float range, scale, angularRadius;
    unsigned movingWindow;
    unsigned texels() const { return width*height+(width*height/4)*layers; }
};
struct Launch {
    const Surface* surfaces;
    const Patch* patches;
    unsigned int surfaceCount, patchCount;
    CausticMap caustics;
    SunInterface interfaceSun;
    ReflectionField reflection;
};
struct SceneLaunch {
    const Launch* objects;
    unsigned int objectCount;
    HitMask* hits;
    unsigned long long sunMask, reflectionMask;
    // Native single-sample RR can reuse the display target until conversion.
    uchar4* reflectionLayer;
    // Positive half depth, kind, 32 bits of shading data, shutter coverage.
    // The projection kernels atomically publish the nearest complete record.
    unsigned long long* precipitation;
    unsigned long long mistMask;
};
enum WeatherKind : unsigned { Glint, WaterLens, Snowflake, LitDrop };
// Projected crystals are shared between CUDA and the scene visibility pass.
// The low byte is the fallback brightness for scenes with no light data.
struct SnowCrystal {
    static constexpr unsigned Shadow=1u<<8, Sheltered=1u<<9;
    float3 center,u,v,travel;
    float size,weight;
    unsigned texture,light;
};
struct SnowQueue {
    static constexpr unsigned Capacity=256, SmallCapacity=16384;
    unsigned count,smallCount;
    float3 key;
    SnowCrystal flakes[Capacity];
    SnowCrystal smallFlakes[SmallCapacity];
};
#if defined(__CUDACC__)
// RGBE keeps the analytic lighting in scene-linear units, before exposure.
// Reserve zero for misses. One pixel fits the existing display scratch slot.
__device__ __forceinline__ uchar4 packReflection(float3 rgb) {
    const float peak=fmaxf(rgb.x,fmaxf(rgb.y,rgb.z));
    if(!(peak>1.e-8f && peak<1.e30f))return {};
    const unsigned exponent=__float_as_uint(peak)>>23;
    const float scale=127.f*__uint_as_float((254u-exponent)<<23);
    return {static_cast<unsigned char>(fmaxf(0.f,rgb.x)*scale+.5f),
            static_cast<unsigned char>(fmaxf(0.f,rgb.y)*scale+.5f),
            static_cast<unsigned char>(fmaxf(0.f,rgb.z)*scale+.5f),
            static_cast<unsigned char>(exponent)};
}
__device__ __forceinline__ float3 unpackReflection(uchar4 p) {
    const float scale=__uint_as_float(unsigned(p.w)<<23)*(1.f/127.f);
    return {p.x*scale,p.y*scale,p.z*scale};
}
__device__ __forceinline__ float3 applyPrecipitation(float3 color,unsigned long long drop) {
    if(drop==~0ull)return color;
    const float a=float(drop&255u)*(1.f/255.f);
    const unsigned kind=unsigned(drop>>40)&255u;
    float3 tint;
    if(kind==LitDrop) {
        tint=unpackReflection({(unsigned char)(drop>>8),(unsigned char)(drop>>16),
                               (unsigned char)(drop>>24),(unsigned char)(drop>>32)});
    } else {
        const float light=float((drop>>8)&255u)*(1.f/255.f);
        const float y=fmaxf(0.f,.25f*color.x+.65f*color.y+.10f*color.z);
        const float l=light*(.55f*y+(kind==Snowflake?2.6f:1.6f)*sqrtf(y));
        tint={.93f*l,.98f*l,l};
    }
    return {color.x+a*(tint.x-color.x),color.y+a*(tint.y-color.y),color.z+a*(tint.z-color.z)};
}
#endif
}
