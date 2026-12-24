#pragma once
#include "RainOptics.cuh"

namespace zeno::water {
struct RainWorkspace {
    zeno_water_device::RainBatch batch;
    WeatherLight source;
    float4 sky[snow::LensWidth*snow::LensHeight+1];
    float profiles[rain_optics::Entries];
};

namespace rain_optics {
using namespace snow;

__device__ float pixelSize(const Projection& p,float z) {
    const auto& c=p.camera;
    return c.height*z/(c.focal_length*p.height);
}
// Match the lens disk in PTKernel. In the drop's plane, its radius
// vanishes at the focus distance. Combine variances with the pixel filter.
__device__ float pixelFootprint(const Projection& p,float z) {
    const auto& c=p.camera;
    const float pixel=pixelSize(p,z);
    if(c.aperture<.05f || c.aperture>24.f)return pixel;
    const float blur=(c.focal_length/c.aperture)*(1.f-z/fmaxf(.01f,c.focal_distance));
    return sqrtf(pixel*pixel+blur*blur/.64f);
}

struct Exposure {
    float shutter,opticalDistance;
    Light light;
    const float* profiles;
};
struct Sample {
    float3 color;
    float depth,alpha;
};

constexpr unsigned Slices=64,Rings=31,Vertices=2+Rings*Slices,Keys=17;
constexpr float MeshRadius=10.f;
// A small per-frame atlas of resolved drop images. Allocate the largest
// tile to the leading lens. Tile sizes below these limits follow projection.
struct LensTile {
    ushort4* texels;
    unsigned side,phases;
    float pixels,blend;
    float3 x,y;
};
constexpr unsigned MaxTexels=512*512+256*256+(RainBatch::probes-2)*160*160;
struct RainLaunch {
    Projection projection;
    const RainWorkspace* workspace;
    OptixTraversableHandle gas;
    const uint3* faces;
    const float3* normals;
    ushort4* atlas;
};
struct RainWork {
    RainLaunch launch;
    LensTile tiles[RainBatch::probes];
};

__device__ Exposure exposureFor(const RainWorkspace& w,const Raindrop& f,const RainLighting& lighting) {
    const auto& s=w.source;
    Exposure e{f.shutter,f.opticalDistance,{s,s.sky?w.sky:nullptr,dot(s.key,s.key)>0.f?w.profiles:nullptr},w.profiles};
    e.light.source.irradiance*=lighting.keyVisibility;
    return e;
}

__device__ float probeBlend(const RainBatch& batch,float pixels) {
    const auto spare=batch.counts.largest[RainBatch::probes];
    const float cutoff=fmaxf(8.f,__uint_as_float(unsigned(spare>>32)));
    return rain::fade((pixels-cutoff)/5.f);
}
__device__ Exposure lensExposure(const RainWorkspace& w,const Raindrop& f,
                                const RainLighting& lighting,unsigned k,float pixels) {
    auto e=exposureFor(w,f,lighting);
    e.light.scene=w.batch.maps[k];
    e.light.blend=probeBlend(w.batch,pixels);
    return e;
}

// Conservative bound on the projected extent in equivalent sphere radii.
constexpr float MaxExtent=1.52f;
} // namespace rain_optics
} // namespace zeno::water
