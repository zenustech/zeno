#pragma once
#include "WaterSurface.h"

struct SurfaceMotionHit;

namespace zeno::water {
struct CausticSource {
    float3 sun{};
    float ior=0,spacing=0,focusDepth=0,cosAngle=1,fadeDepth=0;
};
struct SceneSurface {
    std::string key;
    Settings settings;
    bool visible=true;
    CausticSource caustics{};
};
struct PublishedSurface {
    std::string key;
    OptixTraversableHandle handle=0;
    uint64_t version=0;
    uint64_t contentVersion=0;
};
// Independent bodies keep independent GAS, FFT state and publication fences.
// The device directory lets them continue sharing material hit programs.
class SceneRuntime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    SceneRuntime();
    ~SceneRuntime();
    bool update(OptixDeviceContext context,uint32_t maxSbt,const std::vector<SceneSurface>& surfaces,View view,bool interactive);
    void rendered(cudaStream_t stream,bool auxiliary=false);
    void resolveMotion(const SurfaceMotionInput&);
    bool hasChoppyOcean() const;
    void stabilizeOcean(const SurfaceMotionHit* hits,const float2* motion,const float4* raw,
                        float3* output,unsigned width,unsigned height,unsigned frame,cudaSurfaceObject_t image);
    void commitMotion();
    void clearMotion();
    zeno_water_device::SceneLaunch launch() const;
    const std::vector<PublishedSurface>& publications() const;
    Statistics statistics() const;
};
} // namespace zeno::water
