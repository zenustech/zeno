#pragma once
#include "WaterSurface.h"
#include <functional>
#include <map>

namespace zeno_water_device { struct RainBatch; }
struct SurfaceMotionHit;
struct CameraInfo;

namespace zeno::water {
struct CausticSource {
    float3 sun{};
    float ior=0,spacing=0,focusDepth=0,cosAngle=1,fadeDepth=0;
    float reflectStrength=0,reflectDistance=0,reflectSpacing=0,roughness=0;
    float3 irradiance{};
    float angularRadius=0;
};
struct SceneSurface {
    std::string key;
    Settings settings;
    bool visible=true;
    CausticSource caustics{};
};
// Resolve the current frame's reflected illumination after native RR.
void compositeReflections(const uchar4* layer,const float* depth,float3* output,
                          unsigned width,unsigned height,float2 jitter);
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
    friend class PrecipitationRuntime;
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
struct WeatherLight {
    cudaTextureObject_t sky;
    float4 rotation[3];
    float strength;
    float3 key{},irradiance{};
    float radius=0,ambient=0;
    bool keyFromSky=false;
};
struct WeatherReceiver {
    const zeno_water_device::Surface* surface;
    std::array<float,12> world;
    float inverse[6]; // world XZ to surface XZ at its rest height
};
struct SnowMesh;
using TraceSnowShadows=std::function<void(zeno_water_device::SnowQueue*)>;
struct RainWorkspace;
struct RainMesh;
class PrecipitationRuntime {
    std::shared_ptr<SnowMesh> meshes;
    unsigned long long* layer=nullptr;
    unsigned char* flakes=nullptr;
    float* heights=nullptr;
    OptixTraversableHandle heightRoot=0;
    uint64_t heightRevision=0;
    std::shared_ptr<RainMesh> rainMesh;
    RainWorkspace* rainWorkspace=nullptr;
    size_t pixels=0;
public:
    PrecipitationRuntime()=default;
    PrecipitationRuntime(const PrecipitationRuntime&)=delete;
    PrecipitationRuntime& operator=(const PrecipitationRuntime&)=delete;
    PrecipitationRuntime(PrecipitationRuntime&& b) noexcept { *this=std::move(b); }
    PrecipitationRuntime& operator=(PrecipitationRuntime&& b) noexcept {
        meshes.swap(b.meshes);
        rainMesh.swap(b.rainMesh);
        std::swap(rainWorkspace,b.rainWorkspace);
        std::swap(layer,b.layer);std::swap(flakes,b.flakes);std::swap(pixels,b.pixels);
        std::swap(heights,b.heights);
        std::swap(heightRoot,b.heightRoot);
        std::swap(heightRevision,b.heightRevision);
        return *this;
    }
    ~PrecipitationRuntime();
    zeno_water_device::WeatherMap prepareMeshMap(const CameraInfo&);
    bool meshMapCurrent(OptixTraversableHandle root,uint64_t revision) const {
        return heights && heightRoot==root && heightRevision==revision;
    }
    void meshMapBuilt(OptixTraversableHandle root,uint64_t revision) {
        heightRoot=root;
        heightRevision=revision;
    }
    unsigned long long* project(const SceneRuntime* water,const std::map<std::string,Precipitation>& standalone,
                                const CameraInfo&,const WeatherLight&,unsigned width,unsigned height,
                                OptixDeviceContext context=nullptr,zeno_water_device::MeshWeather* weather=nullptr,
                                const TraceSnowShadows& traceSnow={});
    zeno_water_device::RainBatch* rainBatch() const;
    void shadeRain(const CameraInfo&,unsigned width,unsigned height,cudaStream_t) const;
    void clear();
};
} // namespace zeno::water
