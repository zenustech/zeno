#pragma once
#include "WaterSettings.h"
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <type_traits>
#include <string>
#include <cuda_runtime.h>
#include <optix_types.h>
#include "WaterDevice.h"
static_assert(std::is_trivial_v<zeno_water_device::Launch>,"OptiX constant launch parameters require a trivial water descriptor");
struct SurfaceMotionInput;

namespace zeno::water {
// A geometry-specific SBT variant of an ordinary bound material. The material
// ID and callable remain the same as those used by conventional primitives.
inline std::string shaderKey(const std::string& material) { return "__structured_water__/"+material; }
struct View {
    std::array<float,3> eye;
    float projection;
    std::array<float,3> right{1,0,0},up{0,1,0},front{0,0,-1};
    float tanX=0,tanY=0;
};
struct Statistics {
    uint32_t clusters=0, triangles=0, minDepth=0, maxDepth=0;
    uint64_t revision=0, topologyRevision=0, bytes=0;
    // Published surface contents; camera-only tessellation keeps this stable.
    uint64_t contentRevision=0;
    double submitMs=0;
    float fftMs=0, tessellationMs=0, clasMs=0, gasMs=0, effectiveEdgePixels=0;
    bool pending=false, qualityLimited=false, reusedTopology=false;
};
void validate(const Settings& settings);
enum class Demand { None, Waves, Detail };
class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Runtime();
    ~Runtime();
    Runtime(const Runtime&)=delete;
    Runtime& operator=(const Runtime&)=delete;
    // One pending complete surface at most. Interactive frames retain the
    // previous complete surface while its replacement builds on another stream.
    bool update(OptixDeviceContext context,uint32_t maxSbt,const std::vector<Settings>& surfaces,View view,
                bool interactive,Demand demand=Demand::Detail);
    void rendered(cudaStream_t stream,bool auxiliary=false);
    static void resolveMotion(const SurfaceMotionInput&, Runtime* const* sources,
                              size_t count);
    void commitMotion();
    void clearMotion();
    OptixTraversableHandle handle() const;
    zeno_water_device::Launch launch() const;
    const Settings* activeSettings() const;
    Statistics statistics() const;
};
}
