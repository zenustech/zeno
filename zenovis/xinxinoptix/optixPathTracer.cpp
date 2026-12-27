// this part of code is modified from nvidia's optix example
#include <glad/glad.h>  // Needs to be included before gl_interop

#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include "ClusterProfiling.h"
#include "RainBatch.h"
#include <zeno/utils/FrameCapture.h>
#include <zenovis/CameraSession.h>

#include <memory>
#include "SurfaceMaterialProgram.h"
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>

#include <sampleConfig.h>

#include <stdint.h>
#include <sutil/CUDAOutputBuffer.h>
#include <sutil/Camera.h>
#include <sutil/Exception.h>
#include <sutil/GLDisplay.h>
#include <sutil/Matrix.h>
#include <sutil/Trackball.h>
#include <sutil/sutil.h>
#include <sutil/vec_math.h>
#include <optix_stack_size.h>
#include <stb_image_write.h>
#include <tuple>
#ifdef __linux__
#include <unistd.h>
#include <stdio.h>
#endif

//#include <GLFW/glfw3.h>
#include "XAS.h"
#include "magic_enum.hpp"
#include "optixPathTracer.h"

#include <zeno/para/parallel_sort.h>
#include <zeno/para/parallel_scan.h>
#include <zeno/utils/log.h>
#include <zeno/utils/pfm.h>
#include <zeno/utils/zeno_p.h>
#include <zeno/utils/fileio.h>
#include <zeno/types/MaterialObject.h>
#include <zeno/types/UserData.h>
#include "optixVolume.h"
#include "zeno/core/Session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <cstring>

#include <iostream>
#include <mutex>
#include <string>
#include <vector>
#include <future>
#include <map>
#include <set>
#include <unordered_map>
#include "xinxinoptixapi.h"
#include "optiXStuff.h"
#include <zeno/utils/vec.h>
#include <zeno/utils/string.h>
#include <zeno/utils/envconfig.h>
#include <zeno/utils/orthonormal.h>
#include <zeno/types/LightObject.h>

#include <tinygltf/json.hpp>
#include <unordered_map>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "LightBounds.h"
#include "LightTree.h"

#include "ShaderBuffer.h"
#include "TypeCaster.h"

#include "LightBounds.h"
#include "LightTree.h"
#include "Portal.h"
#include "Scene.h"
#include "PathSamplingResources.h"
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
#include "SharcResources.h"
#endif

#include <curve/Hair.h>
#include <curve/optixCurve.h>

#include "ChiefDesignerEXR.h"
using namespace zeno::ChiefDesignerEXR;

#include "zeno/utils/image_proc.h"
#include "OptiXDenoiser.h"
#include "DlssDenoiser.h"
#include "DenoiserDisplay.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <string_view>

static CppTimer timer, localTimer;

namespace xinxinoptix {


enum class RaygenDenoiser { None, Optix, Dlss, DlssReflected };
static auto raygenConfig = std::make_tuple(false, RaygenDenoiser::None, false, false);

bool resize_dirty = false;
bool minimized    = false;

// Camera state
bool             camera_changed = true;
sutil::Camera    camera;
sutil::Trackball trackball;

// Mouse state
int32_t mouse_button = -1;

template <typename T>
struct Record
{
    __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

typedef Record<RayGenData>   RayGenRecord;
typedef Record<MissData>     MissRecord;

typedef Record<HitGroupData> HitGroupRecord;
typedef Record<const unsigned*> CallablesRecord;

std::optional<sutil::CUDAOutputBuffer<uchar4>> output_buffer_o;
std::optional<sutil::CUDAOutputBuffer<uchar4>> dlss_output_buffer_o;
using Vertex = float3;

struct PathTracerState
{
    bool hasTimelineMaterial = false;
    raii<CUdeviceptr>              d_uniforms;

    raii<CUstream>                       stream;
    raii<CUdeviceptr> accum_buffer_p;
    raii<CUdeviceptr> albedo_buffer_p;
    raii<CUdeviceptr> normal_buffer_p;

    raii<CUdeviceptr> accum_buffer_d;
    raii<CUdeviceptr> accum_buffer_s;
    raii<CUdeviceptr> accum_buffer_t;
    raii<CUdeviceptr> accum_buffer_b;
    raii<CUdeviceptr> accum_buffer_m;

    OptiXDenoiser denoiser;
    std::unique_ptr<zeno_path_sampling::Resources> pathSamplingResources;
    std::unique_ptr<DlssDenoiser> dlss;
    std::unique_ptr<DenoiserDisplay> denoiserDisplay;
    bool dlssReset = true;
    bool dlssFailed = false;
    bool dlssOutputActive = false;
    unsigned dlssTargetWidth = 0, dlssTargetHeight = 0;
    bool dlssWasRequested = false;
    bool dlssWasActive = false;
    int dlssRequestedPreset = 5;
    bool dlssSharcEnabled = false;
    unsigned dlssMaxBounce = 0;
    raii<CUdeviceptr> denoised_buffer;
    
    raii<CUdeviceptr> pick_buffer;
    // Queued before display DMA, so the existing display completion also
    // makes this tiny result available. The fence protects pinned storage
    // if rendering unwinds before reaching display completion.
    std::vector<PickInfo,CudaPinnedAllocator<PickInfo>> viewport_pick;
    CudaUploadFence viewport_pick_ready;

    raii<CUdeviceptr> finite_lights_ptr;

    PortalLightList  plights;
    DistantLightList dlights;

    //std::vector<Portal> portals; 
    
    raii<CUdeviceptr> sky_cdf_p;
    raii<CUdeviceptr> sky_start;
    // Host-only invalidation; Params keeps the last finalized GPU distribution.
    bool lightSelectionDirty = true;

    Params                         params;
    raii<CUdeviceptr>            d_params;
    raii<CUdeviceptr> cluster_view_transform;
    std::vector<OptixStaticTransform,CudaPinnedAllocator<OptixStaticTransform>> cluster_view_host;
    CudaUploadFence cluster_view_upload;
    OptixTraversableHandle cluster_view_handle{};
    CudaUploadFence render_resources_ready,render_complete;

    OptixShaderBindingTable sbt {};
    bool keep_cluster_history = false;
    bool cluster_two_sided_opaque = true;
    uint32_t cluster_history_limit = 16;
    uint32_t cluster_history_recovery = 0;
    bool cluster_history_bounded = false;
    void* viewport_pixels = nullptr;
    int viewport_width = 0, viewport_height = 0;
    cudaEvent_t frame_trace_begin=nullptr,frame_trace_end=nullptr;
    uint64_t sharc_clear_count = 0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    OptixShaderBindingTable sharc_update_sbt {};
    std::unique_ptr<SharcResources> sharc;
    bool sharc_reset_pending = true;
    bool sharc_failed = false;
    bool sharc_has_previous_camera = false;
    float3 sharc_previous_camera {};
    uint32_t sharc_frame_index = 0u;
    bool sharc_has_configuration = false;
    float sharc_scene_scale = 0.0f;
    bool sharc_material_demodulation = false;
    bool sharc_sh_encoding = false;
#endif
};


PathTracerState state;
static std::unique_ptr<zeno::framecapture::Recorder> queryTimingRecorder;

static void compact_triangle_vertex_attribute(const std::vector<Vertex>& attrib, std::vector<Vertex>& compactAttrib, std::vector<unsigned int>& vertIdsPerTri) {
    using id_t = unsigned int;
    using kv_t = std::pair<Vertex, id_t>;
    
    std::vector<kv_t> kvs(attrib.size());
#pragma omp parallel for
    for (auto i = 0; i < attrib.size(); ++i)
        kvs[i] = std::make_pair(attrib[i], (id_t)i);

    // sort
    auto compOp = [](const kv_t &a, const kv_t &b) {
        if (a.first.x < b.first.x) return true;
        else if (a.first.x > b.first.x) return false;
        if (a.first.y < b.first.y) return true;
        else if (a.first.y > b.first.y) return false;
        if (a.first.z < b.first.z) return true;

        return false;
    };
    zeno::parallel_sort(std::begin(kvs), std::end(kvs), compOp);

    // excl scan
    std::vector<id_t> mark(kvs.size()), offset(kvs.size());
#pragma omp parallel for
    for (auto i = /*not 0*/1; i < kvs.size(); ++i)
        if (kvs[i].first.x == kvs[i - 1].first.x && 
            kvs[i].first.y == kvs[i - 1].first.y && 
            kvs[i].first.z == kvs[i - 1].first.z)
            mark[i] = 1;
    zeno::parallel_inclusive_scan_sum(std::begin(mark), std::end(mark), 
        std::begin(offset), [](const auto &v) { return v; });
    auto numNewAttribs = offset.back() + 1;
    mark[0] = 1;

    compactAttrib.resize(numNewAttribs);
    vertIdsPerTri.resize(attrib.size());
#pragma omp parallel for
    for (auto i = 0; i < kvs.size(); ++i) {
        auto originalIndex = kvs[i].second;
        auto newIndex = offset[i];
        vertIdsPerTri[originalIndex] = newIndex;
        if (mark[i]) 
            compactAttrib[offset[i]] = kvs[i].first;
    }
}


//------------------------------------------------------------------------------
//
// Helper functions
// TODO: some of these should move to sutil or optix util header
//
//------------------------------------------------------------------------------

static void printUsageAndExit( const char* argv0 )
{
    std::cerr << "Usage  : " << argv0 << " [options]\n";
    std::cerr << "Options: --file | -f <filename>      File for image output\n";
    std::cerr << "         --launch-samples | -s       Number of samples per pixel per launch (default 16)\n";
    std::cerr << "         --no-gl-interop             Disable GL interop for display\n";
    std::cerr << "         --dim=<width>x<height>      Set image dimensions; defaults to 768x768\n";
    std::cerr << "         --help | -h                 Print this usage message\n";
    exit( 0 );
}


static void initLaunchParams( PathTracerState& state )
{
    auto& params = state.params;
    
    auto byte_size = params.width * params.height * sizeof( float3 );

    state.accum_buffer_p.resize(byte_size);
    params.accum_buffer = (float3*)(CUdeviceptr)state.accum_buffer_p;
    
    state.params.frame_buffer = nullptr;  // Will be set when output buffer is mapped
    //state.params.samples_per_launch = samples_per_launch;
    state.params.subframe_index     = 0u;
    state.params.history_samples = 0u;
}

static void handleCameraUpdate( Params& params )
{
    if( !camera_changed )
        return;
    camera_changed = false;
    camera.setAspectRatio( static_cast<float>( params.width ) / static_cast<float>( params.height ) );

    //params.eye = camera.eye();
    //camera.UVWFrame( params.U, params.V, params.W );
}


static void handleResize( sutil::CUDAOutputBuffer<uchar4>& output_buffer, Params& params, bool enable_aov)
{
    if( !resize_dirty )
        return;
    resize_dirty = false;


    output_buffer.resize( params.width, params.height );

    auto count = params.width * params.height;
    state.accum_buffer_p.resize( sizeof(float3) * count );

    if (!enable_aov) { count = 0; }

    state.accum_buffer_d.resize( sizeof(float3) * count );
    state.accum_buffer_s.resize( sizeof(float3) * count );
    state.accum_buffer_t.resize( sizeof(float3) * count );
    
    state.accum_buffer_m.resize( sizeof(ushort3) * count );
    state.accum_buffer_b.resize( sizeof(ushort1) * count );

    state.pick_buffer.resize(sizeof(PickInfo));
    if(state.viewport_pick.empty()) {
        state.viewport_pick.resize(1);
        state.viewport_pick_ready.record(0);
    }

    state.params.accum_buffer = (float3*)(CUdeviceptr)state.accum_buffer_p;
    state.params.accum_buffer_D = (float3*)(CUdeviceptr)state.accum_buffer_d;
    state.params.accum_buffer_S = (float3*)(CUdeviceptr)state.accum_buffer_s;
    state.params.accum_buffer_T = (float3*)(CUdeviceptr)state.accum_buffer_t;
    state.params.frame_buffer_M = (ushort3*)(CUdeviceptr)state.accum_buffer_m;
    state.params.accum_buffer_B = (ushort1*)(CUdeviceptr)state.accum_buffer_b;

    state.params.pick_buffer    = (PickInfo*)state.pick_buffer.handle;
    state.params.subframe_index = 0;
}

static void updateState(sutil::CUDAOutputBuffer<uchar4>& output_buffer, Params& params, bool enable_aov)
{
    zeno::cluster::TimelineRange timeline("OptiX: camera and resize");
    // Update params on device
    if( camera_changed || resize_dirty )
        params.subframe_index = 0;

    handleCameraUpdate( params );
    handleResize( output_buffer, params, enable_aov);
}


static void finalizeLightSelectionWeights(PathTracerState& state)
{
    if (!state.lightSelectionDirty) return;

    // Run after resource updates, once before the sample loop. Multiple setters
    // can invalidate this during scene loading; never publish a partial mixture.
    state.params.num_lights = defaultScene.lightsWrapper.g_lights.size();
    const auto& dlights = state.dlights;
    const auto& plights = state.plights;
    const bool distant = state.params.dlights_ptr != nullptr && !dlights.list.empty() &&
        dlights.cdf.size() == dlights.list.size() && LightSelection::positiveFinite(dlights.cdf.back());
    const bool portal = state.params.plights_ptr != nullptr && !plights.list.empty() &&
        plights.cdf.size() == plights.list.size() && LightSelection::positiveFinite(plights.cdf.back());

    state.params.lightSelection = LightSelection::fromScene(state.params, distant, portal);
    // Crest scattering and automatic caustics use a dominant direction.
    // The path tracer still samples and shadows all lights normally.
    state.params.waveLight = {};
    state.params.skySunRadius = 0.f;
    state.params.waveIrradiance = {};
    state.params.waveRadius = 0.f;
    if (distant) {
        float best = 0.f;
        for (const auto& light : dlights.list) {
            const auto& d = light.direction;
            const auto& c = light.color;
            const float power = light.intensity * (c[0] + c[1] + c[2]);
            const float length2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
            if (power > best && length2 > 0.f) {
                const float inv = 1.f / std::sqrt(length2);
                state.params.waveLight = make_float4(d[0]*inv, d[1]*inv, d[2]*inv, 1.f);
                state.params.waveIrradiance = make_float3(c[0],c[1],c[2])*light.intensity;
                const float extent=light.angle/180.f;
                state.params.waveRadius=1.41421356f*extent*extent;
                best = power;
            }
        }
    } else if (state.params.usingHdrSky && state.params.sky_strength > 0.f &&
               state.params.skynx && state.params.skyny && OptixUtil::sky_tex_ptr &&
               state.params.sky_texture == OptixUtil::sky_tex_ptr->texture) {
        state.params.waveLight = OptixUtil::sky_tex_ptr->skyHighlight;
        state.params.skySunRadius = OptixUtil::sky_tex_ptr->skySunRadius;
        state.params.waveRadius = state.params.skySunRadius;
        state.params.waveIrradiance = OptixUtil::sky_tex_ptr->skyIrradiance * state.params.sky_strength;
    }
    state.lightSelectionDirty = false;

    if (const char* timing = std::getenv("ZENO_OPTIX_RENDER_TIMING"); timing && timing[0] == '1') {
        zeno::log_info("Light selection finalized: local={}, distant={}, portal={}, hdr={}",
            state.params.lightSelection.pmf(LightSelection::Group::Local),
            state.params.lightSelection.pmf(LightSelection::Group::Distant),
            state.params.lightSelection.pmf(LightSelection::Group::Portal),
            state.params.lightSelection.pmf(LightSelection::Group::Environment));
    }
}

#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
static uint32_t normalizeSharcEntryCount(int requested)
{
    uint32_t result = 16u;
    const uint32_t target = static_cast<uint32_t>(std::max(requested, 16));
    while (result < target && result <= (1u << 30u)) {
        result <<= 1u;
    }
    return result;
}

static bool prepareSharc(PathTracerState& state)
{
    auto& user_data = zeno::getSession().userData();
    const bool reset_requested = user_data.get2<bool>("optix-sharc-reset", false);
    if (reset_requested) {
        user_data.set2("optix-sharc-reset", false);
        state.sharc_reset_pending = true;
        state.sharc_failed = false;
    }

    // Replay and viewport settings may change after shader preparation. Keep
    // this frame on the complete old variant until its replacement is ready.
    if (!user_data.get2<bool>("optix-sharc", true) || shaderFeaturesNeedUpdate() ||
        !OptixUtil::sharc_update_raygen_prog_group.handle) {
        if (state.params.sharc.pass != static_cast<uint32_t>(SharcPass::Disabled)) {
            // A later runtime re-enable must not reuse cache data that could
            // have gone stale while SHARC was disabled.
            state.sharc_reset_pending = true;
        }
        state.params.sharc = {};
        return false;
    }
    if (state.sharc_failed) {
        state.params.sharc = {};
        return false;
    }

    const float scene_scale = std::max(user_data.get2<float>("optix-sharc-scene-scale", 50.0f), 1.0e-4f);
    const bool material_demodulation = user_data.get2<bool>("optix-sharc-material-demodulation", false);
    const bool sh_encoding = user_data.get2<bool>("optix-sharc-sh-encoding", false);
    if (state.sharc_has_configuration &&
        (state.sharc_scene_scale != scene_scale ||
         state.sharc_material_demodulation != material_demodulation ||
         state.sharc_sh_encoding != sh_encoding)) {
        state.sharc_reset_pending = true;
    }

    const uint32_t entry_count = normalizeSharcEntryCount(user_data.get2<int>("optix-sharc-entries", 1 << 20));
    if (!state.sharc) {
        state.sharc = std::make_unique<SharcResources>();
    }

    const bool was_ready = state.sharc->ready();
    const uint32_t previous_entry_count = state.sharc->entryCount();
    std::string error;
    if (!state.sharc->initialize(entry_count, &error)) {
        zeno::log_error("SHARC disabled after initialization failure: {}", error);
        state.sharc_failed = true;
        state.params.sharc = {};
        return false;
    }

    if (state.sharc_reset_pending &&
        !state.sharc->clear(nullptr, &error)) {
        zeno::log_error("SHARC disabled after cache clear failure: {}", error);
        state.sharc_failed = true;
        state.params.sharc = {};
        return false;
    }
    if (state.sharc_reset_pending)
        ++state.sharc_clear_count;
    if (state.sharc_reset_pending || previous_entry_count != entry_count) {
        state.sharc_frame_index = 0u;
        state.sharc_has_previous_camera = false;
    }
    state.sharc_reset_pending = false;
    state.sharc_has_configuration = true;
    state.sharc_scene_scale = scene_scale;
    state.sharc_material_demodulation = material_demodulation;
    state.sharc_sh_encoding = sh_encoding;

    SharcLaunchParameters launch = {};
    launch.hashEntries = static_cast<uint64_t>(state.sharc->hashEntries());
    launch.accumulation = static_cast<uint64_t>(state.sharc->accumulation());
    launch.resolved = static_cast<uint64_t>(state.sharc->resolved());
    launch.capacity = state.sharc->entryCount();
    launch.frameIndex = state.sharc_frame_index;
    launch.pass = static_cast<uint32_t>(SharcPass::Query);
    launch.updateSpacing = static_cast<uint32_t>(std::max(
        user_data.get2<int>("optix-sharc-update-spacing", 5), 1));
    launch.sceneScale = scene_scale;
    launch.radianceScale = std::max(user_data.get2<float>("optix-sharc-radiance-scale", 1000.0f), 1.0e-4f);
    launch.roughnessMin = std::clamp(user_data.get2<float>("optix-sharc-roughness-min", 0.4f), 0.0f, 1.0f);
    launch.debugMode = user_data.get2<bool>("optix-sharc-debug", false) ? 1u : 0u;
    launch.materialDemodulation = material_demodulation ? 1u : 0u;
    launch.shEncoding = sh_encoding ? 1u : 0u;
    state.params.sharc = launch;

    if (!was_ready || previous_entry_count != entry_count) {
        zeno::log_info(
            "SHARC initialized: {} entries, {:.1f} MiB",
            entry_count,
            double(entry_count) *
                double(SharcResources::hashEntryStride() +
                       SharcResources::accumulationStride() +
                       SharcResources::resolvedStride()) /
                double(1u << 20u));
    }
    return true;
}

static bool launchSharcUpdate(PathTracerState& state)
{
    if (!state.sharc || !state.sharc->ready()) {
        return false;
    }

    const uint32_t saved_samples_per_launch = state.params.samples_per_launch;
    const bool saved_denoise = state.params.denoise;
    state.params.samples_per_launch = 1u;
    state.params.denoise = false;
    state.params.sharc.pass = static_cast<uint32_t>(SharcPass::Update);
    state.params.sharc.frameIndex = state.sharc_frame_index;

    const uint32_t update_spacing = std::max(state.params.sharc.updateSpacing, 1u);
    const uint32_t update_width = (state.params.width + update_spacing - 1u) / update_spacing;
    const uint32_t update_height = (state.params.height + update_spacing - 1u) / update_spacing;

    CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(state.d_params.handle), &state.params, sizeof(Params), cudaMemcpyHostToDevice, 0));
    OPTIX_CHECK(optixLaunch(
        OptixUtil::pipeline,
        0,
        static_cast<CUdeviceptr>(state.d_params.handle),
        sizeof(Params),
        &state.sharc_update_sbt,
        update_width,
        update_height,
        1));
    if(defaultScene.water)defaultScene.water->rendered(nullptr,true);
    if(defaultScene.megaSurfaces)defaultScene.megaSurfaces->rendered(nullptr,true);

    SharcResolveSettings settings = {};
    settings.camera_position[0] = state.params.cam.eye.x;
    settings.camera_position[1] = state.params.cam.eye.y;
    settings.camera_position[2] = state.params.cam.eye.z;
    const float3 previous_camera = state.sharc_has_previous_camera ?
        state.sharc_previous_camera : state.params.cam.eye;
    settings.camera_position_prev[0] = previous_camera.x;
    settings.camera_position_prev[1] = previous_camera.y;
    settings.camera_position_prev[2] = previous_camera.z;
    settings.scene_scale = state.params.sharc.sceneScale;
    settings.radiance_scale = state.params.sharc.radianceScale;
    auto& user_data = zeno::getSession().userData();
    settings.accumulation_frame_num = static_cast<uint32_t>(std::clamp(
        user_data.get2<int>("optix-sharc-accumulation-frames", 20), 1, 1024));
    settings.stale_frame_num_max = static_cast<uint32_t>(std::clamp(
        user_data.get2<int>("optix-sharc-stale-frames", 60), 1, 1024));
    // Refinement changes visibility, but the underlying scene and world-space
    // cache remain the same. In the opt-in preview mode, shorten adaptation
    // instead of discarding all cached lighting at every geometry publication.
    if (state.cluster_history_bounded) {
        settings.accumulation_frame_num = std::min(settings.accumulation_frame_num, state.cluster_history_limit);
        // Keep the configured eviction lifetime: sparse update pixels can
        // revisit a cell less frequently than this short adaptation window.
    }
    settings.frame_index = state.sharc_frame_index;

    std::string error;
    const bool resolved = state.sharc->resolve(settings, nullptr, &error);
    state.params.samples_per_launch = saved_samples_per_launch;
    state.params.denoise = saved_denoise;
    state.params.sharc.pass = static_cast<uint32_t>(SharcPass::Query);
    if (!resolved) {
        zeno::log_error("SHARC disabled after resolve failure: {}", error);
        state.sharc_failed = true;
        state.params.sharc = {};
        return false;
    }

    state.sharc_previous_camera = state.params.cam.eye;
    state.sharc_has_previous_camera = true;
    ++state.sharc_frame_index;
    state.params.sharc.frameIndex = state.sharc_frame_index;
    return true;
}
#endif

static void launchSubframe( uchar4* result_buffer_data, PathTracerState& state, bool denoise,
                            double* uploadMs=nullptr,double* launchMs=nullptr,double* fenceMs=nullptr,
                            cudaStream_t launchStream=nullptr,cudaEvent_t traceBegin=nullptr,double* launchThreadMs=nullptr)
{
    const auto begin=std::chrono::steady_clock::now();
    // All samples in this render reuse the finalized light selection.
    assert(!state.lightSelectionDirty);
    state.params.frame_buffer  = result_buffer_data;
    state.params.denoise = denoise;
    if(denoise == true) state.params.outside_random_number = 0;
    
        CUDA_CHECK(cudaMemcpyAsync((void*)state.d_params.handle,&state.params,sizeof(Params),cudaMemcpyHostToDevice,0));
        if(state.params.rainBatch) {
            // Once per projection, even if this frame has multiple sample launches.
            // All producers precede the existing nonblocking ray-stream fence.
            OPTIX_CHECK(optixLaunch(OptixUtil::pipeline,0,state.d_params.handle,sizeof(Params),&state.sbt,
                                    zeno_water_device::RainBatch::launchWidth,1,2));
            defaultScene.precipitation.shadeRain(state.params.cam,state.params.width,state.params.height,0);
            state.params.rainBatch=nullptr;
        }
        const auto uploaded=std::chrono::steady_clock::now();
        if(uploadMs)*uploadMs+=std::chrono::duration<double,std::milli>(uploaded-begin).count();
        if(launchStream) {
            // Scene/SBT/texture publication and parameters remain on stream 0.
            // The nonblocking ray stream waits only for this recorded prefix;
            // future feedback work on stream 0 cannot delay its display copy.
            state.render_resources_ready.record(0);
            CUDA_CHECK(cudaStreamWaitEvent(launchStream,state.render_resources_ready.event,0));
            if(traceBegin)CUDA_CHECK(cudaEventRecord(traceBegin,launchStream));
        }
        const auto launched=std::chrono::steady_clock::now();
        if(fenceMs)*fenceMs+=std::chrono::duration<double,std::milli>(launched-uploaded).count();

        const double launchThreadStart=launchThreadMs?zeno::framecapture::threadMs():0;
        {
                OPTIX_CHECK( optixLaunch(
                    OptixUtil::pipeline,
                    launchStream,
                    (CUdeviceptr)state.d_params.handle,
                    sizeof( Params ),
                    &state.sbt,
                    state.params.width,
                    state.params.height,
                    1) );
        }
        if(launchThreadMs)*launchThreadMs+=zeno::framecapture::threadMs()-launchThreadStart;
        if(launchMs)*launchMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-launched).count();
}

static void advanceAccumulation(Params& params) {
    params.pathSampling.sampleIndex+=params.samples_per_launch;
    if (++params.subframe_index == 0) {
        // Preserve the image weight even if a multi-year sequence wraps.
        params.subframe_index = 1;
        params.outside_random_number += 0x9e3779b9u;
    }
    if (params.history_samples < UINT32_MAX - 1)
        ++params.history_samples;
}


static void displaySubframe( sutil::CUDAOutputBuffer<uchar4>& output_buffer, sutil::GLDisplay& gl_display, PathTracerState& state , int fbo = 0 )
{
    // Display
    int framebuf_res_x = 0;  // The display's resolution (could be HDPI res)
    int framebuf_res_y = 0;  //
    framebuf_res_x = output_buffer.width();
    framebuf_res_y = output_buffer.height();
    //glfwGetFramebufferSize( window, &framebuf_res_x, &framebuf_res_y );
    gl_display.display(
            output_buffer.width(),
            output_buffer.height(),
            framebuf_res_x,
            framebuf_res_y,
            output_buffer.getPBO(),
            fbo);
    //output_buffer.getBuffer();
    //output_buffer_o.getHostPointer();
}

static void initCameraState()
{
    camera.setEye( make_float3( 278.0f, 273.0f, -900.0f ) );
    camera.setLookat( make_float3( 278.0f, 273.0f, 330.0f ) );
    camera.setUp( make_float3( 0.0f, 1.0f, 0.0f ) );
    camera.setFovY( 35.0f );
    camera_changed = true;

    trackball.setCamera( &camera );
    trackball.setMoveSpeed( 10.0f );
    trackball.setReferenceFrame(
            make_float3( 1.0f, 0.0f, 0.0f ),
            make_float3( 0.0f, 0.0f, 1.0f ),
            make_float3( 0.0f, 1.0f, 0.0f )
            );
    trackball.setGimbalLock( true );
}

static bool useClusterViewTransform()
{
    static const bool enabled=[] {
        const auto* v=std::getenv("ZENO_CLAS_CAMERA_TRANSFORM");
        return !(v && std::strcmp(v,"0")==0);
    }();
    return enabled && defaultScene.waterSettings.empty() && defaultScene.clusterAsset && defaultScene.clusterAsset->handle() &&
        !defaultScene.streamedGeometryInScene(defaultScene.clusterObjectName) &&
        defaultScene.clusterScenePlacements().size()==1 &&
        !defaultScene.hasDirtyLightIAS() && !defaultScene.lightsWrapper.lightIasHandle &&
        !defaultScene.staticRenderGroup && !defaultScene.dynamicRenderGroup;
}

void updateRootIAS()
{
    zeno::cluster::TimelineRange timeline("OptiX: root IAS");
    if(useClusterViewTransform()) {
        defaultScene.setStreamedMotionRoot(defaultScene.clusterObjectName,defaultScene.clusterAsset->handle(),
            defaultScene.clusterScenePlacements().front());
        defaultScene.maxNodeDepth=std::max(defaultScene.maxNodeDepth,uint8_t(3));
        // With one world-space CLAS child, a top-level transform needs no BVH
        // bounds refit when the camera moves. Its child is published only after
        // CLAS completion; stream 0 orders the upload after previous readers.
        OptixStaticTransform transform{};
        transform.child=defaultScene.clusterAsset->handle();
        const auto eye=state.params.cam.eye;
        auto camera=IdentityMatrix;camera[3]=-eye.x;camera[7]=-eye.y;camera[11]=-eye.z;
        const auto world=zeno::mega::compose(camera,defaultScene.clusterScenePlacements().front());
        const auto inverse=zeno::mega::inverse(world);
        std::copy(world.begin(),world.end(),transform.transform);
        std::copy(inverse.begin(),inverse.end(),transform.invTransform);
        if(state.cluster_view_host.empty() || std::memcmp(&state.cluster_view_host.front(),&transform,sizeof(transform))) {
            state.cluster_view_upload.wait();
            if(state.cluster_view_host.empty())state.cluster_view_host.resize(1);
            state.cluster_view_host.front()=transform;
            if(!state.cluster_view_transform.handle) {
                state.cluster_view_transform.resize(sizeof(transform));
                OPTIX_CHECK(optixConvertPointerToTraversableHandle(OptixUtil::context,state.cluster_view_transform.handle,
                    OPTIX_TRAVERSABLE_TYPE_STATIC_TRANSFORM,&state.cluster_view_handle));
                zeno::log_info("CLAS camera transform enabled: camera motion uses an upload without a root IAS build");
            }
            CUDA_CHECK(cudaMemcpyAsync((void*)state.cluster_view_transform.handle,state.cluster_view_host.data(),sizeof(transform),cudaMemcpyHostToDevice,0));
            state.cluster_view_upload.record(0);
        }
        defaultScene.cameraPos=eye;
        state.params.handle=state.cluster_view_handle;
        return;
    }
    defaultScene.make_scene(OptixUtil::context, state.params.cam.eye, true);
    state.params.handle = defaultScene.rootNode.handle;
    return;

    uint32_t MAX_INSTANCE_ID;
    optixDeviceContextGetProperty( OptixUtil::context, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID, &MAX_INSTANCE_ID, sizeof(MAX_INSTANCE_ID) );
    state.params.maxInstanceID = MAX_INSTANCE_ID;
}

// An edit with stable bindings needs only its numeric data. Avoid repacking
// headers or copying unrelated materials.
static bool uploadMaterialEdits(const OptixShaderBindingTable& sbt)
{
    using Change = OptixUtil::OptixShaderWrapper::BindingUpdate;
    auto& shaders = OptixUtil::rtMaterialShaders;
    if (!sbt.callablesRecordBase || sbt.callablesRecordCount != shaders.size() ||
        sbt.callablesRecordBase != static_cast<CUdeviceptr>(OptixUtil::d_callable_records)) return false;
    bool changed = false;
    for (const auto& shader : shaders) {
        if (shader.bindingUpdate == Change::Full) return false;
        changed |= shader.bindingUpdate == Change::Values;
    }
    if (!changed) return false;

    auto dest = sbt.callablesRecordBase + sizeof(CallablesRecord) * shaders.size();
    for (auto& shader : shaders) {
        const size_t bytes = shader.materialValues.size() * sizeof(unsigned);
        if (shader.bindingUpdate == Change::Values) {
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dest), shader.materialValues.data(),
                                  bytes, cudaMemcpyHostToDevice));
            shader.bindingUpdate = Change::None;
        }
        dest += bytes;
    }
    return true;
}

static void createSBT( PathTracerState& state, bool raygen=false)
{
    raii<CUdeviceptr>  &d_raygen_record = OptixUtil::d_raygen_record;
    const size_t raygen_record_size = sizeof( RayGenRecord );
    d_raygen_record.resize(raygen_record_size);

    RayGenRecord rg_sbt = {};
    OPTIX_CHECK( optixSbtRecordPackHeader( OptixUtil::raygen_prog_group, &rg_sbt ) );

    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr)d_raygen_record ),
                &rg_sbt,
                raygen_record_size,
                cudaMemcpyHostToDevice
                ) );

#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    raii<CUdeviceptr>& d_sharc_update_raygen_record = OptixUtil::d_sharc_update_raygen_record;
    if (OptixUtil::sharc_update_raygen_prog_group.handle) {
        d_sharc_update_raygen_record.resize(raygen_record_size);
        RayGenRecord sharc_update_rg_sbt = {};
        OPTIX_CHECK(optixSbtRecordPackHeader(OptixUtil::sharc_update_raygen_prog_group, &sharc_update_rg_sbt));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(static_cast<CUdeviceptr>(d_sharc_update_raygen_record)),
            &sharc_update_rg_sbt, raygen_record_size, cudaMemcpyHostToDevice));
    }
#endif

    raii<CUdeviceptr>  &d_miss_records = OptixUtil::d_miss_records;
    const size_t miss_record_size = sizeof( MissRecord );
    d_miss_records.resize(miss_record_size * RAY_TYPE_COUNT);

    MissRecord ms_sbt[2];
    OPTIX_CHECK_LOG( optixSbtRecordPackHeader( OptixUtil::radiance_miss_group,  &ms_sbt[0] ) );
    ms_sbt[0].data.bg_color = make_float4( 0.0f );
    OPTIX_CHECK_LOG( optixSbtRecordPackHeader( OptixUtil::occlusion_miss_group, &ms_sbt[1] ) );
    ms_sbt[1].data.bg_color = make_float4( 0.0f );

    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr&)d_miss_records ),
                ms_sbt,
                miss_record_size * RAY_TYPE_COUNT,
                cudaMemcpyHostToDevice
                ) );

    state.sbt.raygenRecord                = d_raygen_record;
    state.sbt.missRecordBase              = d_miss_records;
    state.sbt.missRecordStrideInBytes     = static_cast<uint32_t>( miss_record_size );
    state.sbt.missRecordCount             = RAY_TYPE_COUNT;
    //state.sbt.exceptionRecord;
    if (raygen) {
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_update_sbt = state.sbt;
        state.sharc_update_sbt.raygenRecord = d_sharc_update_raygen_record;
#endif
        return;
    }

    const auto shader_count = OptixUtil::rtMaterialShaders.size();

    const size_t hitgroup_record_size = sizeof( HitGroupRecord );
    const size_t hitgroup_record_count = shader_count * RAY_TYPE_COUNT;

    raii<CUdeviceptr>  &d_hitgroup_records = OptixUtil::d_hitgroup_records;
    d_hitgroup_records.resize(hitgroup_record_size * hitgroup_record_count);

    std::vector<HitGroupRecord> hitgroup_records(hitgroup_record_count);
    defaultScene.waterProjections.clear();
    state.hasTimelineMaterial = false;
    std::vector<CallablesRecord> callable_records(shader_count);

    // Store a single contiguous parameter block after the callable records.
    // Its lifetime is the SBT's. Both hit records and the callable point to it.
    auto& deviceCallables = OptixUtil::d_callable_records;
    const size_t recordsBytes = sizeof(CallablesRecord) * shader_count;
    std::vector<unsigned> values;
    for (const auto& shader : OptixUtil::rtMaterialShaders)
        values.insert(values.end(), shader.materialValues.begin(), shader.materialValues.end());
    deviceCallables.resize(recordsBytes + values.size() * sizeof(unsigned));
    const CUdeviceptr valuesBase = static_cast<CUdeviceptr>(deviceCallables) + recordsBytes;
    size_t valueOffset = 0;

    for( int j = 0; j < shader_count; ++j ) {

        auto& shader_ref = OptixUtil::rtMaterialShaders[j];
        const uint sbt_idx = RAY_TYPE_COUNT * j;

        OPTIX_CHECK( optixSbtRecordPackHeader( shader_ref.callable_prg->prog_group, &callable_records[j] ) );

        if (!shader_ref.isVol()) {

            HitGroupRecord rec = {};
            rec.data.waterGeometry=shader_ref.core->waterGeometry;
            if (!shader_ref.parameters.empty()) {

                const auto& json = shader_ref.parameters;

                if (json.contains("opacity")) {
                    rec.data.opacity = json["opacity"].template get<float>();
                } else {
                    rec.data.opacity = FLT_MAX;
                }
                if (json.contains("maskRGB")) {
                    const auto& rgb = json.at("maskRGB");
                    rec.data.maskRGB = make_uchar3(std::clamp(rgb.at(0).get<int>(), 0, 255),
                                                   std::clamp(rgb.at(1).get<int>(), 0, 255),
                                                   std::clamp(rgb.at(2).get<int>(), 0, 255));
                }
                rec.data.causticReceiver = json.value("causticReceiver", false);
                rec.data.causticCaster = json.value("causticCaster", false);
                if (json.contains("waterCaustics")) {
                    const auto& config = json.at("waterCaustics");
                    // Previously generated frame caches use the old field name.
                    const auto& direction = config.at(config.contains("lightDirection") ? "lightDirection" : "sun");
                    rec.data.waterOptics = {
                        make_float3(direction.at(0).get<float>(), direction.at(1).get<float>(), direction.at(2).get<float>()),
                        config.at("cosAngle").get<float>(), config.at("strength").get<float>(),
                        config.at("spacing").get<float>(), config.at("focusDepth").get<float>(),
                        config.at("fadeDepth").get<float>()
                    };
                    const float reflection=config.value("reflectionStrength",0.f);
                    if (rec.data.waterOptics.strength>0.f || reflection>0.f) {
                        const auto& w=rec.data.waterOptics;
                        auto& projection=defaultScene.waterProjections[j];
                        projection={w.sun,config.value("ior",1.333f),w.spacing,w.focusDepth,w.cosAngle,
                                    w.strength>0.f?w.fadeDepth:0.f};
                        projection.reflectStrength=reflection;
                        projection.reflectDistance=config.value("reflectionDistance",3.2f);
                        projection.reflectSpacing=config.value("reflectionSpacing",.025f);
                        projection.roughness=config.value("reflectionRoughness",.02f);
                    }
                } else {
                    rec.data.waterOptics = {};
                }
                rec.data.shadowClosestHit = json.value("shadowClosestHit",false);
                rec.data.sunInterface = shader_ref.core->materialOcclusionClosestHit && !rec.data.shadowClosestHit && json.contains("waterCaustics");
                rec.data.shadowTransparency = json.value("shadowTransparency",-1.f);
                rec.data.additiveEmission = json.value("additiveEmission",false);
                state.hasTimelineMaterial |= json.value("usesSceneFrame",false);

                auto hasomm = json.contains("omm");
                auto& jomm = hasomm? json["omm"] : nlohmann::json();
                if(!jomm.is_null() && !jomm.is_primitive()) {
                    rec.data.opacity = -1;
                    rec.data.binaryShadowTestDirectRay   = jomm["binaryShadowTestDirectRay"].template get<bool>();
                    rec.data.binaryShadowTestIndirectRay = jomm["binaryShadowTestIndirectRay"].template get<bool>();
                }
            } else {
                rec.data.opacity = FLT_MAX;
            }

            if (!shader_ref.materialValues.empty()) {
                auto* block = reinterpret_cast<const unsigned*>(valuesBase) + valueOffset;
                callable_records[j].data = block;
                rec.data.materialValues = block + shader_ref.uniformOffset;
                valueOffset += shader_ref.materialValues.size();
            }
            hitgroup_records[sbt_idx] = rec;

            for(int t=0;t<32;t++)
            {
                hitgroup_records[sbt_idx].data.textures[t] = shader_ref.getTexture(t);
            }

            hitgroup_records[sbt_idx+1] = hitgroup_records[sbt_idx]; // SBT for occlusion ray-type for ith material

            OPTIX_CHECK( optixSbtRecordPackHeader( shader_ref.core->m_radiance_hit_group, &hitgroup_records[sbt_idx] ) );
            const auto alpha = shader_ref.core->m_sphere_alpha_group.handle;
            const bool constantAlpha = rec.data.opacity == 1.f ||
                (rec.data.opacity >= 0.f && rec.data.shadowTransparency >= 0.f);
            OPTIX_CHECK( optixSbtRecordPackHeader( alpha && constantAlpha ? alpha :
                shader_ref.core->m_occlusion_hit_group.handle, &hitgroup_records[sbt_idx+1] ) );

        } else {

            HitGroupRecord rec = {};

                const auto& vdbs = shader_ref.vbds;
				for(uint t=0; t<min(vdbs.size(), 8ull); ++t)
				{
					auto vdb_key = vdbs[t];
                    if (defaultScene._vdb_grids_cached.count(vdb_key)==0) continue;

					auto vdb_ptr = defaultScene._vdb_grids_cached.at(vdb_key);
					rec.data.vdb_grids[t] = vdb_ptr->grids.front()->buffer.handle;
				}

            for(uint t=0;t<32;t++)
            {
                rec.data.textures[t] = shader_ref.getTexture(t);
            }
            if (!shader_ref.parameters.empty())
            {
                const auto json = shader_ref.parameters;

                if (json.contains("vol_depth")) {
                    rec.data.vol_depth = json["vol_depth"];
                }

                if (json.contains("vol_extinction")) {
                    rec.data.vol_extinction = json["vol_extinction"];
                }

                if (json.contains("vol_transmittance")) {
                    const auto tracking_name = json["vol_transmittance"].template get<std::string>();
                    rec.data.vol_transmittance = magic_enum::enum_cast<TransmittanceMethod>(tracking_name)
                        .value_or(TransmittanceMethod::RatioTracking);
                }
            }

            hitgroup_records[sbt_idx] = rec;
            hitgroup_records[sbt_idx+1] = rec;

            OPTIX_CHECK(optixSbtRecordPackHeader( shader_ref.core->m_radiance_hit_group, &hitgroup_records[sbt_idx] ) );
            OPTIX_CHECK(optixSbtRecordPackHeader( shader_ref.core->m_occlusion_hit_group, &hitgroup_records[sbt_idx+1] ) );
        }
        
        hitgroup_records[sbt_idx].data.dc_index = j;
        hitgroup_records[sbt_idx+1].data.dc_index = j;
    }

    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr)d_hitgroup_records ),
                hitgroup_records.data(),
                hitgroup_record_size*hitgroup_records.size(),
                cudaMemcpyHostToDevice
                ) );

    state.sbt.hitgroupRecordBase          = d_hitgroup_records;
    state.sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>( hitgroup_record_size );
    state.sbt.hitgroupRecordCount         = hitgroup_records.size();

    {
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(static_cast<CUdeviceptr>(deviceCallables)),
                              callable_records.data(), recordsBytes, cudaMemcpyHostToDevice));
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(valuesBase), values.data(),
                                  values.size() * sizeof(unsigned), cudaMemcpyHostToDevice));

        for (auto& shader : OptixUtil::rtMaterialShaders)
            shader.bindingUpdate = OptixUtil::OptixShaderWrapper::BindingUpdate::None;
        state.sbt.callablesRecordBase          = deviceCallables;
        state.sbt.callablesRecordStrideInBytes = sizeof(CallablesRecord);
        state.sbt.callablesRecordCount         = shader_count;
    }

#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    state.sharc_update_sbt = state.sbt;
    state.sharc_update_sbt.raygenRecord = d_sharc_update_raygen_record;
#endif
}


static void detectHuangrenxunHappiness() {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    zeno::log_info("CUDA graphic card name: {}", prop.name);
    zeno::log_info("CUDA compute capability: {}.{}", prop.major, prop.minor);
    zeno::log_info("CUDA total global memory: {} MB", float(prop.totalGlobalMem / 1048576.0f));

    int driverVersion, runtimeVersion;
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
    zeno::log_info("CUDA driver version: {}.{}",
           driverVersion / 1000, (driverVersion % 100) / 10);
    zeno::log_info("CUDA runtime version: {}.{}",
           runtimeVersion / 1000, (runtimeVersion % 100) / 10);
}

//------------------------------------------------------------------------------
//
// Main
//
//------------------------------------------------------------------------------


#ifdef OPTIX_BASE_GL
std::optional<sutil::GLDisplay> gl_display_o;
#endif

sutil::CUDAOutputBufferType output_buffer_type = sutil::CUDAOutputBufferType::GL_INTEROP;
void optixinit( int argc, char* argv[] )
{
    state.params.width                             = 768;
    state.params.height                            = 768;

    //
    // Parse command line options
    //

    std::string outfile;
    for( int i = 1; i < argc; ++i )
    {
        const std::string arg = argv[i];
        if( arg == "--help" || arg == "-h" )
        {
            printUsageAndExit( argv[0] );
        }
        else if( arg == "--no-gl-interop" )
        {
            output_buffer_type = sutil::CUDAOutputBufferType::CUDA_DEVICE;
        }
        else if( arg == "--file" || arg == "-f" )
        {
            if( i >= argc - 1 )
                printUsageAndExit( argv[0] );
            outfile = argv[++i];
        }
        else if( arg.substr( 0, 6 ) == "--dim=" )
        {
            const std::string dims_arg = arg.substr( 6 );
            int w, h;
            sutil::parseDimensions( dims_arg.c_str(), w, h );
            state.params.width  = w;
            state.params.height = h;
        }
        else if( arg == "--launch-samples" || arg == "-s" )
        {
            if( i >= argc - 1 )
                printUsageAndExit( argv[0] );
            //samples_per_launch = atoi( argv[++i] );
        }
        else
        {
            std::cerr << "Unknown option '" << argv[i] << "'\n";
            printUsageAndExit( argv[0] );
        }
    }
#ifndef OPTIX_BASE_GL
    output_buffer_type = sutil::CUDAOutputBufferType::CUDA_DEVICE;
#endif

    detectHuangrenxunHappiness();
        initCameraState();

        //
        // Set up OptiX state
        //
        //createContext( state );
        OptixUtil::createContext();
        OptixUtil::configureAsyncMemoryPool();

    if(!state.stream.handle)CUDA_CHECK(cudaStreamCreateWithFlags(&state.stream.reset(),cudaStreamNonBlocking));
    state.d_params.resize( sizeof( Params ) );

    if (!output_buffer_o) {
      output_buffer_o.emplace(
          output_buffer_type,
          state.params.width,
          state.params.height
      );
      output_buffer_o->setStream( 0 );
    }
#ifdef OPTIX_BASE_GL
        if (!gl_display_o) {
            gl_display_o.emplace(sutil::BufferImageFormat::UNSIGNED_BYTE4);
        }
#endif
    xinxinoptix::update_procedural_sky(zeno::vec2f(-60, 45), 1, zeno::vec2f(0, 0), 0, 0.1,
                                       1.0, 0.0, 6500.0);
    xinxinoptix::using_hdr_sky(true);
    xinxinoptix::show_background(false);
    std::string parent_path;
#ifdef __linux__
    char path[1024];
    getcwd(path, sizeof(path));
    auto cur_path = std::string(path);
#else
    auto cur_path = std::string(_pgmptr);
    cur_path = cur_path.substr(0, cur_path.find_last_of("\\"));
#endif

    OptixUtil::default_sky_tex = cur_path + "/hdr/Panorama.hdr";
    OptixUtil::sky_tex = OptixUtil::default_sky_tex;

    OptixUtil::setSkyTexture(OptixUtil::sky_tex.value());
    xinxinoptix::update_hdr_sky(0, {0, 0, 0}, 0.8);
}

static std::map<std::string, LightDat> lightdats;
static std::vector<float2>  triangleLightCoords;
static std::vector<float3>  triangleLightNormals;

const std::map<std::string, LightDat> &get_lightdats() {
    return lightdats;
}

void unload_light(){

    state.lightSelectionDirty = true;

    lightdats.clear();
    triangleLightCoords.clear();
    triangleLightNormals.clear();

    state.dlights = {};
    state.plights = {};

    state.params.dlights_ptr = 0llu;
    state.params.plights_ptr = 0llu;

    OptixUtil::portal_delayed.reset();

//    std::cout << "Lights unload done. \n"<< std::endl;
}

void load_triangle_light(std::string const &key, LightDat& ld,
                        const zeno::vec3f &v0,  const zeno::vec3f &v1,  const zeno::vec3f &v2, 
                        const zeno::vec3f *pn0, const zeno::vec3f *pn1, const zeno::vec3f *pn2,
                        const zeno::vec3f *uv0, const zeno::vec3f *uv1, const zeno::vec3f *uv2) {

    ld.v0.assign(v0.begin(), v0.end());
    ld.v1.assign(v1.begin(), v1.end());
    ld.v2.assign(v2.begin(), v2.end());

    ld.normalBufferOffset = UINT_MAX;
    ld.coordsBufferOffset = UINT_MAX;

    if (pn0 != nullptr && pn1 != nullptr && pn2 != nullptr) {
        ld.normalBufferOffset = triangleLightNormals.size();
        triangleLightNormals.push_back(*(float3*)pn0);
        triangleLightNormals.push_back(*(float3*)pn1);
        triangleLightNormals.push_back(*(float3*)pn2);
    }

    if (uv0 != nullptr && uv1 != nullptr && uv2 != nullptr) {
        ld.coordsBufferOffset = triangleLightCoords.size();
        triangleLightCoords.push_back(*(float2*)uv0);
        triangleLightCoords.push_back(*(float2*)uv1);
        triangleLightCoords.push_back(*(float2*)uv2);
    }

    lightdats[key] = ld;
}

void load_light(std::string const &key, LightDat& ld, float const*v0, float const*v1, float const*v2) {

    ld.v0.assign(v0, v0 + 3);
    ld.v1.assign(v1, v1 + 3);
    ld.v2.assign(v2, v2 + 3);
    
    lightdats[key] = ld;
}
void update_hdr_sky(float sky_rot, zeno::vec3f sky_rot3d, float sky_strength) {

    state.lightSelectionDirty |= state.params.sky_strength != sky_strength;
    state.params.sky_strength = sky_strength;

    glm::mat4 rotation(1.0f);
    rotation = glm::rotate(rotation, glm::radians(sky_rot)     , glm::vec3(0,1,0));
    rotation = glm::rotate(rotation, glm::radians(sky_rot3d[2]), glm::vec3(0,0,1));
    rotation = glm::rotate(rotation, glm::radians(sky_rot3d[0]), glm::vec3(1,0,0));
    rotation = glm::rotate(rotation, glm::radians(sky_rot3d[1]), glm::vec3(0,1,0));

    auto tmp = glm::transpose(rotation);
    auto ptr = glm::value_ptr(tmp);
    memcpy(state.params.sky_rotation, ptr, sizeof(float)*12);
    
    tmp = glm::transpose(glm::inverse(rotation));
    ptr = glm::value_ptr(tmp);
    memcpy(state.params.sky_onitator, ptr, sizeof(float)*12);
}
void update_hdr_sky(zeno::vec3f sky_rot3d, float sky_strength) {

    state.lightSelectionDirty |= state.params.sky_strength != sky_strength;
    state.params.sky_strength = sky_strength;
    auto glm_sky_rot3d = zeno::bit_cast<glm::vec3>(sky_rot3d);
    glm_sky_rot3d = glm::radians(glm_sky_rot3d);

    auto q = glm::quat(glm_sky_rot3d);
    glm::mat4 rotation = glm::toMat4(q);

    auto tmp = glm::transpose(rotation);
    auto ptr = glm::value_ptr(tmp);
    memcpy(state.params.sky_rotation, ptr, sizeof(float)*12);

    tmp = glm::transpose(glm::inverse(rotation));
    ptr = glm::value_ptr(tmp);
    memcpy(state.params.sky_onitator, ptr, sizeof(float)*12);
}

glm::vec3 realtime_rotate_sky(glm::vec3 rot_value) {
    glm::mat4 tmp(1.0f);
    auto ptr = glm::value_ptr(tmp);
    memcpy(ptr, state.params.sky_rotation, sizeof(float)*12);
    auto rotation = glm::transpose(tmp);
    rotation = glm::rotate(rotation, rot_value[0], {1, 0, 0});
    rotation = glm::rotate(rotation, rot_value[1], {0, 1, 0});
    rotation = glm::rotate(rotation, rot_value[2], {0, 0, 1});
    glm::quat q2 = glm::quat_cast(rotation);
    glm::vec3 euler2 = glm::eulerAngles(q2);
    {
        auto tmp = glm::transpose(rotation);
        auto ptr = glm::value_ptr(tmp);
        memcpy(state.params.sky_rotation, ptr, sizeof(float)*12);

        tmp = glm::transpose(glm::inverse(rotation));
        ptr = glm::value_ptr(tmp);
        memcpy(state.params.sky_onitator, ptr, sizeof(float)*12);
    }
    return euler2;
}

void using_hdr_sky(bool enable) {
    state.lightSelectionDirty |= state.params.usingHdrSky != int(enable);
    state.params.usingHdrSky = enable;
}

void show_background(bool enable) {
    if (enable != state.params.show_background) {
        state.params.show_background = enable;
        state.params.subframe_index = 0;
    }
}

void updatePortalLights(const std::vector<Portal>& portals) {

    state.lightSelectionDirty = true;

    auto find = OptixUtil::tex_lut.find({OptixUtil::sky_tex.value(), false});
    auto &tex = find->second;

    auto& pll = state.plights;
    auto& pls = pll.list;
    pls.clear();
    pls.reserve(std::max(portals.size(), size_t(0)) );

    glm::mat4 rotation(1.0); 
    memcpy(glm::value_ptr(rotation), state.params.sky_rotation, sizeof(float)*12);
    rotation = glm::transpose(rotation);
    
    glm::mat4* rotation_ptr = nullptr;
    if ( glm::mat4(1.0f) != rotation ) {
        rotation_ptr = &rotation;
    }

    for (auto& portal : portals) {
        auto pl = PortalLight(portal, (float3*)tex->rawData.data(), tex->width, tex->height, rotation_ptr);
        pls.push_back(std::move(pl));
    }

    state.params.plights_ptr = (void*)pll.upload();
}

void updateDistantLights(std::vector<zeno::DistantLightData>& dldl) 
{
    state.lightSelectionDirty = true;
    if (dldl.empty()) {
        state.dlights = {};
        state.params.dlights_ptr = 0u;
        return;
    }

    float power = 0.0f;

    std::vector<float> cdf; cdf.reserve(dldl.size());

    for (auto& dld : dldl) {
        auto ppp = dld.color * dld.intensity;
        power += (ppp[0] + ppp[1] + ppp[2]) / 3.0f;
        cdf.push_back(power);
    }

    for(auto& c : cdf) {
        c /= power;
    }

    state.dlights = DistantLightList {dldl, cdf};
    state.params.dlights_ptr = (void*)state.dlights.upload();
}

void update_procedural_sky(
    zeno::vec2f sunLightDir,
    float sunLightSoftness,
    zeno::vec2f windDir,
    float timeStart,
    float timeSpeed,
    float sunLightIntensity,
    float colorTemperatureMix,
    float colorTemperature
){

    auto &ud = zeno::getSession().userData();
    sunLightDir[1] = clamp(sunLightDir[1], -90.f, 90.f);
    state.params.sunLightDirY = sin(sunLightDir[1] / 180.f * M_PI);
    state.params.sunLightDirX = cos(sunLightDir[1] / 180.f * M_PI) * sin(sunLightDir[0] / 180.f * M_PI);
    state.params.sunLightDirZ = cos(sunLightDir[1] / 180.f * M_PI) * cos(sunLightDir[0] / 180.f * M_PI);

    windDir[1] = clamp(windDir[1], -90.f, 90.f);
    state.params.windDirY = sin(windDir[1] / 180.f * M_PI);
    state.params.windDirX = cos(windDir[1] / 180.f * M_PI) * sin(windDir[0] / 180.f * M_PI);
    state.params.windDirZ = cos(windDir[1] / 180.f * M_PI) * cos(windDir[0] / 180.f * M_PI);

    state.params.sunSoftness = clamp(sunLightSoftness, 0.01f, 1.0f);
    state.params.sunLightIntensity = sunLightIntensity;
    state.params.colorTemperatureMix = clamp(colorTemperatureMix, 0.00f, 1.0f);
    state.params.colorTemperature = clamp(colorTemperature, 1000.0f, 40000.0f);

    int frameid = ud.get2<int>("frameid", 0);
    state.params.elapsedTime = timeStart + timeSpeed * frameid;
}

static void addTriangleLightGeo(float3 p0, float3 p1, float3 p2) {
    auto& geo = defaultScene.lightsWrapper._triangleLightGeo;
    geo.push_back(p0); geo.push_back(p1); geo.push_back(p2);
}

static void addLightPlane(float3 p0, float3 v1, float3 v2, float3 normal)
{
    float3 vert0 = p0, vert1 = p0 + v1, vert2 = p0 + v2, vert3 = p0 + v1 + v2;

    auto& geo = defaultScene.lightsWrapper._planeLightGeo;

    geo.push_back(make_float3(vert0.x, vert0.y, vert0.z));
    geo.push_back(make_float3(vert1.x, vert1.y, vert1.z));
    geo.push_back(make_float3(vert3.x, vert3.y, vert3.z));
   
    geo.push_back(make_float3(vert0.x, vert0.y, vert0.z));
    geo.push_back(make_float3(vert3.x, vert3.y, vert3.z));
    geo.push_back(make_float3(vert2.x, vert2.y, vert2.z));
}

static void addLightSphere(float3 center, float radius) 
{
    float4 vt {center.x, center.y, center.z, radius};
    defaultScene.lightsWrapper._sphereLightGeo.push_back(vt);
}

static int uniformBufferInitialized = false;
// void optixUpdateUniforms(std::vector<float4> & inConstants) 
void optixUpdateUniforms(void *inConstants, std::size_t size) {
    if (uniformBufferInitialized) {
        return;
    }

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>( &state.d_uniforms.reset() ), sizeof(float4)*size));

    CUDA_CHECK(cudaMemset(reinterpret_cast<char *>((CUdeviceptr &)state.d_uniforms), 0, sizeof(float4)*size));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>((CUdeviceptr)state.d_uniforms), (float4*)inConstants,
                          sizeof(float4)*size, cudaMemcpyHostToDevice));
    
    state.params.d_uniforms = (float4*)state.d_uniforms.handle;
    uniformBufferInitialized = true;
}

static void buildLightPlanesGAS( PathTracerState& state, std::vector<Vertex>& lightMesh, raii<CUdeviceptr>& bufferGas, OptixTraversableHandle& handleGas)
{
    if (lightMesh.empty()) {
        handleGas = 0;
        bufferGas.reset();
        return;
    }

    const size_t vertices_size_in_bytes = lightMesh.size() * sizeof( Vertex );

    raii<CUdeviceptr> d_lightMesh;
    
    CUDA_CHECK( cudaMallocAsync( reinterpret_cast<void**>( &d_lightMesh ), vertices_size_in_bytes, 0 ) );
    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr&)d_lightMesh ),
                lightMesh.data(), vertices_size_in_bytes,
                cudaMemcpyHostToDevice 
                ) );

    std::vector<uint32_t> triangle_input_flags(1, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);

    OptixBuildInput triangle_input                           = {};
    triangle_input.type                                      = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triangle_input.triangleArray.vertexFormat                = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangle_input.triangleArray.vertexStrideInBytes         = sizeof( Vertex );
    triangle_input.triangleArray.numVertices                 = static_cast<uint32_t>( lightMesh.size() );
    triangle_input.triangleArray.vertexBuffers               = lightMesh.empty() ? nullptr : &d_lightMesh;
    triangle_input.triangleArray.flags                       = triangle_input_flags.data();
    triangle_input.triangleArray.numSbtRecords               = 1; // g_lightMesh.empty() ? 1 : g_mtlidlut.size();
    triangle_input.triangleArray.sbtIndexOffsetBuffer        = 0;
    // triangle_input.triangleArray.sbtIndexOffsetSizeInBytes   = sizeof( uint32_t );
    // triangle_input.triangleArray.sbtIndexOffsetStrideInBytes = sizeof( uint32_t );

    OptixAccelBuildOptions accel_options {};
    accel_options.operation  = OPTIX_BUILD_OPERATION_BUILD;
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS | OPTIX_BUILD_FLAG_ALLOW_RANDOM_INSTANCE_ACCESS;
    
    buildXAS(OptixUtil::context, accel_options, triangle_input, bufferGas, handleGas);
}

static void buildLightSpheresGAS( PathTracerState& state, std::vector<float4>& lightSpheres, raii<CUdeviceptr>& bufferGas, OptixTraversableHandle& handleGas) {

    if (lightSpheres.empty()) {
        handleGas = 0;
        bufferGas.reset();
        return;
    }

    // Built-in OptiX spheres cull exit hits. Analytic custom spheres also
    // support cameras/scattering points inside a two-sided emitter.
    std::vector<OptixAabb> bounds;
    bounds.reserve(lightSpheres.size());
    const float infinity=std::numeric_limits<float>::infinity();
    for (const auto& sphere : lightSpheres) {
        const float r=std::abs(sphere.w);
        // Round outward so small spheres keep conservative bounds far from zero.
        bounds.push_back({std::nextafter(sphere.x-r,-infinity),std::nextafter(sphere.y-r,-infinity),std::nextafter(sphere.z-r,-infinity),
                          std::nextafter(sphere.x+r, infinity),std::nextafter(sphere.y+r, infinity),std::nextafter(sphere.z+r, infinity)});
    }
    raii<CUdeviceptr> d_bounds;
    CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&d_bounds.reset()),bounds.size()*sizeof(OptixAabb),0));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_bounds.handle),bounds.data(),bounds.size()*sizeof(OptixAabb),cudaMemcpyHostToDevice));
    uint32_t flags=OPTIX_GEOMETRY_FLAG_NONE;
    OptixBuildInput sphere_input{};
    sphere_input.type=OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    sphere_input.customPrimitiveArray.aabbBuffers=&d_bounds.handle;
    sphere_input.customPrimitiveArray.numPrimitives=unsigned(bounds.size());
    sphere_input.customPrimitiveArray.flags=&flags;
    sphere_input.customPrimitiveArray.numSbtRecords=1;
    OptixAccelBuildOptions accel_options{};
    accel_options.operation=OPTIX_BUILD_OPERATION_BUILD;
    accel_options.buildFlags=OPTIX_BUILD_FLAG_ALLOW_COMPACTION |
        OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS | OPTIX_BUILD_FLAG_ALLOW_RANDOM_INSTANCE_ACCESS;

    buildXAS(OptixUtil::context, accel_options, sphere_input, bufferGas, handleGas);
}

static void buildLightTrianglesGAS( PathTracerState& state, std::vector<float3>& lightMesh, raii<CUdeviceptr>& bufferGas, OptixTraversableHandle& handleGas)
{
    if (lightMesh.empty()) {
        handleGas = 0;
        bufferGas.reset();
        return;
    }

    const size_t vertices_size_in_bytes = lightMesh.size() * sizeof( float3 );

    raii<CUdeviceptr> d_lightMesh;
    
    CUDA_CHECK( cudaMallocAsync( reinterpret_cast<void**>( &d_lightMesh ), vertices_size_in_bytes, 0 ) );
    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr&)d_lightMesh ),
                lightMesh.data(), vertices_size_in_bytes,
                cudaMemcpyHostToDevice 
                ) );

    std::vector<uint32_t> triangle_input_flags(1, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);

    OptixBuildInput triangle_input                           = {};
    triangle_input.type                                      = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triangle_input.triangleArray.vertexFormat                = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangle_input.triangleArray.vertexStrideInBytes         = sizeof( float3 );
    triangle_input.triangleArray.numVertices                 = static_cast<uint32_t>( lightMesh.size() );
    triangle_input.triangleArray.vertexBuffers               = lightMesh.empty() ? nullptr : &d_lightMesh;
    triangle_input.triangleArray.flags                       = triangle_input_flags.data();
    triangle_input.triangleArray.numSbtRecords               = 1;
    triangle_input.triangleArray.sbtIndexOffsetBuffer        = 0;
    // triangle_input.triangleArray.sbtIndexOffsetSizeInBytes   = sizeof( uint32_t );
    // triangle_input.triangleArray.sbtIndexOffsetStrideInBytes = sizeof( uint32_t );

    OptixAccelBuildOptions accel_options {};
    accel_options.operation  = OPTIX_BUILD_OPERATION_BUILD;
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS | OPTIX_BUILD_FLAG_ALLOW_RANDOM_INSTANCE_ACCESS;
    
    buildXAS(OptixUtil::context, accel_options, triangle_input, bufferGas, handleGas);
}

template <class T>
static bool sameLightGeometry(const std::vector<T>& lhs, const std::vector<T>& rhs)
{
    return lhs.size() == rhs.size()
        && (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(T)) == 0);
}

void buildLightTree() {
    state.lightSelectionDirty = true;
    camera_changed = true;
    state.finite_lights_ptr.reset();

    state.params.lightTreeSampler = 0llu;
    state.params.triangleLightCoordsBuffer = 0llu;
    state.params.triangleLightNormalBuffer = 0llu;
    
    state.params.firstRectLightIdx = UINT_MAX;
    state.params.firstSphereLightIdx = UINT_MAX;
    state.params.firstTriangleLightIdx = UINT_MAX;

    state.params.lights = 0llu;
    state.params.num_lights = 0u;

    // Keep the old GAS/IAS buffers until we know which geometry changed. In
    // particular, an intensity-only edit must not invalidate a traversable.
    LightsWrapper previousLights = std::move(defaultScene.lightsWrapper);
    auto& lightsWrapper = defaultScene.lightsWrapper;
    lightsWrapper.reset();
    lightsWrapper.lightIasBuffer = std::move(previousLights.lightIasBuffer);
    lightsWrapper.lightIasHandle = previousLights.lightIasHandle;

    std::vector<LightDat*> sortedLights; 
    sortedLights.reserve(lightdats.size());

    for(const auto& [_, dat] : lightdats) {
        auto ldp = (LightDat*)&dat;
        sortedLights.push_back(std::move(ldp));
    }

    std::sort(sortedLights.begin(), sortedLights.end(), 
        [](const auto& a, const auto& b) {
            return a->shape < b->shape;
        });

    {
        auto byte_size = triangleLightNormals.size() * sizeof(float3);

        CUDA_CHECK( cudaMallocAsync(reinterpret_cast<void**>( &lightsWrapper.triangleLightNormals.reset() ), byte_size, 0) );
        CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>( (CUdeviceptr)lightsWrapper.triangleLightNormals ),
                                triangleLightNormals.data(), byte_size, cudaMemcpyHostToDevice) );
        state.params.triangleLightNormalBuffer = lightsWrapper.triangleLightNormals.handle;
    }

    {
        auto byte_size = triangleLightCoords.size() * sizeof(float2);

        CUDA_CHECK( cudaMallocAsync(reinterpret_cast<void**>( &lightsWrapper.triangleLightCoords.reset() ), byte_size, 0) );
        CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>( (CUdeviceptr)lightsWrapper.triangleLightCoords ),
                                triangleLightCoords.data(), byte_size, cudaMemcpyHostToDevice) );
        state.params.triangleLightCoordsBuffer = lightsWrapper.triangleLightCoords.handle;
    }

    uint32_t idx = 0u;

    uint32_t firstRectLightIdx = UINT_MAX;
    uint32_t firstSphereLightIdx = UINT_MAX;
    uint32_t firstTriangleLightIdx = UINT_MAX;

    for(uint32_t idx=0u; idx<sortedLights.size(); ++idx) {

        auto& dat = *sortedLights.at(idx);
        auto& light = lightsWrapper.g_lights.emplace_back();

        uint8_t config = zeno::LightConfigNull; 
        config |= dat.visible? zeno::LightConfigVisible: zeno::LightConfigNull; 
        config |= dat.doubleside? zeno::LightConfigDoubleside: zeno::LightConfigNull;
        light.config = config;

        light.color.x = fmaxf(dat.color.at(0), 0.0f);
        light.color.y = fmaxf(dat.color.at(1), 0.0f);
        light.color.z = fmaxf(dat.color.at(2), 0.0f);

        light.spreadMajor = clamp(dat.spreadMajor, 0.0f, 1.0f);
        light.spreadMinor = clamp(dat.spreadMinor, 0.0f, 1.0f);

        light.mask = dat.mask;
        light.intensity  = dat.intensity;
        light.vIntensity = dat.vIntensity;
        light.maxDistance = dat.maxDistance <= 0.0? FLT_MAX:dat.maxDistance;
        light.falloffExponent = dat.falloffExponent;
        
        float3& v0 = *(float3*)dat.v0.data();
        float3& v1 = *(float3*)dat.v1.data();
        float3& v2 = *(float3*)dat.v2.data();

        light.N = *(float3*)dat.normal.data();
        light.N = normalize(light.N);
        light.T = normalize(v1);
        light.B = normalize(v2);

        const auto center = v0 + v1 * 0.5f + v2 * 0.5f;
        const auto radius = fminf(length(v1), length(v2)) * 0.5f;

        light.type  = magic_enum::enum_cast<zeno::LightType>(dat.type).value_or(zeno::LightType::Diffuse);
        light.shape = magic_enum::enum_cast<zeno::LightShape>(dat.shape).value_or(zeno::LightShape::Plane);

        if (light.shape == zeno::LightShape::Plane || light.shape == zeno::LightShape::Ellipse) {
            // The cosine-weighted integral of 1 - tan(theta)/tan(beta) is pi*(1 - beta/tan(beta)).
            // The factor in parentheses approaches beta^2/3. Compute it once in double for narrow beams.
            const double beta = 0.5 * M_PI * light.spreadMajor;
            const double integral = beta > 0.0 ? 1.0 - beta / std::tan(beta) : 0.0;
            light.spreadNormalize = integral > 0.0 ? float(1.0 / integral) : 0.0f;
        } else {
            light.spreadNormalize = 0.0f;
        }

        // if (light.spreadMajor < 0.005f) {
        //     light.type = zeno::LightType::Direction;
        // }

        if (light.shape == zeno::LightShape::Plane || light.shape == zeno::LightShape::Ellipse) {

            firstRectLightIdx = min(idx, firstRectLightIdx);

            light.setPlanarData(v0, v1, v2);
            addLightPlane(light.planar.corner, light.planar.edgeX, light.planar.edgeY, light.N);

            if (dat.fluxFixed >= 0) {
                const auto frame = light.planar.frame(light.N);
                const float area = frame.Area() * (light.shape == zeno::LightShape::Ellipse ? 0.25f*M_PIf : 1.0f);
                light.intensity = (light.type == zeno::LightType::Diffuse || light.type == zeno::LightType::Direction)
                    ? LightEnergy::areaRadiance(dat.fluxFixed, area, dat.doubleside)
                    : (area > 0 ? dat.fluxFixed / area : 0);
            }

        } else if (light.shape == zeno::LightShape::Sphere) {

            firstSphereLightIdx = min(idx, firstSphereLightIdx);

            light.setSphereData(center, radius);       
            addLightSphere(center, radius);

            if (dat.fluxFixed >= 0) {
                const float area = light.sphere.area;
                // Fixed sphere flux is outward power. The optional inner
                // emitting side must not dim the outside or change tree power.
                light.intensity = light.type == zeno::LightType::Diffuse
                    ? LightEnergy::areaRadiance(dat.fluxFixed, area)
                    : (area > 0 ? dat.fluxFixed / area : 0);
            }

        } else if (light.shape == zeno::LightShape::Point) {
            light.point = {center, radius};
            if (dat.fluxFixed >= 0) {
                light.intensity = LightEnergy::pointIntensity(dat.fluxFixed);
            }

        } else if (light.shape == zeno::LightShape::TriMesh) {

            firstTriangleLightIdx = min(idx, firstTriangleLightIdx);
            light.setTriangleData(v0, v1, v2, light.N, dat.coordsBufferOffset, dat.normalBufferOffset);
            addTriangleLightGeo(v0, v1, v2);
            if (dat.fluxFixed >= 0 && light.type == zeno::LightType::Diffuse)
                light.intensity = LightEnergy::areaRadiance(dat.fluxFixed, light.triangle.area, dat.doubleside);
        }

        if (light.type == zeno::LightType::Spot) {

            auto spread_major = clamp(light.spreadMajor, 0.01, 1.00);
            auto spread_inner = clamp(light.spreadMinor, 0.01, 0.99);

            auto major_angle = spread_major * 0.5f * M_PIf;
            major_angle = fmaxf(major_angle, 2 * FLT_EPSILON);
            auto inner_angle = spread_inner * major_angle;

            light.setConeData(center, light.N, 0.0f, major_angle, inner_angle);
        }
        if (light.type == zeno::LightType::Projector) {
            
            auto spread_major = clamp(light.spreadMajor, 0.01, 1.00);
            auto spread_minor = clamp(light.spreadMinor, 0.01, 0.99);

            auto major_angle = spread_major * 0.5f * M_PIf;
            major_angle = fmaxf(major_angle, 2 * FLT_EPSILON);
            auto minor_angle = spread_minor * 0.5f * M_PIf;
            minor_angle = fmaxf(minor_angle, 2 * FLT_EPSILON);

            light.setConeData(center, light.N, 0.0f, fmaxf(major_angle, minor_angle), 0.1);
        }

        if ( OptixUtil::g_ies.count(dat.profileKey) > 0 ) {

            auto& val = OptixUtil::g_ies.at(dat.profileKey);
            light.ies = val.ptr.handle;
            light.type = zeno::LightType::IES;
            //light.shape = zeno::LightShape::Point;
            light.setConeData(center, light.N, radius, val.coneAngle, val.coneAngle-FLT_EPSILON);

            // A unit-mean IES table redistributes point-light power. A dark profile stays dark.
            if (dat.fluxFixed >= 0)
                light.intensity = val.averageIntensity > 0 ? LightEnergy::pointIntensity(dat.fluxFixed) : 0.0f;
            else
                light.intensity *= val.averageIntensity;
        }

        OptixUtil::TexKey tex_key {dat.textureKey, false};
        
        if ( OptixUtil::tex_lut.count( tex_key ) > 0 ) {
            
            auto& val = OptixUtil::tex_lut[tex_key];
            lightsWrapper.texs.push_back(val);

            light.tex = val->texture;
            light.texGamma = dat.textureGamma;
        }
    }

    // A light IAS depends on geometry and SBT offsets, not on radiance. Reuse
    // unchanged GAS handles and rebuild only the changed shape groups.
    const bool planesChanged = !sameLightGeometry(lightsWrapper._planeLightGeo, previousLights._planeLightGeo);
    const bool spheresChanged = !sameLightGeometry(lightsWrapper._sphereLightGeo, previousLights._sphereLightGeo);
    const bool trianglesChanged = !sameLightGeometry(lightsWrapper._triangleLightGeo, previousLights._triangleLightGeo);

    if (planesChanged) {
        buildLightPlanesGAS(state, lightsWrapper._planeLightGeo, lightsWrapper.lightPlanesGasBuffer, lightsWrapper.lightPlanesGas);
    } else {
        lightsWrapper.lightPlanesGasBuffer = std::move(previousLights.lightPlanesGasBuffer);
        lightsWrapper.lightPlanesGas = previousLights.lightPlanesGas;
    }
    if (spheresChanged) {
        buildLightSpheresGAS(state, lightsWrapper._sphereLightGeo, lightsWrapper.lightSpheresGasBuffer, lightsWrapper.lightSpheresGas);
    } else {
        lightsWrapper.lightSpheresGasBuffer = std::move(previousLights.lightSpheresGasBuffer);
        lightsWrapper.lightSpheresGas = previousLights.lightSpheresGas;
    }
    if (trianglesChanged) {
        buildLightTrianglesGAS(state, lightsWrapper._triangleLightGeo, lightsWrapper.lightTrianglesGasBuffer, lightsWrapper.lightTrianglesGas);
    } else {
        lightsWrapper.lightTrianglesGasBuffer = std::move(previousLights.lightTrianglesGasBuffer);
        lightsWrapper.lightTrianglesGas = previousLights.lightTrianglesGas;
    }
    if (planesChanged || spheresChanged || trianglesChanged) {
        defaultScene.markLightIASDirty();
    }

    if (lightsWrapper.g_lights.empty()) { return; }

    state.params.firstRectLightIdx = firstRectLightIdx;
    state.params.firstSphereLightIdx = firstSphereLightIdx;
    state.params.firstTriangleLightIdx = firstTriangleLightIdx;

    CUDA_CHECK( cudaMallocAsync(
        reinterpret_cast<void**>( &state.finite_lights_ptr.reset() ),
        sizeof( GenericLight ) * std::max(lightsWrapper.g_lights.size(),(size_t)1), 0 ) );

    state.params.lights = (GenericLight*)(CUdeviceptr)state.finite_lights_ptr;
    CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr)state.finite_lights_ptr ),
                lightsWrapper.g_lights.data(), sizeof( GenericLight ) * lightsWrapper.g_lights.size(),
                cudaMemcpyHostToDevice
                ) );

    auto lsampler = pbrt::LightTreeSampler(lightsWrapper.g_lights);
    // Keep light geometry, but disable sampling when all sources have zero power.
    // BSDF-hit MIS must not walk an empty tree (including in SHARC update paths).
    if (lsampler.empty()) return;

    raii<CUdeviceptr>& lightLeafIndicesPtr = lightsWrapper.lightLeafIndicesPtr;
    raii<CUdeviceptr>& lightTreeNodesPtr = lightsWrapper.lightTreeNodesPtr;
    raii<CUdeviceptr>& lightTreeDummyPtr = lightsWrapper.lightTreeDummyPtr;

    lightLeafIndicesPtr.reset(); lightTreeNodesPtr.reset();
    lsampler.upload(lightLeafIndicesPtr.handle, lightTreeNodesPtr.handle);

    struct Dummy {
        unsigned long long leafIndices;
        unsigned long long treeNodes;
        pbrt::Bounds3f bounds;
        uint32_t lightCount;
    };

    static_assert(sizeof(Dummy) == 48, "Light-tree device view layout changed");
    Dummy dummy = { lightLeafIndicesPtr.handle, lightTreeNodesPtr.handle, lsampler.bounds(),
                    uint32_t(lightsWrapper.g_lights.size()) };

    {
        CUDA_CHECK( cudaMallocAsync(reinterpret_cast<void**>( &lightTreeDummyPtr.reset() ), sizeof( dummy ), 0) );
        CUDA_CHECK( cudaMemcpy(
                reinterpret_cast<void*>( (CUdeviceptr)lightTreeDummyPtr ),
                &dummy, sizeof( dummy ), cudaMemcpyHostToDevice) );
        state.params.lightTreeSampler = lightTreeDummyPtr.handle;
    }

}

// Additive layers share the mesh decoder, but never run a BSDF or trace a shadow.
using ShaderCoreBaseKey = std::tuple<std::string, ShaderMark, MegaGeometryKind, bool>;
using ShaderCoreKey = std::pair<ShaderCoreBaseKey, unsigned int>;
inline std::map<ShaderCoreBaseKey, unsigned int> selectedShaderFeatures;
inline std::optional<bool> compiledShaderSharcSupport;
inline std::optional<unsigned> compiledWaterFeatures;

// The same emitter may be shared with water or published on its own.
static unsigned meshWeatherFeatures(bool airborneOnly=false) {
    unsigned features=0;
    const auto include=[&](const zeno::water::Precipitation& f) {
        if(f.meshInteraction && (f.airborne() || (!airborneOnly && f.accumulating)))
            features |= f.snow ? OptixUtil::ShaderFeatureMeshSnow : OptixUtil::ShaderFeatureMeshRain;
    };
    for(const auto& field:defaultScene.weatherFields)include(field.second);
    for(const auto& water:defaultScene.waterSettings)include(water.second.weather);
    return features;
}
static bool usesMeshWeather() { return meshWeatherFeatures()!=0; }

static unsigned waterFeatures()
{
    // One water hit program is shared by the scene. Only remove edges and
    // shoreline simulation if every surface can use the open-ocean path.
    unsigned features = defaultScene.waterSettings.empty() ? 0u : OptixUtil::ShaderFeatureOpenOcean;
    for (const auto& [key, water] : defaultScene.waterSettings) {
        if (!water.infinite || !water.shore.file.empty()) features &= ~OptixUtil::ShaderFeatureOpenOcean;
        if (water.infinite && water.crestDepth>0.f) features |= OptixUtil::ShaderFeatureWaterCrest;
        if (water.rainRate>0.f) features |= OptixUtil::ShaderFeatureWaterRain;
        if (water.ice.enabled) features |= OptixUtil::ShaderFeatureWaterIce;
        if (water.choppiness > 0.f) features |= OptixUtil::ShaderFeatureHorizontalWater;
        if (!water.wakes.empty()) features |= OptixUtil::ShaderFeatureWaterWake;
    }
    return features | meshWeatherFeatures();
}

// Keep the larger OptiX continuation stack and extra compilation out of
// scenes with no airborne rain. Including inactive cameras here avoids
// re-specializing the pipeline on each debug view switch.
static bool usesRainLighting() {
    const auto active=[](const zeno::water::Precipitation& f) {
        return !f.snow && f.rate>0.f && f.visibility>0.f;
    };
    for(const auto& field:defaultScene.weatherFields)
        if(active(field.second))return true;
    for(const auto& water:defaultScene.waterSettings)
        if(active(water.second.weather))return true;
    return false;
}

static bool shaderSharcSupport()
{
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    return zeno::getSession().userData().get2<bool>("optix-sharc", true);
#else
    return false;
#endif
}

bool shaderFeaturesNeedUpdate()
{
    return (compiledShaderSharcSupport && *compiledShaderSharcSupport != shaderSharcSupport()) ||
           (compiledWaterFeatures && *compiledWaterFeatures != waterFeatures());
}

static ShaderCoreKey shaderCoreKey(ShaderCoreBaseKey base)
{
    const auto it = selectedShaderFeatures.find(base);
    const auto features = it != selectedShaderFeatures.end() ? it->second : OptixUtil::ShaderFeaturesAll;
    return {std::move(base), features};
}
static ShaderCoreKey shaderCoreKey(std::string filename, ShaderMark mark,
                                   MegaGeometryKind kind = MegaGeometryKind::None, bool additive = false)
{
    return shaderCoreKey({std::move(filename), mark, kind, additive});
}
inline std::map<ShaderCoreKey, std::shared_ptr<OptixUtil::OptixShaderCore>> shaderCoreLUT {};
// The render thread fixes the callable interface when a hit variant is built.
inline std::map<ShaderCoreKey, surface::ChannelGroup> compiledChannelGroups;
inline std::mutex shaderCoreLUTMutex;

// Only the render thread owns these futures. A spare variant cannot change
// the linked pipeline or enter the shader cache until a material selects it.
using SurfaceCore = std::shared_ptr<OptixUtil::OptixShaderCore>;
static std::map<ShaderCoreKey, std::future<SurfaceCore>> pendingSurfacePrograms;

void discardPendingSurfacePrograms()
{
    for (auto& entry : pendingSurfacePrograms) entry.second.wait();
    pendingSurfacePrograms.clear();
}

inline void clearShaderCoreLUT()
{
    discardPendingSurfacePrograms();
    std::lock_guard<std::mutex> lock(shaderCoreLUTMutex);
    shaderCoreLUT.clear();
    compiledChannelGroups.clear();
}

inline void storeShaderCore(ShaderCoreKey key, std::shared_ptr<OptixUtil::OptixShaderCore> shaderCore)
{
    std::lock_guard<std::mutex> lock(shaderCoreLUTMutex);
    shaderCoreLUT[std::move(key)] = std::move(shaderCore);
}

inline std::shared_ptr<OptixUtil::OptixShaderCore> findShaderCore(const ShaderCoreKey& key)
{
    std::lock_guard<std::mutex> lock(shaderCoreLUTMutex);
    auto it = shaderCoreLUT.find(key);
    return it == shaderCoreLUT.end() ? nullptr : it->second;
}

static SurfaceCore selectShaderCore(const ShaderCoreKey& key)
{
    auto pending = pendingSurfacePrograms.extract(key);
    if (pending.empty()) return findShaderCore(key);
    auto core = pending.mapped().get();
    storeShaderCore(key, core);
    return core;
}

static bool usesFallbackCallable(const std::string& id)
{
    return id.empty() || id == "Light" || id == zeno::cluster::MaterialShaderName;
}

void updateShaders(std::vector<std::shared_ptr<ShaderPrepared>> &shaders,
                   bool requireTriangObj, bool requireTriangLight, 
                   bool requireSphereObj, bool requireSphereLight, 
                   bool requireVolumeObj, uint usesCurveTypeFlags, bool refresh)
{
    const auto* opaqueShadowSetting=std::getenv("ZENO_CLAS_OPAQUE_SHADOWS");
    const bool opaqueShadowProgram=!(opaqueShadowSetting && std::string(opaqueShadowSetting)=="0");
    camera_changed = true;

    OptixUtil::resetShaderModuleBuildStats();

    std::vector<surface::Program> programs(shaders.size());
    // All graphs for a geometry decoder share the same hit shader. The
    // material block identifies the return width and the channel destinations.
    std::map<ShaderCoreBaseKey, surface::ChannelGroup> channelGroups;
    std::map<ShaderCoreBaseKey, const surface::Program*> selected;
    std::vector<ShaderCoreBaseKey> bases;
    bases.reserve(shaders.size());
    for (size_t i = 0; i < shaders.size(); ++i) {
        auto& shader = *shaders[i];
        const bool graph = shader.filename == "DeflMatShader.cu" && !usesFallbackCallable(shader.matid);
        const auto parameters = graph && !shader.parameters.empty()
            ? nlohmann::json::parse(shader.parameters) : nlohmann::json::object();
        const bool additive = shader.mark == ShaderMark::Mesh && shader.megaGeometry == MegaGeometryKind::None &&
            parameters.is_object() && parameters.value("additiveEmission", false);
        bases.emplace_back(shader.filename, shader.mark, shader.megaGeometry, additive);
        if (!graph || !globalShaderBufferGroup.code(shader.callable).empty()) continue;
        auto& program = programs[i];
        // With no BSDF live across the call we can pass UV, color and
        // incidence by value instead of spilling a complete MatInput.
        program = surface::prepare(shader.callable, additive ? 8 : 4);
        // MNEE evaluates caster materials directly, using the full callable ABI.
        if (program.layout.empty() || (shader.mark != ShaderMark::Mesh && shader.mark != ShaderMark::Sphere) ||
            (shader.megaGeometry != MegaGeometryKind::None && shader.megaGeometry != MegaGeometryKind::Water &&
             !(OptixUtil::BoundSurfacesOnly && shader.megaGeometry == MegaGeometryKind::Surface)) ||
            (parameters.is_object() && parameters.value("causticCaster", false))) {
            program.layout.clear();
            program.reduced.clear();
            continue;
        }
        channelGroups[bases[i]].include(program);
    }
    const bool sharcSupport = shaderSharcSupport();
    compiledShaderSharcSupport = sharcSupport;
    compiledWaterFeatures = waterFeatures();
    // The first finite light (even a point) reserves Light.cu hit groups. Keep
    // local sampling while those slots exist: RunLightCamera can refill an empty
    // light tree without changing the shader set.
    const bool localLights = !defaultScene.lightsWrapper.g_lights.empty() ||
        std::any_of(shaders.begin(), shaders.end(), [](const auto& shader) {
            return shader && shader->filename == "Light.cu";
        });
    selectedShaderFeatures.clear();
    const bool dedicatedClas = std::any_of(shaders.begin(), shaders.end(),
        [](const auto& shader) { return shader->megaGeometry == MegaGeometryKind::Indexed; });
    bool waterSun=false, waterReflection=false;
    for (size_t i = 0; i < shaders.size(); ++i) {
        const auto& shader = shaders[i];
        auto& features = selectedShaderFeatures[bases[i]];
        // The generic CLAS fallback can use the default mesh record. Keep
        // that decoder unless CLAS owns a separate record or this is additive.
        if ((dedicatedClas || std::get<3>(bases[i])) && shader->megaGeometry == MegaGeometryKind::None &&
            shader->mark == ShaderMark::Mesh && shader->filename == "DeflMatShader.cu")
            features |= OptixUtil::ShaderFeatureMeshOnly;
        if (sharcSupport) features |= OptixUtil::ShaderFeatureSharc;
        if (shader->megaGeometry == MegaGeometryKind::Water)
            features |= *compiledWaterFeatures & ~OptixUtil::ShaderFeatureMeshWeather;
        else if(shader->filename=="DeflMatShader.cu" && shader->mark==ShaderMark::Mesh)
            features |= *compiledWaterFeatures & OptixUtil::ShaderFeatureMeshWeather;
        if (localLights || shader->megaGeometry == MegaGeometryKind::None)
            features |= OptixUtil::ShaderFeatureLocalLights;
        if (!shader->parameters.empty()) {
            const auto parameters = nlohmann::json::parse(shader->parameters);
            if (parameters.is_object() && parameters.value("causticReceiver", false))
                features |= OptixUtil::ShaderFeatureCaustics;
            if (shader->megaGeometry == MegaGeometryKind::Water && parameters.contains("waterCaustics")) {
                features |= OptixUtil::ShaderFeatureWaterCaustics;
                waterSun=true;
                waterReflection|=parameters.at("waterCaustics").value("reflectionStrength",0.f)>0.f;
            }
        }
    }
    // Only receivers in scenes containing ShaderWater need the two-segment
    // visibility path. Keep its macro in the shader key for material swaps.
    if(waterSun)for(auto& [key,features]:selectedShaderFeatures)
        if(std::get<0>(key)=="DeflMatShader.cu" && std::get<2>(key)!=MegaGeometryKind::Water)
            features|=OptixUtil::ShaderFeatureSunReceiver |
                      (waterReflection ? OptixUtil::ShaderFeatureWaterReflection : 0u);

    timer.tick();
    OptixUtil::resetPipelineProgramGroupsDirty(refresh);
    OptixUtil::rtMaterialShaders.resize(shaders.size());
    int dirty_shader_count = 0;
    for (const auto& shader : shaders) {
        if (shader && shader->dirty) {
            ++dirty_shader_count;
        }
    }
    OptixUtil::setCallableNvrtcHelperEnabled(
        refresh || dirty_shader_count >= OptixUtil::callableNvrtcHelperDirtyThreshold());
    
    if (refresh) {
        OptixUtil::cluster_texture_library_group.reset();
        OptixUtil::cluster_texture_module.reset();
        clearShaderCoreLUT();
        // A full module refresh also invalidates compiled callable programs.
        // Pipeline relinks and stack-depth updates retain their cache.
        OptixUtil::clearCallableProgramCache();
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        OptixUtil::sharc_update_raygen_prog_group.reset();
        OptixUtil::sharc_update_raygen_module.reset();
        OptixUtil::d_sharc_update_raygen_record.reset();
#endif

        OptixUtil::_compile_group.run([&, rain=usesRainLighting(), meshWeather=usesMeshWeather()] () {
            const std::vector<std::string> raygen_macros {
                "--define-macro=ZENO_SCENE_RAIN="+std::to_string(rain),
                "--define-macro=ZENO_SCENE_MESH_WEATHER="+std::to_string(meshWeather),
                "--define-macro=__AOV__=0",
                "--define-macro=DENOISE=0",
                "--define-macro=SHARC_UPDATE_PASS=0",
            };
            if (!OptixUtil::createModule(
                OptixUtil::raygen_module.reset(),
                OptixUtil::context,
                sutil::lookupIncFile("PTKernel.cu"),
                "PTKernel.cu",
                raygen_macros)) throw std::runtime_error("base ray module failed to compile");

            raygenConfig = {false, RaygenDenoiser::None, rain, meshWeather};
            OptixUtil::createRenderGroups(OptixUtil::context, OptixUtil::raygen_module);
        });

    } // refresh

#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    if (sharcSupport && !OptixUtil::sharc_update_raygen_module.handle) {
        OptixUtil::_compile_group.run([&] () {
            const std::vector<std::string> sharc_update_macros {
                "--define-macro=__AOV__=0",
                "--define-macro=DENOISE=0",
                "--define-macro=SHARC_UPDATE_PASS=1",
            };
            if (!OptixUtil::createModule(
                    OptixUtil::sharc_update_raygen_module.reset(),
                    OptixUtil::context,
                    sutil::lookupIncFile("PTKernel.cu"),
                    "PTKernel.cu",
                    sharc_update_macros)) {
                throw std::runtime_error(
                    "SHARC update ray module failed to compile");
            }
            OptixUtil::createSharcUpdateRaygenGroup(
                OptixUtil::context,
                OptixUtil::sharc_update_raygen_module);
        });
    }
#endif

    // RunMaterial keeps the hit program and other materials intact. An edit
    // outside its signature uses the full callable until the next full build.
    for (size_t i = 0; i < shaders.size(); ++i) {
        auto& program = programs[i];
        if (program.layout.empty()) continue;
        const auto key = shaderCoreKey(bases[i]);
        const auto& group = compiledChannelGroups.try_emplace(key, channelGroups.at(key.first)).first->second;
        if (!group.accepts(program)) {
            program.layout.clear();
            program.reduced.clear();
            continue;
        }
        surface::bindChannels(program, group);
        auto& best = selected[key.first];
        if (!best || (program.layout == best->layout && !program.reduced.empty())) best = &program;
    }

    // Warm the fallback and unrestricted BSDF for future edits without
    // delaying the first frame. Mixed scenes may need all variants at once.
    std::set<ShaderCoreKey> required;
    if (refresh) {
        for (size_t i = 0; i < shaders.size(); ++i) {
            auto key = shaderCoreKey(bases[i]);
            const auto& program = programs[i];
            if (!program.layout.empty() && selected.at(key.first)->layout == program.layout) {
                key.second |= program.reduced.empty() ? OptixUtil::ShaderFeatureMaterialChannels
                                                      : OptixUtil::ShaderFeatureReducedBsdf;
            }
            required.insert(std::move(key));
        }
    }
    auto queueSurface = [&](ShaderCoreKey key, unsigned index, std::vector<std::string> macros) {
        if (!refresh && (pendingSurfacePrograms.count(key) || findShaderCore(key))) return;
        if (OptixUtil::BoundSurfacesOnly || (key.second & OptixUtil::ShaderFeatureMeshOnly))
            macros.emplace_back("--define-macro=ZENO_GRAPH_MATERIALS_ONLY=1");
        auto enqueue = [&](unsigned feature, std::string layout) {
            auto variant = key;
            variant.second |= feature;
            const bool background = refresh && !required.count(variant);
            auto shaderMacros = macros;
            if (std::get<2>(variant.first) == MegaGeometryKind::Water && feature == OptixUtil::ShaderFeatureReducedBsdf)
                shaderMacros.emplace_back("--define-macro=ZENO_WATER_EARLY_BSDF=1");
            auto build = [variant, index, macros = std::move(shaderMacros), opaqueShadowProgram, background, layout = std::move(layout)] {
                auto core = std::make_shared<OptixUtil::OptixShaderCore>(
                    sutil::lookupIncFile("DeflMatShader.cu"), "__closesthit__radiance", "__anyhit__shadow_cutout");
                const auto kind = std::get<2>(variant.first);
                if (std::get<1>(variant.first) == ShaderMark::Sphere) {
                    core->moduleIS = &OptixUtil::sphere_ism;
                    core->sphereAlphaProgram = true;
                }
                core->opaqueOcclusionClosestHit = kind == MegaGeometryKind::Indexed && opaqueShadowProgram;
                core->waterGeometry = kind == MegaGeometryKind::Water;
                core->materialOcclusionClosestHit = kind == MegaGeometryKind::Surface ||
                    (kind == MegaGeometryKind::Water && (variant.second & OptixUtil::ShaderFeatureWaterCaustics));
                core->materialLayout = layout;
                if (!core->loadProgram(index, macros, nullptr, variant.second, background)) {
                    if (layout.empty()) throw std::runtime_error("Surface hit program failed to compile");
                    core->materialLayout.clear();
                }
                return core;
            };
            if (background) {
                pendingSurfacePrograms.emplace(variant, std::async(std::launch::async, std::move(build)));
            } else {
                OptixUtil::_compile_group.run([variant, build = std::move(build)] {
                    storeShaderCore(variant, build());
                });
            }
        };
        enqueue(0, {});
        const auto it = selected.find(key.first);
        if (it == selected.end()) return;
        const auto& program = *it->second;
        enqueue(OptixUtil::ShaderFeatureMaterialChannels, program.layout);
        if (!program.reduced.empty())
            enqueue(OptixUtil::ShaderFeatureReducedBsdf, program.reduced);
    };
    const auto additiveKey = shaderCoreKey("DeflMatShader.cu", ShaderMark::Mesh, MegaGeometryKind::None, true);
    if (selectedShaderFeatures.count(additiveKey.first))
        queueSurface(additiveKey, 9, {"--undefine-macro=_P_TYPE_", "--define-macro=_P_TYPE_=0",
                                      "--define-macro=ZENO_ADDITIVE_ONLY=1"});
    if (requireSphereObj)
        queueSurface(shaderCoreKey("DeflMatShader.cu", ShaderMark::Sphere), 1,
                     {"--undefine-macro=_P_TYPE_", "--define-macro=_P_TYPE_=1"});

    if (requireVolumeObj && (refresh || !findShaderCore(shaderCoreKey("volume.cu", ShaderMark::Volume)))) {

        OptixUtil::_compile_group.run([&] () {
            auto shader_string = sutil::lookupIncFile("volume.cu");
            auto shaderCore = std::make_shared<OptixUtil::OptixShaderCore>(shader_string,
                                                    "__closesthit__radiance_volume", "__anyhit__occlusion_volume", "__intersection__volume");
            shaderCore->loadProgram(4, {}, nullptr, shaderCoreKey("volume.cu", ShaderMark::Volume).second);
            storeShaderCore(shaderCoreKey("volume.cu", ShaderMark::Volume), shaderCore);
        });
    }

    if (usesCurveTypeFlags) {

        OptixUtil::_compile_group.run([&] () {
            auto shader_string = sutil::lookupIncFile("DeflMatShader.cu");
            std::vector<std::string> macros = {"--undefine-macro=_P_TYPE_", "--define-macro=_P_TYPE_=2"};

            const std::vector<std::tuple<OptixPrimitiveTypeFlags, OptixModule*, ShaderMark>> curveTypes {

                { OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE, &OptixUtil::round_quadratic_ism, ShaderMark::CURVE_QUADRATIC },
                { OPTIX_PRIMITIVE_TYPE_FLAGS_FLAT_QUADRATIC_BSPLINE,  &OptixUtil::flat_quadratic_ism,  ShaderMark::CURVE_RIBBON    },
                { OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BSPLINE,     &OptixUtil::round_cubic_ism,     ShaderMark::CURVE_CUBIC     },

                { OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR,       &OptixUtil::round_linear_ism, ShaderMark::CURVE_LINEAR },
                { OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM,   &OptixUtil::round_catrom_ism, ShaderMark::CURVE_CATROM },
                { OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER, &OptixUtil::round_bezier_ism, ShaderMark::CURVE_BEZIER },
            };

            for (auto& [tflag, module_ptr, mark]: curveTypes) {

                bool ignore = !(usesCurveTypeFlags & tflag);
                if (ignore || (!refresh && findShaderCore(shaderCoreKey("DeflMatShader.cu", mark)))) continue;

                auto shaderCore = std::make_shared<OptixUtil::OptixShaderCore>(shader_string, "__closesthit__radiance", "__anyhit__shadow_cutout");
                shaderCore->moduleIS = module_ptr;

                shaderCore->loadProgram(10, macros, nullptr, shaderCoreKey("DeflMatShader.cu", mark).second);
                storeShaderCore(shaderCoreKey("DeflMatShader.cu", mark), shaderCore);
            }
        });
    } // usesCurveTypeFlags

    // Compile only the requested triangle decoders. Each job can eliminate
    // unrelated geometry paths while sharing the same lighting source.
    struct TriangleVariant {
        MegaGeometryKind kind;
        unsigned int moduleIndex;
        const char* define;
    };
    static constexpr TriangleVariant variants[] = {
        {MegaGeometryKind::None,    0, nullptr},
        {MegaGeometryKind::Indexed, 5, "--define-macro=ZENO_CLAS_ONLY=1"},
        {MegaGeometryKind::Water,   6, "--define-macro=ZENO_WATER_ONLY=1"},
        {MegaGeometryKind::Surface, 7, "--define-macro=ZENO_MEGA_SURFACE_ONLY=1"},
    };
    for (const auto variant : variants) {
        if (variant.kind == MegaGeometryKind::None && !requireTriangObj) continue;
        auto key = shaderCoreKey("DeflMatShader.cu", ShaderMark::Mesh, variant.kind);
        if (!selectedShaderFeatures.count(key.first)) continue;
        std::vector<std::string> macros{"--undefine-macro=_P_TYPE_", "--define-macro=_P_TYPE_=0"};
        if (variant.define) macros.emplace_back(variant.define);
        if (key.second & OptixUtil::ShaderFeatureMeshRain)
            macros.emplace_back("--define-macro=ZENO_MESH_RAIN=1");
        if (key.second & OptixUtil::ShaderFeatureMeshSnow)
            macros.emplace_back("--define-macro=ZENO_MESH_SNOW=1");
        if (variant.kind == MegaGeometryKind::Water && (key.second & OptixUtil::ShaderFeatureOpenOcean))
            macros.emplace_back("--define-macro=ZENO_WATER_OPEN_OCEAN=1");
        if (variant.kind == MegaGeometryKind::Water && !(key.second & OptixUtil::ShaderFeatureHorizontalWater))
            macros.emplace_back("--define-macro=ZENO_WATER_HEIGHT_ONLY=1");
        if (variant.kind == MegaGeometryKind::Water && !(key.second & OptixUtil::ShaderFeatureWaterWake))
            macros.emplace_back("--define-macro=ZENO_WATER_NO_WAKE=1");
        if (variant.kind == MegaGeometryKind::Water && !(key.second & OptixUtil::ShaderFeatureWaterRain))
            macros.emplace_back("--define-macro=ZENO_WATER_NO_RAIN=1");
        if (variant.kind == MegaGeometryKind::Water && (key.second & OptixUtil::ShaderFeatureWaterCrest))
            macros.emplace_back("--define-macro=ZENO_WATER_CREST=1");
        if (variant.kind == MegaGeometryKind::Water && (key.second & OptixUtil::ShaderFeatureWaterIce))
            macros.emplace_back("--define-macro=ZENO_WATER_ICE=1");
        if (variant.kind == MegaGeometryKind::Water && (key.second & OptixUtil::ShaderFeatureWaterCaustics))
            macros.emplace_back("--define-macro=ZENO_WATER_CAUSTICS=1");
        queueSurface(key, variant.moduleIndex, std::move(macros));
    }
    if (requireTriangLight && (refresh || !findShaderCore(shaderCoreKey("Light.cu", ShaderMark::Mesh)))) {
        OptixUtil::_compile_group.run([&] () {
            auto shader_string = sutil::lookupIncFile("Light.cu");
            auto shaderCore = std::make_shared<OptixUtil::OptixShaderCore>(shader_string, "__closesthit__radiance", "__anyhit__shadow_cutout");
            shaderCore->loadProgram(2, {}, nullptr, shaderCoreKey("Light.cu", ShaderMark::Mesh).second);
#ifdef ZENO_PLANAR_RADIANCE_ANYHIT
            // Replace only the mesh-light radiance group. Keep its shadow group intact.
            if (shaderCore->module) {
                OptixProgramGroupOptions options = {};
                OptixProgramGroupDesc desc = {};
                desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
                desc.hitgroup.moduleCH = desc.hitgroup.moduleAH = shaderCore->module;
                desc.hitgroup.entryFunctionNameCH = shaderCore->_shadingEntry.c_str();
                desc.hitgroup.entryFunctionNameAH = "__anyhit__planar_radiance";
                char log[2048];
                size_t sizeof_log = sizeof(log);
                OPTIX_CHECK_LOG(optixProgramGroupCreate(OptixUtil::context, &desc, 1, &options,
                    log, &sizeof_log, &shaderCore->m_radiance_hit_group.reset()));
            }
#endif
            storeShaderCore(shaderCoreKey("Light.cu", ShaderMark::Mesh), shaderCore);
        });
    }

    if (requireSphereLight && (refresh || !findShaderCore(shaderCoreKey("Light.cu", ShaderMark::Sphere)))) {
        OptixUtil::_compile_group.run([&] () {
            auto shader_string = sutil::lookupIncFile("Light.cu");
            auto shaderCore = std::make_shared<OptixUtil::OptixShaderCore>(shader_string, "__closesthit__radiance", "__anyhit__shadow_cutout", "__intersection__sphere_light");
            shaderCore->loadProgram(3, {"--define-macro=ZENO_SPHERE_LIGHT_INTERSECTION=1"}, nullptr, shaderCoreKey("Light.cu", ShaderMark::Sphere).second);
            storeShaderCore(shaderCoreKey("Light.cu", ShaderMark::Sphere), shaderCore);
        });
    }

    if (OptixUtil::pipeline_compile_options.allowClusteredGeometry && !OptixUtil::BoundSurfacesOnly &&
        (refresh || !OptixUtil::cluster_texture_module.handle)) {
        OptixUtil::_compile_group.run([] {
            if (!OptixUtil::createModule(OptixUtil::cluster_texture_module.reset(), OptixUtil::context,
                    sutil::lookupIncFile("ClusterTextureSampling.cu"), "$8MatShader.cu"))
                throw std::runtime_error("Cluster texture library failed to compile");
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = OptixUtil::cluster_texture_module;
            desc.raygen.entryFunctionName = "__raygen__clusterTextureLibrary";
            OptixProgramGroupOptions options{};
            char log[2048]{};size_t sizeof_log=sizeof(log);
            OPTIX_CHECK_LOG(optixProgramGroupCreate(OptixUtil::context, &desc, 1, &options, log, &sizeof_log,
                &OptixUtil::cluster_texture_library_group.reset()));
            OptixUtil::markPipelineProgramGroupsDirty();
        });
    }

    // The two compact variants have identical call signatures. Check the
    // complete layout before binding either one during incremental edits.
    const auto coreFor = [&](size_t i) {
        auto key = shaderCoreKey(bases[i]);
        if (!programs[i].layout.empty() && !programs[i].reduced.empty()) {
            auto reduced = key;
            reduced.second |= OptixUtil::ShaderFeatureReducedBsdf;
            auto core = selectShaderCore(reduced);
            if (core && core->materialLayout == programs[i].reduced) return core;
        }
        if (!programs[i].layout.empty()) {
            auto compact = key;
            compact.second |= OptixUtil::ShaderFeatureMaterialChannels;
            auto core = selectShaderCore(compact);
            if (core && core->materialLayout == programs[i].layout) return core;
        }
        return selectShaderCore(key);
    };
    if (!refresh) OptixUtil::_compile_group.wait();
    for (size_t i = 0; i < shaders.size(); ++i) {
        const bool shader_source_dirty = shaders[i]->dirty;
        const auto shaderCore = refresh ? nullptr : coreFor(i);
        const auto& current = OptixUtil::rtMaterialShaders[i];
        if (!refresh && !current.dirty && !shader_source_dirty && current.core == shaderCore) continue;
        // Match the callable ABI to the selected hit program, also during a
        // full refresh when hit and callable compilation run concurrently.
        const auto& base = bases[i];
        const bool compact = !programs[i].layout.empty() && (refresh
            ? selected.at(base)->layout == programs[i].layout : shaderCore && !shaderCore->materialLayout.empty());
        OptixUtil::_compile_group.run([&shaders, i, shader_source_dirty, shaderCore, refresh, &programs, compact] {
            auto& program = programs[i];
            if (compact) program.source.insert(0, program.channels);
            auto& callable_string = program.source.empty() ? shaders[i]->callable : program.source;

            auto& rtShader = OptixUtil::rtMaterialShaders[i];

            nlohmann::json parameters = nlohmann::json::object();
            if (shaders[i]->parameters != "") {
                parameters = nlohmann::json::parse(shaders[i]->parameters);
            }
            std::string density_signature {};
            if (parameters.contains("density_signature") &&
                parameters["density_signature"].is_string()) {
                density_signature = parameters["density_signature"].template get<std::string>();
            } else if (ShaderMark::Volume == shaders[i]->mark) {
                density_signature = shaders[i]->callable;
            }
            auto macro = globalShaderBufferGroup.code(callable_string);

            if (ShaderMark::Volume == shaders[i]->mark) {
                macro["_volu_"] = true;

                if (parameters.contains("vol_depth")) {
                    auto vol_depth = parameters["vol_depth"];
                    macro["_homo_"] = vol_depth == 0;
                }
            }

            const auto& texs = shaders[i]->texs;
            const bool sameBindings = texs.empty() && rtShader.texs.empty() &&
                shaders[i]->vdb_keys.empty() && rtShader.vbds.empty() && rtShader.parameters == parameters;
            auto& _texs = rtShader.texs;
            _texs.resize(texs.size(), {});
            for(int j=0; j<texs.size(); j++) {
                _texs[j] = (texs[j] == nullptr) ? 0llu : texs[j]->texture;
            }

            const auto& vdbs = shaders[i]->vdb_keys;
            const auto density_vdb_refs = ShaderMark::Volume == shaders[i]->mark
                ? resolveDensityVDBSlots(vdbs, density_signature)
                : DensityVDBSlotRefs {};
            const bool density_vdb_refs_changed =
                rtShader.density_vdb_primary_slot != density_vdb_refs.primary_slot ||
                rtShader.density_vdb_referenced_slots != density_vdb_refs.referenced_slots;
            rtShader.vbds = vdbs;

            const bool core_changed = refresh || rtShader.core != shaderCore;
            // A cached variant still changes the linked program set. Its SBT
            // headers cannot be used with a pipeline linked to the previous core.
            if (core_changed) OptixUtil::markPipelineProgramGroupsDirty();
            const bool program_changed = core_changed || rtShader.macros != macro || rtShader.callable_src != callable_string;

            const bool density_inputs_changed = rtShader.density_signature != density_signature || density_vdb_refs_changed;

            if (!refresh) rtShader.core = shaderCore;
            using Change = OptixUtil::OptixShaderWrapper::BindingUpdate;
            const size_t newSize = program.values.size() + (compact ? program.uniforms.size() : 0);
            const bool onlyValues = rtShader.bindingUpdate != Change::Full && sameBindings &&
                !program_changed && !rtShader.dirty && rtShader.callable_prg && newSize &&
                rtShader.materialValues.size() == newSize &&
                rtShader.uniformOffset == (compact ? program.values.size() : 0);
            rtShader.bindingUpdate = onlyValues ? Change::Values : Change::Full;
            rtShader.materialValues = std::move(program.values);
            rtShader.uniformOffset = 0;
            if (compact) {
                rtShader.uniformOffset = rtShader.materialValues.size();
                rtShader.materialValues.insert(rtShader.materialValues.end(),
                                            program.uniforms.begin(), program.uniforms.end());
            }
            rtShader.callable_src = callable_string;
            rtShader.macros = std::move(macro);
            rtShader.parameters = std::move(parameters);
            rtShader.density_signature = std::move(density_signature);
            rtShader.density_vdb_primary_slot = density_vdb_refs.primary_slot;
            rtShader.density_vdb_referenced_slots = std::move(density_vdb_refs.referenced_slots);

            // Parameter-only RunMaterial changes reuse the linked program.
            const bool needsReload = shader_source_dirty && (rtShader.materialValues.empty() || !rtShader.callable_prg);
            rtShader.dirty = rtShader.dirty || program_changed || needsReload;
            if (ShaderMark::Volume == shaders[i]->mark) {
                rtShader.force_density_bake = rtShader.force_density_bake || density_inputs_changed;
            } else {
                rtShader.force_density_bake = false;
            }

            if (refresh || rtShader.dirty) {
                const auto& id = shaders[i]->matid;
                // CLAS evaluates imported materials inline and shares the default callable.
                const bool fallback = usesFallbackCallable(id);
                if (!rtShader.loadProgram(uint32_t(i), fallback)) {
                    // Retry the original graph ABI after the hit modules join.
                    if (compact) {
                        program.retryFull = true;
                        return;
                    }
                    std::cout << "shader compiling failed, using fallback shader instead" << std::endl;
                    if (!rtShader.loadProgram(uint32_t(i), true))
                        throw std::runtime_error("Fallback material failed to compile");
                }
                rtShader.dirty = false;
            }
        });
    }

    // The SBT indices are assigned before compilation. Keep CUDA setup on
    // the render thread while the workers compile the hit and ray programs.
    if (refresh && defaultScene.clusterAsset) {
        try {
            defaultScene.prepareClusterResidency();
        } catch (...) {
            // Tasks still reference this stack frame.
            OptixUtil::_compile_group.wait();
            throw;
        }
    }
    OptixUtil::_compile_group.wait();
    for (size_t i = 0; i < shaders.size(); ++i) {
        auto& binding = OptixUtil::rtMaterialShaders[i];
        if (refresh) binding.core = coreFor(i);
        // Never mix ABIs when either half of a compact program was rejected.
        if (programs[i].retryFull || (binding.uniformOffset && binding.core && binding.core->materialLayout.empty())) {
            binding.core = selectShaderCore(shaderCoreKey(bases[i]));
            binding.materialValues.resize(binding.uniformOffset);
            binding.uniformOffset = 0;
            binding.callable_src.erase(0, programs[i].channels.size());
            binding.bindingUpdate = OptixUtil::OptixShaderWrapper::BindingUpdate::Full;
            OptixUtil::markPipelineProgramGroupsDirty();
            if (!binding.loadProgram(uint32_t(i), false) && !binding.loadProgram(uint32_t(i), true))
                throw std::runtime_error("Surface callable fallback failed");
            binding.dirty = false;
        }
        shaders[i]->dirty = false;
    }

    if (OptixUtil::sky_tex.has_value() && OptixUtil::sky_tex_ptr!=nullptr) {

        auto& tex = OptixUtil::sky_tex_ptr;
        if (tex->texture == state.params.sky_texture) return;

        state.lightSelectionDirty = true;
        state.params.sky_texture = tex->texture;
        state.params.skynx = tex->width;
        state.params.skyny = tex->height;
        state.params.envavg = tex->average;

        CUDA_CHECK( cudaMallocAsync( reinterpret_cast<void**>( &state.sky_cdf_p.reset() ),
                            sizeof(float)*tex->cdf.size(), 0 ) );
        CUDA_CHECK( cudaMallocAsync( reinterpret_cast<void**>( &state.sky_start.reset() ),
                              sizeof(int)*tex->start.size(), 0 ) );

        cudaMemcpy(reinterpret_cast<char *>((CUdeviceptr)state.sky_cdf_p),
                   tex->cdf.data(),
                   sizeof(float)*tex->cdf.size(),
                   cudaMemcpyHostToDevice);

        cudaMemcpy(reinterpret_cast<char *>((CUdeviceptr)state.sky_start),
                   tex->start.data(),
                   sizeof(int)*tex->start.size(),
                   cudaMemcpyHostToDevice);

        state.params.skycdf = reinterpret_cast<float *>((CUdeviceptr)state.sky_cdf_p);
        state.params.sky_start = reinterpret_cast<int*>((CUdeviceptr)state.sky_start);

    } else {
        state.lightSelectionDirty |= state.params.skynx != 0 || state.params.skyny != 0;
        state.params.skynx = 0;
        state.params.skyny = 0;
    }

}

static void rebuildSceneAndBenchmark()
{
    auto& ud = zeno::getSession().userData();
    const bool collapse_single_child_ias =
        ud.get2<bool>("optix-collapse-single-child-ias", true);
    static std::optional<bool> last_reported_collapse_mode;
    if (!last_reported_collapse_mode
        || *last_reported_collapse_mode != collapse_single_child_ias) {
        zeno::log_info("OptiX collapse single-child dynamic IAS: {}",
                       collapse_single_child_ias ? "ON" : "OFF");
        last_reported_collapse_mode = collapse_single_child_ias;
    }
timer.tick();
    defaultScene.setCollapseDynamicSingleChildIAS(collapse_single_child_ias);
    defaultScene.make_scene(OptixUtil::context, state.params.cam.eye, false);
zeno::log_info("make_scene {}ms", timer.tock());
    camera_changed = false;
}

void configPipeline(bool shaderDirty, bool pipelineDirty) {
    camera_changed = true;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    if (shaderDirty || pipelineDirty) {
        state.sharc_reset_pending = true;
    }
#endif

    auto buffers = globalShaderBufferGroup.upload();
    state.params.global_buffers = (void**)buffers;
    initLaunchParams( state );
    defaultScene.bakeVolumeDensityForCurrentFrame(state.params);
    const auto build_stats = OptixUtil::consumeShaderModuleBuildStats();
    if (build_stats.shader_count != 0u ||
        build_stats.optix_ir_count != 0u ||
        build_stats.ptx_count != 0u ||
        build_stats.optix_module_count != 0u ||
        build_stats.cuda_module_count != 0u) {
        std::cout << "---Shader Summary Begin---" << std::endl
                  << "  shader       count=" << build_stats.shader_count
                  << "  time=" << build_stats.shader_compile_time_ms << " ms"   << std::endl
                  << "  optix_ir     count=" << build_stats.optix_ir_count
                  << "  time=" << build_stats.optix_ir_compile_time_ms << " ms" << std::endl
                  << "  ptx          count=" << build_stats.ptx_count
                  << "  time=" << build_stats.ptx_compile_time_ms << " ms"      << std::endl
                  << "  optix_module count=" << build_stats.optix_module_count
                  << "  time=" << build_stats.optix_module_time_ms << " ms"     << std::endl
                  << "  cuda_module  count=" << build_stats.cuda_module_count
                  << "  time=" << build_stats.cuda_module_time_ms << " ms"      << std::endl;
        std::cout << "---Shader Summary End---" << std::endl;
    }
    if (defaultScene.consumeVolumeSceneBindingsDirty()) {
        rebuildSceneAndBenchmark();
        state.params.handle = defaultScene.rootNode.handle;
    }

    // A new geometric light adds root IAS -> light IAS -> GAS traversal.
    // Gather it before createPipeline reads maxNodeDepth, not at the first
    // launch after the pipeline has already been sized for a point light.
    if (defaultScene.hasDirtyLightIAS()) {
        updateRootIAS();
    }

    if (shaderDirty) {
        timer.tick();
        if (pipelineDirty || !uploadMaterialEdits(state.sbt)) createSBT( state );
        timer.tock("SBT created \n");
    }

    timer.tick();
    OptixUtil::createPipeline(defaultScene.maxNodeDepth, pipelineDirty);
    if (pipelineDirty) {
        OptixUtil::resetPipelineProgramGroupsDirty(false);
    }
    timer.tock("Pipeline created \n");
}

void configPipeline(bool shaderDirty) {
    configPipeline(shaderDirty, shaderDirty);
}

void resetDlssHistory() { state.dlssReset = true; }

bool getDlssGuideFrame(DlssGuideFrame &frame)
{
    if (!state.params.dlss.enabled || state.dlssFailed) return false;
    frame.width = state.params.width; frame.height = state.params.height;
    frame.camera = state.params.cam; frame.previousCamera = state.params.dlss_previous_camera;
    frame.jitter = state.params.dlss.jitter;
    frame.historyValid = state.params.dlss.historyValid != 0;
    frame.pathSampler = state.params.pathSampling.mode;
    frame.nextSampleIndex = state.params.pathSampling.sampleIndex;
    frame.reflectionMotion = state.params.dlss.reflectionMotion != 0;
    const size_t count = size_t(frame.width)*frame.height;
    frame.motion.resize(count); frame.depth.resize(count);
    CUDA_CHECK(cudaMemcpy(frame.motion.data(), state.params.dlss.motion, count*sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(frame.depth.data(), state.params.dlss.depth, count*sizeof(float), cudaMemcpyDeviceToHost));
    if (frame.includeInputs) {
        frame.outputWidth=state.dlssTargetWidth; frame.outputHeight=state.dlssTargetHeight;
        frame.output.resize(size_t(frame.outputWidth)*frame.outputHeight);
        CUDA_CHECK(cudaMemcpy(frame.output.data(),reinterpret_cast<const void*>(state.denoised_buffer.handle),
            frame.output.size()*sizeof(float3),cudaMemcpyDeviceToHost));
        const auto copy = [count](auto &destination, const auto *source) {
            destination.resize(count);
            CUDA_CHECK(cudaMemcpy(destination.data(), source, count*sizeof(*source), cudaMemcpyDeviceToHost));
        };
        copy(frame.color, state.params.dlss.color);
        state.dlss->readMaterialGuides(frame.diffuse, frame.specular, frame.normal);
        frame.roughness.resize(count);
        for (size_t i=0; i<count; ++i) frame.roughness[i] = frame.normal[i].w;
        if(frame.reflectionMotion){
            std::vector<ushort2> packed(count);
            CUDA_CHECK(cudaMemcpy(packed.data(),state.params.dlss.specularHitDistance,count*sizeof(ushort2),cudaMemcpyDeviceToHost));
            frame.specularMotion.resize(count);frame.specularHitDistance.clear();
            for(size_t i=0;i<count;++i)frame.specularMotion[i]=denoiserUnpackMotion(packed[i]);
        } else {copy(frame.specularHitDistance,state.params.dlss.specularHitDistance);frame.specularMotion.clear();}
    }
    return true;
}

void prepareScene()
{
    defaultScene.dlssSceneChanged = true;
    rebuildSceneAndBenchmark();
    state.params.handle = defaultScene.rootNode.handle;
    state.params.subframe_index = 0;
}

void set_window_size_v2(int nx, int ny, zeno::vec2i bmin, zeno::vec2i bmax, zeno::vec2i target, bool keepRatio=true) {
  zeno::vec2i t;
  t[0] = target[0]; t[1] = target[1];
  int dx = bmax[0] - bmin[0];
  int dy = bmax[1] - bmin[1];
  if(keepRatio==true)
  {
    t[1] = (int)((float)dy/(float)dx*(float)t[0])+1;
  }
  state.params.width = t[0];
  state.params.height = t[1];
  float sx = (float)t[0]/(float)dx;
  float sy = (float)t[1]/(float)dy;
}
void set_window_size(int nx, int ny) {
    if (nx == state.params.width && ny == state.params.height) return;
    state.params.width = nx;
    state.params.height = ny;
    resize_dirty = true;
}

void set_physical_camera_param(float aperture, float shutter_speed, float iso, int scale, bool aces, bool exposure, bool panorama_camera, bool panorama_vr180, float pupillary_distance) {
    state.params.physical_camera_aperture = aperture;
    state.params.physical_camera_shutter_speed = shutter_speed;
    state.params.physical_camera_iso = iso;
    state.params.physical_camera_aces = aces;
    state.params.physical_camera_exposure = exposure;
    state.params.physical_camera_panorama_camera = panorama_camera;
    state.params.physical_camera_panorama_vr180 = panorama_vr180;
    state.params.physical_camera_pupillary_distance = pupillary_distance;
}
void set_perspective(float const *U, float const *V, float const *W, float const *E, float aspect, float fov, float fpd, float aperture) {
    set_perspective_by_fov(U,V,W,E,aspect,fov,0,0.024f,fpd,aperture,0.0f,0.0f,0.0f,0.0f);
}
void set_perspective_by_fov(float const *U, float const *V, float const *W, float const *E, float aspect, float fov, int fov_type, float L, float focal_distance, float aperture, float pitch, float yaw, float h_shift, float v_shift) {
    auto &cam = state.params.cam;
    cam.eye = make_float3(E[0], E[1], E[2]);
    cam.right = normalize(make_float3(U[0], U[1], U[2]));
    cam.up = normalize(make_float3(V[0], V[1], V[2]));
    cam.front = normalize(make_float3(W[0], W[1], W[2]));

    float half_radfov = fov * float(M_PI) / 360.0f;
    float half_tanfov = std::tan(half_radfov);
    cam.focal_length = L / 2.0f / half_tanfov;
    cam.focal_length = std::max(0.0001f,cam.focal_length);
    cam.aperture = std::max(0.0f,aperture);
    

    // L = L/cam.focal_length;
    // cam.focal_length = 1.0f;

    switch (fov_type){
        case 0:
            cam.height = L;
            break;
        case 1:
            cam.height = L / aspect;
            break;
        case 2:
            cam.height = sqrtf(L * L / (1.0f + aspect *aspect));
            break;
    }            
    cam.width = cam.height * aspect;

    cam.pitch = pitch;
    cam.yaw = yaw;
    cam.horizontal_shift = h_shift;
    cam.vertical_shift = v_shift;
    cam.focal_distance = std::max(cam.focal_length, focal_distance);
    camera_changed = true;
}
void set_perspective_by_focal_length(float const *U, float const *V, float const *W, float const *E, float aspect, float focal_length, float w, float h, float focal_distance, float aperture, float pitch, float yaw, float h_shift, float v_shift) {
    auto &cam = state.params.cam;
    cam.eye = make_float3(E[0], E[1], E[2]);
    cam.right = normalize(make_float3(U[0], U[1], U[2]));
    cam.up = normalize(make_float3(V[0], V[1], V[2]));
    cam.front = normalize(make_float3(W[0], W[1], W[2]));

    cam.focal_length = std::max(0.0001f,focal_length);
    cam.aperture = std::max(0.0f,aperture);

    cam.width = w;
    cam.height = h;
    cam.pitch = pitch;
    cam.yaw = yaw;
    cam.horizontal_shift = h_shift;
    cam.vertical_shift = v_shift;
    cam.focal_distance = std::max(cam.focal_length, focal_distance);
    camera_changed = true;
}

void set_outside_random_number(unsigned int outside_random_number) {
    state.params.outside_random_number = outside_random_number;
}

std::vector<float> optixgetimg_extra2(std::string name, int w, int h) {
    std::vector<float> tex_data(w * h * 3);
    if (name == "diffuse") {
        cudaMemcpy(tex_data.data(), (void*)state.accum_buffer_d.handle, sizeof(float) * tex_data.size(), cudaMemcpyDeviceToHost);
    }
    else if (name == "specular") {
        cudaMemcpy(tex_data.data(), (void*)state.accum_buffer_s.handle, sizeof(float) * tex_data.size(), cudaMemcpyDeviceToHost);
    }
    else if (name == "transmit") {
        cudaMemcpy(tex_data.data(), (void*)state.accum_buffer_t.handle, sizeof(float) * tex_data.size(), cudaMemcpyDeviceToHost);
    }
    else if (name == "background") {
        std::vector<ushort1> temp_buffer(w * h);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_b.handle, sizeof(ushort1) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            float v = toFloat(temp_buffer[i]);
            tex_data[i * 3 + 0] = v;
            tex_data[i * 3 + 1] = v;
            tex_data[i * 3 + 2] = v;
        }
    }
    else if (name == "mask") {
        std::vector<ushort3> temp_buffer(w * h);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_m.handle, sizeof(ushort3) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            float3 v = toFloat(temp_buffer[i]);
            tex_data[i * 3 + 0] = v.x;
            tex_data[i * 3 + 1] = v.y;
            tex_data[i * 3 + 2] = v.z;
        }
    }
    else if (name == "color") {
        cudaMemcpy(tex_data.data(), (void*)state.accum_buffer_p.handle, sizeof(float) * tex_data.size(), cudaMemcpyDeviceToHost);
    }
    else if (name == "albedo") {
        std::vector<ushort3> albedos(size_t(w) * h);
        CUDA_CHECK(cudaMemcpy(albedos.data(), (void*)state.albedo_buffer_p.handle,
                              albedos.size()*sizeof(ushort3), cudaMemcpyDeviceToHost));
        for (size_t i=0; i<albedos.size(); ++i) {
            const auto c = denoiserUnpack3(albedos[i]);
            tex_data[3*i] = c.x; tex_data[3*i+1] = c.y; tex_data[3*i+2] = c.z;
        }
    }
    else if (name == "normal") {
        std::vector<ushort4> normals(size_t(w) * h);
        CUDA_CHECK(cudaMemcpy(normals.data(), (void*)state.normal_buffer_p.handle,
                              normals.size() * sizeof(ushort4), cudaMemcpyDeviceToHost));
        for (size_t i=0; i<normals.size(); ++i) {
            const auto n = denoiserUnpack4(normals[i]);
            tex_data[3*i] = n.x;
            tex_data[3*i+1] = n.y;
            tex_data[3*i+2] = n.z;
        }
    }
    else {
        throw std::runtime_error("invalid optixgetimg_extra name: " + name);
    }
    return tex_data;
}

std::vector<float> rgb_to_rgba(const std::vector<float> &rgb_data, int w, int h) {
    std::vector<float> rgba_data(w * h * 4);
    for (auto j = 0; j < h; j++) {
        for (auto i = 0; i < w; i++) {
            auto rgb_index = j * w * 3 + i * 3;
            auto rgba_index = j * w * 4 + i * 4;
            rgba_data[rgba_index + 0] = rgb_data[rgb_index + 0];
            rgba_data[rgba_index + 1] = rgb_data[rgb_index + 1];
            rgba_data[rgba_index + 2] = rgb_data[rgb_index + 2];
            rgba_data[rgba_index + 3] = 1.0f;
        }
    }
    return rgba_data;
}

std::vector<float> rgba_to_rgb(const std::vector<float> &rgba_data, int w, int h) {
    std::vector<float> rgb_data(w * h * 3);
    for (auto j = 0; j < h; j++) {
        for (auto i = 0; i < w; i++) {
            auto rgb_index = j * w * 3 + i * 3;
            auto rgba_index = j * w * 4 + i * 4;
            rgb_data[rgb_index + 0] = rgba_data[rgba_index + 0];
            rgb_data[rgb_index + 1] = rgba_data[rgba_index + 1];
            rgb_data[rgb_index + 2] = rgba_data[rgba_index + 2];
        }
    }
    return rgb_data;
}

std::vector<Imath::half> optixgetimg_extra3(std::string name, int w, int h) {
    std::vector<Imath::half> tex_data(w * h * 3);
    if (name == "diffuse") {
        std::vector<float> temp_buffer(w * h * 3);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_d.handle, sizeof(temp_buffer[0]) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            tex_data[i] = temp_buffer[i];
        }
    }
    else if (name == "specular") {
        std::vector<float> temp_buffer(w * h * 3);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_s.handle, sizeof(temp_buffer[0]) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            tex_data[i] = temp_buffer[i];
        }
    }
    else if (name == "transmit") {
        std::vector<float> temp_buffer(w * h * 3);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_t.handle, sizeof(temp_buffer[0]) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            tex_data[i] = temp_buffer[i];
        }
    }
    else if (name == "background") {
        std::vector<Imath::half> temp_buffer(w * h);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_b.handle, sizeof(temp_buffer[0]) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            tex_data[i * 3 + 0] = temp_buffer[i];
            tex_data[i * 3 + 1] = temp_buffer[i];
            tex_data[i * 3 + 2] = temp_buffer[i];
        }
    }
    else if (name == "mask") {
        cudaMemcpy(tex_data.data(), (void*)state.accum_buffer_m.handle, sizeof(half) * tex_data.size(), cudaMemcpyDeviceToHost);
    }
    else if (name == "color") {
        std::vector<float> temp_buffer(w * h * 3);
        cudaMemcpy(temp_buffer.data(), (void*)state.accum_buffer_p.handle, sizeof(temp_buffer[0]) * temp_buffer.size(), cudaMemcpyDeviceToHost);
        for (auto i = 0; i < temp_buffer.size(); i++) {
            tex_data[i] = temp_buffer[i];
        }
    }
    else {
        throw std::runtime_error("invalid optixgetimg_extra name: " + name);
    }
    zeno::image_flip_vertical((ushort3*)tex_data.data(), w, h);
    return tex_data;
}

#include <mutex>
#include <condition_variable>

bool isPosClick = false;
std::function<void(glm::vec3)> clickPosCallback;
void get_click_pos(float xf, float yf, std::function<void(glm::vec3)> cbClickPosSig) {
    int w = state.params.width;
    int h = state.params.height;
    int x = xf * w;
    int y = yf * h;

    state.params.click_coord = make_uint2(x, h - 1 - y);
    state.params.click_dirty = true;

    clickPosCallback = std::move(cbClickPosSig);
    isPosClick = true;
}

std::function<void(std::tuple<std::string, std::string, uint32_t>)> clickIdCallback;
void get_click_id(float xf, float yf, std::function<void(std::tuple<std::string, std::string, uint32_t>)> cbClickIdSig) {
    int w = state.params.width;
    int h = state.params.height;
    int x = xf * w;
    int y = yf * h;
    
    state.params.click_coord = make_uint2(x, h - 1 - y);
    state.params.click_dirty = true;

    clickIdCallback = std::move(cbClickIdSig);
    isPosClick = false;
}

static void save_exr(float3* ptr, int w, int h, std::string path) {
    std::vector<float3> data(w * h);
    std::copy_n(ptr, w * h, data.data());
    zeno::image_flip_vertical(data.data(), w, h);
    const char *err = nullptr;
    int ret = SaveEXR((float *) data.data(), w, h, 3, 1, path.c_str(), &err);
    if (ret != 0) {
        if (err) {
            zeno::log_error("failed to perform SaveEXR to {}: {}", path, err);
            FreeEXRErrorMessage(err);
        }
    }
}
static void save_png_data(std::string path, int w, int h, float* ptr) {
    std::vector<uint8_t> data;
    data.reserve(w * h * 3);
    for (auto i = 0; i < w * h * 3; i++) {
        data.push_back(std::lround(ptr[i] * 255.0f));
    }
    std::string native_path = zeno::create_directories_when_write_file(path);
    stbi_flip_vertically_on_write(1);
    stbi_write_png(native_path.c_str(), w, h, 3, data.data(),0);
}
static void save_png_color(std::string path, int w, int h, float* ptr) {
    std::vector<uint8_t> data;
    data.reserve(w * h * 3);
    for (auto i = 0; i < w * h * 3; i++) {
        data.push_back(std::lround(pow(ptr[i], 1.0f/2.2f) * 255.0f));
    }
    std::string native_path = zeno::create_directories_when_write_file(path);
    stbi_flip_vertically_on_write(1);
    stbi_write_png(native_path.c_str(), w, h, 3, data.data(),0);
}

static void updateRayGen(bool aov, RaygenDenoiser denoiser) {
    using namespace OptixUtil;

    const bool rain=usesRainLighting(), meshWeather=usesMeshWeather();
    const auto newConfig = std::make_tuple(aov, denoiser, rain, meshWeather);
    if (newConfig == raygenConfig) return;
    state.params.subframe_index = 0;

    auto source = sutil::lookupIncFile("PTKernel.cu");
    std::vector<std::string> macros {
        "--define-macro=ZENO_SCENE_RAIN="+std::to_string(rain),
        "--define-macro=ZENO_SCENE_MESH_WEATHER="+std::to_string(meshWeather),
        "--define-macro=__AOV__="+std::to_string(aov),
        "--define-macro=DENOISE="+std::to_string(denoiser != RaygenDenoiser::None),
        "--define-macro=DLSS_RAYGEN="+std::to_string(denoiser == RaygenDenoiser::Dlss || denoiser == RaygenDenoiser::DlssReflected),
        "--define-macro=DLSS_REFLECTED_MOTION="+std::to_string(denoiser == RaygenDenoiser::DlssReflected),
        "--define-macro=SHARC_UPDATE_PASS=0",
    };

    if (!createModule(raygen_module.reset(), context, source, "PTKernel.cu", macros))
        throw std::runtime_error("raygen module failed to compile");
    createRenderGroups(context, raygen_module);

    createSBT(state, true);
    createPipeline(defaultScene.maxNodeDepth, true);
    raygenConfig = newConfig;
}

void optixBeginFrame() {
    if(!defaultScene.clusterMaterials)return;
    zeno::cluster::TimelineRange timeline("CLAS textures: close submission window");
    const auto start=std::chrono::steady_clock::now();
    {
        defaultScene.clusterMaterials->beginFrame();
    }
    if(zenovis::camera_session::active()) {
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(ms>=20.)zeno::log_info("OptiX recorded texture pause hitch: phase={}, wall={} ms",
            zeno::getSession().userData().get2<int>("optix-test-phase",-1),ms);
    }
}

void optixrender(int fbo, int samples, bool denoise, bool simpleRender) {
    namespace cr=zenovis::camera_session;
    cr::Frame replayCamera;
    const bool cameraReplay=cr::replay(replayCamera);
    if(cameraReplay) {
        auto& c=state.params.cam;
        auto vector=[&](cr::Field first){return make_float3(float(replayCamera.values[first]),float(replayCamera.values[first+1]),float(replayCamera.values[first+2]));};
        c.eye=vector(cr::eye_x);c.right=vector(cr::right_x);c.up=vector(cr::up_x);c.front=vector(cr::front_x);
#define RESTORE_LENS(member,field) c.member=float(replayCamera[cr::field]);
        RESTORE_LENS(horizontal_shift,horizontal_shift) RESTORE_LENS(vertical_shift,vertical_shift)
        RESTORE_LENS(pitch,pitch) RESTORE_LENS(yaw,yaw) RESTORE_LENS(focal_length,focal_length)
        RESTORE_LENS(aperture,aperture) RESTORE_LENS(focal_distance,focal_distance)
        RESTORE_LENS(width,sensor_width) RESTORE_LENS(height,sensor_height)
#undef RESTORE_LENS
        camera_changed=replayCamera[cr::moving]!=0;
        if(replayCamera[cr::picking]!=0)state.params.click_coord=make_uint2(unsigned(replayCamera[cr::click_x]),unsigned(replayCamera[cr::click_y]));
        state.params.physical_camera_aperture=float(replayCamera[cr::physical_aperture]);
        state.params.physical_camera_shutter_speed=float(replayCamera[cr::shutter_speed]);state.params.physical_camera_iso=float(replayCamera[cr::iso]);
        state.params.physical_camera_aces=replayCamera[cr::aces]!=0;state.params.physical_camera_exposure=replayCamera[cr::exposure]!=0;
        state.params.physical_camera_panorama_camera=replayCamera[cr::panorama]!=0;state.params.physical_camera_panorama_vr180=replayCamera[cr::vr180]!=0;
        state.params.physical_camera_pupillary_distance=float(replayCamera[cr::pupil_distance]);
    }
    zeno::cluster::TimelineRange timeline("OptiX: render frame");
    state.viewport_pixels=nullptr;

    const auto renderStart=std::chrono::steady_clock::now();
    const char* timingEnv=std::getenv("ZENO_OPTIX_RENDER_TIMING");
    const bool verbose=timingEnv && timingEnv[0]=='1';
    const bool capture=zeno::framecapture::enabled();
    const char* queryTimingDirectory=std::getenv("ZENO_OPTIX_QUERY_TIMING");
    const bool queryTiming=queryTimingDirectory&&*queryTimingDirectory;
    const double queryTimingStart=queryTiming?zeno::framecapture::nowMs():0.;
    const bool recordCamera=cr::active()&&defaultScene.clusterAsset;
    const bool profile=verbose||capture||queryTiming;
    const bool hostTimings=profile||recordCamera;
    const double captureStart=capture?zeno::framecapture::nowMs():0;
    const double captureThreadStart=capture?zeno::framecapture::threadMs():0;
    auto setupTick=renderStart;
    const auto setupCheckpoint=[&] {
        if(!hostTimings)return 0.;
        const auto now=std::chrono::steady_clock::now();
        const double ms=std::chrono::duration<double,std::milli>(now-setupTick).count();
        setupTick=now;return ms;
    };
    bool imageRendered = false;

    if (!output_buffer_o) throw sutil::Exception("no output_buffer_o");
#ifdef OPTIX_BASE_GL
    if (!gl_display_o) throw sutil::Exception("no gl_display_o");
#endif
    
    bool enable_output_aov = zeno::getSession().userData().get2<bool>("output_aov", false);
    if (state.params.needAOV != enable_output_aov) {
        resize_dirty = true;
    }
    state.params.needAOV = enable_output_aov;
    const auto& runtimeOptions=zeno::getSession().userData();
    const bool hasMegaGeometry=defaultScene.clusterAsset || !defaultScene.waterSettings.empty() ||
                               !defaultScene.megaSurfaceSettings.empty();
    const unsigned int debugView=hasMegaGeometry?
        std::clamp(runtimeOptions.get2<int>("optix-clas-debug-view",0),0,7):0;
    // Denoising mixes cluster IDs, coverage and signed normal colors.
    if(debugView)denoise=false;
    auto& ud = zeno::getSession().userData();
    if (ud.get2<bool>("optix-dlss-reset",false)) {
        state.dlssReset=true;
        ud.set2("optix-dlss-reset",false);
    }
    if (samples <= 0 || ud.get2<bool>("viewport-optix-pause", false)) return;
    const char* backend = std::getenv("ZENO_OPTIX_DENOISER");
    const bool requested = denoise && !ud.has("optix_image_path") &&
        (ud.get2<bool>("optix-dlss", false) || (backend && std::string_view(backend)=="dlss"));
    const int requestedPreset = ud.get2<int>("optix-dlss-preset", 5);
    if (requested != state.dlssWasRequested || requestedPreset != state.dlssRequestedPreset) {
        state.dlssFailed = false;
        state.dlssReset = true;
        state.dlssWasRequested = requested;
        state.dlssRequestedPreset = requestedPreset;
    }
    // Perspective guides do not describe panorama, tilted lenses, or DoF.
    const auto& cam = state.params.cam;
    const bool supportedCamera = !state.params.physical_camera_panorama_camera &&
        cam.pitch==0.f && cam.yaw==0.f && (cam.aperture<.05f || cam.aperture>24.f);
    const unsigned renderWidth = state.params.width, renderHeight = state.params.height;
    const int viewportWidth = ud.get2<int>("optix-dlss-output-width", renderWidth);
    const int viewportHeight = ud.get2<int>("optix-dlss-output-height", renderHeight);
    // Reconstruct only an already reduced viewport render. Native-resolution
    // RR stays at 1:1, and other denoisers keep their existing display behavior.
    const bool upscaleDlss = requested && supportedCamera &&
        viewportWidth >= int(renderWidth) && viewportHeight >= int(renderHeight) &&
        (viewportWidth > int(renderWidth) || viewportHeight > int(renderHeight));
    const unsigned targetWidth = upscaleDlss ? unsigned(viewportWidth) : renderWidth;
    const unsigned targetHeight = upscaleDlss ? unsigned(viewportHeight) : renderHeight;
    if(resize_dirty || targetWidth!=state.dlssTargetWidth || targetHeight!=state.dlssTargetHeight){
        state.dlssFailed=false; state.dlssReset=true;
        state.dlssTargetWidth=targetWidth; state.dlssTargetHeight=targetHeight;
    }
    state.dlssOutputActive=false;
    bool useDlss = requested && supportedCamera && !state.dlssFailed;
    std::string dlssReason;
    if (useDlss) {
        if (!state.dlss) state.dlss=std::make_unique<DlssDenoiser>();
        useDlss=state.dlss->prepare(state.params.width,state.params.height,dlssReason,requestedPreset,targetWidth,targetHeight);
        if (!useDlss) {
            state.dlssFailed=true;
            zeno::log_warn("DLSS RR unavailable; using OptiX denoising: {}",dlssReason);
        }
    }
    if (!useDlss && state.dlssWasActive) {
        state.params.subframe_index=0;
        defaultScene.dlssMotion.clear();
        defaultScene.dlssSceneChanged=true;
    }
    state.dlssWasActive=useDlss;
    // Runtime denoiser toggles need not evaluate the graph. Keep tracking in
    // step with this actual draw and publish the current frame's data view.
    const bool motionTrackingChanged=defaultScene.enableDlssMotion(useDlss);
    if (!useDlss) {
        state.params.handle=useClusterViewTransform()?state.cluster_view_handle:defaultScene.rootNode.handle;
        // Keep NGX initialized for this renderer context. Repeated SDK
        // shutdown/init cycles during viewport toggles are not reliable.
        if (state.dlss) state.dlss->suspend();
        state.params.dlss={};
        state.dlssReset=true;
    }
    state.params.pathSampling.seed = 0x1234abcdu;
    RaygenDenoiser raygenDenoiser = denoise ? RaygenDenoiser::Optix : RaygenDenoiser::None;
    if (useDlss)
        raygenDenoiser = state.dlss->reflectionMotionEnabled() ? RaygenDenoiser::DlssReflected : RaygenDenoiser::Dlss;
    const bool viewMoving=camera_changed||resize_dirty;
    const bool pickingForFrame=state.params.click_dirty;
    updateState( *output_buffer_o, state.params, enable_output_aov );
    const double cameraSetupMs=setupCheckpoint();
    const bool interactive = !runtimeOptions.has("optix_image_path");
    if(defaultScene.clusterAsset)
        defaultScene.clusterAsset->setFrozen(interactive&&runtimeOptions.get2<bool>("optix-test-freeze-geometry",false));
    static const bool asyncClusterRays=[] {
        const auto* v=std::getenv("ZENO_CLAS_ASYNC_RAYS");
        return !(v && std::strcmp(v,"0")==0);
    }();
    static const bool asyncSharcRays=[] {
        const auto* v=std::getenv("ZENO_CLAS_ASYNC_SHARC");
        return !(v && std::strcmp(v,"0")==0);
    }();
    static const bool asyncClusterPicking=[] {
        const auto* v=std::getenv("ZENO_CLAS_ASYNC_PICK");return !(v&&std::strcmp(v,"0")==0);
    }();
    static const bool batchPickReadback=[] {
        const auto* v=std::getenv("ZENO_CLAS_BATCH_PICK_READBACK");return !(v&&std::strcmp(v,"0")==0);
    }();
    // Keep multi-sample, offline, OptiX denoising and legacy picking on their
    // established stream; those paths can reuse d_params within one frame.
    // Single-sample RR orders its guide resolve and denoiser after the ray
    // stream completion event before display reads stream 0.
    // For a single-sample SHARC preview, update, resolve and the query-params
    // copy stay ordered on stream 0. launchSubframe's resource event fences
    // that complete prefix before the nonblocking query and display copy.
    // Interactive display completion fences every previous ray launch before
    // Runtime::update can retire its CLAS scene at the start of the next frame.
    const auto renderStream=asyncClusterRays && interactive && samples==1 && (!denoise || useDlss) &&
        output_buffer_type==sutil::CUDAOutputBufferType::CUDA_DEVICE &&
        (!state.params.click_dirty||(asyncClusterPicking&&!runtimeOptions.get2<bool>("optix-sharc",true))) &&
        (!runtimeOptions.get2<bool>("optix-sharc",true)||asyncSharcRays) &&
        (useClusterViewTransform() || !defaultScene.waterSettings.empty() || !defaultScene.megaSurfaceSettings.empty() ||
            (defaultScene.clusterAsset && defaultScene.candidates.empty()))?state.stream.handle:nullptr;
    output_buffer_o->setStream(renderStream);
    if(renderStream) {
        static bool announced=false;
        if(!announced){zeno::log_info("CLAS nonblocking ray stream enabled: explicit resource and feedback fences");announced=true;}
    }
    const bool keepHistory = interactive && defaultScene.clusterAsset && debugView == 0 &&
        runtimeOptions.get2<bool>("optix-clas-keep-history", false);
    const uint32_t historyLimit = uint32_t(std::clamp(runtimeOptions.get2<int>("optix-clas-history-limit", 16), 4, 256));
    if (keepHistory != state.keep_cluster_history || historyLimit != state.cluster_history_limit) {
        state.params.subframe_index = 0;
        state.cluster_history_recovery = 0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending = true;
#endif
    }
    state.keep_cluster_history = keepHistory;
    state.cluster_history_limit = historyLimit;
    OptixUtil::maintainAllocatorBudgets(defaultScene.clusterAsset.get());
    const uint64_t previousCut = defaultScene.clusterAsset ? defaultScene.clusterAsset->stats().cutVersion : 0;
    const bool logClasUpdates = runtimeOptions.get2<bool>("optix-clas-log-updates", false);
    const bool clusterChanged=defaultScene.updateClusters(state.params,interactive,
        {runtimeOptions.get2<bool>("optix-clas-adaptive-lod",true),runtimeOptions.get2<float>("optix-clas-pixel-error",0.f),
         interactive ? zeno::gpu_memory::rendererMemoryPressure.load(std::memory_order_relaxed) : 0.f, logClasUpdates});
    // The projection and the ray shader must see the same current sun.
    if(!defaultScene.waterProjections.empty())finalizeLightSelectionWeights(state);
    const bool waterChanged=defaultScene.updateWater(state.params,interactive);
    // Queue selection before rays, then finish the disjoint back bank after
    // submission. Only the next pre-render update may publish that bank.
    const bool deferMegaSurfaces=interactive && renderStream;
    const bool megaSurfaceChanged=defaultScene.updateMegaSurfaces(state.params,interactive,deferMegaSurfaces);
    state.params.megaSurfaces=defaultScene.megaSurfaces?defaultScene.megaSurfaces->launch():zeno_mega_surface::Launch{};
    if(defaultScene.consumeStreamPlacementChanges()) {
        state.params.subframe_index=0;state.params.history_samples=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending=true;
#endif
    }
    state.params.rainBatch=nullptr;
    state.params.meshWeather={};
    state.params.water=defaultScene.water?defaultScene.water->launch():zeno_water_device::SceneLaunch{};
    updateRayGen(enable_output_aov, raygenDenoiser);
    if(waterChanged || megaSurfaceChanged) {
        state.params.subframe_index=0;state.params.history_samples=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending=true;
#endif
    }
    if(waterChanged && logClasUpdates) {
        const auto s=defaultScene.water->statistics();
        zeno::log_info("Water: {} clusters, {} triangles, depth {}..{}, tessellation={} ms, submit={} ms, FFT={} ms, CLAS={} ms, GAS={} ms, memory={} MiB, edge={} px{}",
            s.clusters,s.triangles,s.minDepth,s.maxDepth,s.tessellationMs,s.submitMs,s.fftMs,s.clasMs,s.gasMs,double(s.bytes)/1048576.,s.effectiveEdgePixels,s.qualityLimited?" (budget limited)":"");
    }
    const auto clusterStats = defaultScene.clusterAsset ? defaultScene.clusterAsset->stats() : zeno::cluster::RuntimeStats{};
    zeno::getSession().userData().set2("optix-clas-lod-status",defaultScene.clusterAsset ? zeno::format(
        "Requested {} px | Effective {} px | Pool {}% | {}",
        std::round(clusterStats.requestedPixelError*100.f)/100.f,std::round(clusterStats.effectivePixelError*100.f)/100.f,int(100.f*clusterStats.poolLoad+.5f),
        clusterStats.qualityLimited ? (clusterStats.adaptiveLod ? "Budget limited" : "Requested quality cannot fit") :
            clusterStats.settled ? "Settled" : "Streaming") : std::string("No CLAS asset"));
    const bool cutChanged = clusterChanged && clusterStats.cutVersion != previousCut;
    const double clusterSetupMs=setupCheckpoint();
    std::unique_lock<std::recursive_mutex> clusterSubmission;
    const auto clusterSubmitStart=std::chrono::steady_clock::now();
    if(defaultScene.clusterAsset)clusterSubmission=std::unique_lock<std::recursive_mutex>(zeno::cluster::renderSubmissionMutex());
    const double clusterSubmitWaitMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-clusterSubmitStart).count();
    // Select the completed CLAS scene before uploading camera-relative root
    // transforms. A moving frame needs one root update, even when both change.
    if(motionTrackingChanged || viewMoving || clusterChanged || waterChanged || megaSurfaceChanged || defaultScene.clusterRootDirty || defaultScene.waterRootDirty || defaultScene.megaSurfaceRootDirty || useClusterViewTransform())updateRootIAS();
    // Logical hierarchy edits can change depth without a CLAS/water update.
    // The pipeline cache makes an unchanged depth/program set a no-op.
    OptixUtil::createPipeline(defaultScene.maxNodeDepth,false);
    const double rootSetupMs=setupCheckpoint();
    auto* materials=debugView==0?defaultScene.clusterMaterials.get():nullptr;
    if(materials)materials->setFrozen(interactive&&runtimeOptions.get2<bool>("optix-test-freeze-textures",false));
    const bool clearTexturesForFrame=runtimeOptions.get2<bool>("optix-clas-clear-textures",false);
    if(clearTexturesForFrame) {
        zeno::getSession().userData().set2("optix-clas-clear-textures",false);
        if(defaultScene.clusterMaterials)defaultScene.clusterMaterials->clearResidency();
        state.params.subframe_index=0;state.params.history_samples=0;state.cluster_history_recovery=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending=true;
#endif
    }
    const bool twoSidedOpaque=runtimeOptions.get2<bool>("optix-clas-two-sided-opaque",true);
    const bool opaqueShadowAllowed=defaultScene.canUseOpaqueClusterShadows();
    if(twoSidedOpaque!=state.cluster_two_sided_opaque) {
        state.cluster_two_sided_opaque=twoSidedOpaque;
        state.params.subframe_index=0;state.params.history_samples=0;state.cluster_history_recovery=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending=true;
#endif
        if(profile)zeno::log_info("CLAS material sidedness: twoSidedOpaque={}, history reset=1",twoSidedOpaque);
    }
    if(materials) {
        const auto v=[](float3 a){return std::array<float,3>{a.x,a.y,a.z};};
        const auto& cam=state.params.cam;
        materials->setView({v(cam.eye),v(cam.right),v(cam.up),v(cam.front),
            cam.width/(2.f*cam.focal_length),cam.height/(2.f*cam.focal_length)},interactive&&!state.params.physical_camera_panorama_camera);
        materials->prepare(interactive,uint32_t(state.params.width)*uint32_t(state.params.height),viewMoving,clusterStats.planningPending);
    }
    state.params.cluster_materials=materials?materials->launch(twoSidedOpaque,opaqueShadowAllowed):zeno_cluster_device::MaterialLaunch{};
    const double materialSetupMs=setupCheckpoint();
    // Primary texture fallbacks shorten history only at affected pixels.
    // Stochastic secondary misses never restart the whole image. Offline
    // output still retries every incomplete texture pass below.
    if (cutChanged) {
        if (keepHistory)
            state.cluster_history_recovery = historyLimit;
        else {
            state.params.subframe_index = 0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
            state.sharc_reset_pending = true;
#endif
        }
    }
    state.cluster_history_bounded = keepHistory && state.cluster_history_recovery > 0;
    state.params.cluster_data=defaultScene.clusterAsset?defaultScene.clusterAsset->descriptors():nullptr;
    state.params.cluster_feedback=interactive && defaultScene.clusterAsset?
        defaultScene.clusterAsset->viewFeedback():zeno_cluster_device::ViewFeedback{};
    if(state.params.cluster_debug_view!=debugView) {
        state.params.subframe_index=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        state.sharc_reset_pending=true;
#endif
    }
    state.params.cluster_debug_view=debugView;
    if (state.hasTimelineMaterial && state.params.sceneFrame != defaultScene.frameid) {
        state.params.subframe_index = 0;
        state.params.history_samples = 0;
    }
    state.params.sceneFrame = defaultScene.frameid;
    finalizeLightSelectionWeights(state);
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    // Primary-hit diagnostic colors do not consume or update radiance caches.
    bool sharc_enabled = debugView==0 && prepareSharc(state);
    if(debugView)state.params.sharc={};
    state.dlssReset |= sharc_enabled != state.dlssSharcEnabled;
    state.dlssSharcEnabled = sharc_enabled;
#endif

    if (denoise) {
        auto w = state.params.width;
        auto h = state.params.height;
        size_t byte_size = sizeof(ushort3) * w * h;
        state.albedo_buffer_p.resize(byte_size);
        state.normal_buffer_p.resize(sizeof(ushort4) * w * h);
    } else {
        state.albedo_buffer_p.reset();
        state.normal_buffer_p.reset();
    }
    state.params.albedo_buffer = (ushort3*)state.albedo_buffer_p.handle;
    state.params.normal_buffer = (ushort4*)state.normal_buffer_p.handle;

    state.params.max_bounce = static_cast<unsigned int>(std::clamp(
        ud.get2<int>("optix-max-bounce", 4), 1, 255));
    const bool progressiveOcean = useDlss && !upscaleDlss && !debugView && defaultScene.water &&
        defaultScene.water->hasChoppyOcean() && !viewMoving && !waterChanged && !megaSurfaceChanged &&
        !cutChanged && !defaultScene.dlssSceneChanged && state.params.subframe_index != 0;
    if (useDlss) {
        state.params.dlss.reflectionMotion = state.dlss->reflectionMotionEnabled();
        state.dlssReset |= !defaultScene.prepareDlssMotion(state.params.cam,state.params.dlss);
        state.params.handle=defaultScene.dlssMotion.handle();
        state.dlss->beginFrame(state.params.cam,
            state.dlssReset || state.dlssMaxBounce!=state.params.max_bounce,
            state.params.dlss,state.params.dlss_previous_camera,
            bool(defaultScene.water || defaultScene.megaSurfaces), progressiveOcean, bool(defaultScene.water));
        state.dlssReset=false;
        state.dlssMaxBounce=state.params.max_bounce;
    }
    // Contact, precipitation projection and lighting all use this frame's IAS.
    defaultScene.publishMovingSnow();
    if(!debugView && !state.params.physical_camera_panorama_camera &&
       state.params.cam.pitch==0.f && state.params.cam.yaw==0.f) {
        const auto& p=state.params;
        zeno::water::WeatherLight lighting{
            p.usingHdrSky && p.skynx && p.skyny ? p.sky_texture : 0,
            {p.sky_rotation[0],p.sky_rotation[1],p.sky_rotation[2]},p.sky_strength};
        // Split the dominant source from the environment fill for ice crystals.
        // The HDR highlight is stored in texture space, distant lights in world space.
        const auto key=p.waveLight;
        const bool fromSky=p.lightSelection.pmf(LightSelection::Group::Distant)==0.f;
        if(key.w>0.f) {
            lighting.keyFromSky=fromSky;
            auto rotate=[&](const float4& r){return r.x*key.x+r.y*key.y+r.z*key.z;};
            const auto& inv=p.sky_onitator;
            lighting.key=fromSky?make_float3(rotate(inv[0]),rotate(inv[1]),rotate(inv[2])):make_float3(key);
            lighting.irradiance=p.waveIrradiance*key.w;
            lighting.radius=p.waveRadius;
        }
        if(lighting.sky) {
            const auto e=lighting.irradiance;
            const float peak=fromSky?.2722287f*e.x+.6740818f*e.y+.0536895f*e.z:0.f;
            lighting.ambient=std::max(0.f,p.envavg*p.sky_strength-peak)*.07957747f;
        }
        auto& weather=state.params.meshWeather;
        if(p.handle && meshWeatherFeatures(true) && defaultScene.hasPrecipitationReceivers()) {
            using Map=zeno_water_device::WeatherMap;
            static_assert(Map::side%3==0);
            auto& precipitation=defaultScene.precipitation;
            weather.map=precipitation.prepareMeshMap(p.cam);
            // The camera-relative root revision changes on translation, refit
            // or build, even if the traversable handle stays unchanged.
            const auto revision=defaultScene.rootNode.revision;
            if(!precipitation.meshMapCurrent(p.handle,revision)) {
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(state.d_params.handle),&p,sizeof(Params),cudaMemcpyHostToDevice,0));
                OPTIX_CHECK(optixLaunch(OptixUtil::pipeline,0,state.d_params.handle,sizeof(Params),&state.sbt,
                                        Map::side,Map::side/3,3));
                precipitation.meshMapBuilt(p.handle,revision);
            }
        }
        auto traceSnow=[&](zeno_water_device::SnowQueue* queue) {
            using Queue=zeno_water_device::SnowQueue;
            constexpr unsigned slots=Queue::Capacity+Queue::SmallCapacity;
            static_assert(slots%4==0);
            weather.shadows=queue;
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(state.d_params.handle),&p,sizeof(Params),cudaMemcpyHostToDevice,0));
            OPTIX_CHECK(optixLaunch(OptixUtil::pipeline,0,state.d_params.handle,sizeof(Params),&state.sbt,slots/4,1,4));
            weather.shadows=nullptr;
        };
        state.params.water.precipitation=defaultScene.precipitation.project(defaultScene.water.get(),
            defaultScene.weatherFields,p.cam,lighting,p.width,p.height,OptixUtil::context,&weather,traceSnow);
        state.params.rainBatch=defaultScene.precipitation.rainBatch();
    }
    constexpr int max_samples_once = Params::maxSamplesPerLaunch;
    const double stateSetupMs=setupCheckpoint();
    uchar4* result_buffer_data = output_buffer_o->map();
    const double mapSetupMs=setupCheckpoint();

    if (ud.has("optix_image_path")) {
        state.params.frame_time = 0;
    }
    state.params.pause = false;

    const bool up2x = !useDlss && ud.get2("optix_render_up2x", false);
    if (denoise) {
        auto w = state.params.width;
        auto h = state.params.height;

        int output_w = useDlss ? targetWidth : up2x ? 2*w : w;
        int output_h = useDlss ? targetHeight : up2x ? 2*h : h;
        state.denoised_buffer.resize(output_w * output_h * sizeof(float)*3);

        OptiXDenoiser::Data data {};
        data.up2x      = up2x;
        data.width     = w;
        data.height    = h;
        data.color     = state.accum_buffer_p.handle;
        data.albedo    = state.albedo_buffer_p.handle;
        data.normal    = state.normal_buffer_p.handle;
        data.outputs.push_back( state.denoised_buffer );
        
        if (!useDlss) {
            state.denoiser.init(OptixUtil::context, data,
                0, 0, false, false, false,
                OPTIX_DENOISER_ALPHA_MODE_COPY, false);
        } else {
            if (!state.denoiser.empty()) state.denoiser.reset();
        }
        state.params.denoised_buffer = (float3*)state.denoised_buffer.handle;
    } else {
        if (!state.denoiser.empty()) state.denoiser.reset();
        state.params.denoised_buffer = 0;
    }
    const double denoiserSetupMs=setupCheckpoint();
    auto& traceBegin=state.frame_trace_begin;
    auto& traceEnd=state.frame_trace_end;
    bool traceEndRecorded=false;
    bool queuedViewportReadback=false,queuedViewportPick=false;
    if(profile){
        if(!traceBegin)CUDA_CHECK(cudaEventCreate(&traceBegin));
        if(!traceEnd)CUDA_CHECK(cudaEventCreate(&traceEnd));
        if(!interactive)CUDA_CHECK(cudaEventRecord(traceBegin,0));
    }
    const double setupMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-renderStart).count();
    const double eventSetupMs=setupCheckpoint();
    double submitCpuMs=0,requestCpuMs=0,traceWaitMs=0,outputUnmapMs=0,textureAdvanceMs=0;
    double materialBeginMs=0,uploadParamsMs=0,launchCallMs=0,streamFenceMs=0,displaySubmitMs=0,traceEventMs=0;
    double launchThreadMs=0;
    if (state.params.subframe_index == 0)
        state.params.history_samples = 0;
    // Integration-only sequence-boundary check; does not alter history weight.
    if (interactive) {
        static bool testedSequenceStart = false;
        if (!testedSequenceStart) {
            if (const char* start = std::getenv("ZENO_OPTIX_TEST_SAMPLE_SEQUENCE_START")) {
                state.params.subframe_index = uint32_t(std::strtoul(start, nullptr, 10));
                testedSequenceStart = true;
            }
        }
    }
    const uint32_t sampleStart = state.params.subframe_index;
    // Matched-random-number integration comparisons across LOD cuts. Normal
    // rendering retains the existing camera/material randomization.
    if (sampleStart == 0) {
        if (const char* seed = std::getenv("ZENO_OPTIX_TEST_RANDOM_SEED"))
            state.params.outside_random_number = uint32_t(std::strtoul(seed, nullptr, 10));
    }
    const uint32_t historyStart = state.params.history_samples;
    if(cameraReplay) {
        state.params.outside_random_number=uint32_t(replayCamera[cr::seed]);
        state.params.subframe_index=uint32_t(replayCamera[cr::sample_start]);
        state.params.history_samples=uint32_t(replayCamera[cr::history_start]);
        state.params.pathSampling.sampleIndex=uint32_t(replayCamera[cr::sample_start]);
    }
    static const int configuredSampler=[] {
        const auto* value=std::getenv("ZENO_OPTIX_PATH_SAMPLER");
        if(value && (std::string(value)=="4" || std::string(value)=="sobol" || std::string(value)=="sobol-burley"))return int(zeno_path_sampling::SobolBurley);
        return value && (std::string(value)=="0" || std::string(value)=="legacy")?
            int(zeno_path_sampling::Legacy):int(zeno_path_sampling::FAST);
    }();
    const int samplerChoice=runtimeOptions.get2<int>("optix-path-sampler",configuredSampler);
    const auto samplerMode=samplerChoice==int(zeno_path_sampling::Legacy)?zeno_path_sampling::Legacy:
        samplerChoice==int(zeno_path_sampling::SobolBurley)?zeno_path_sampling::SobolBurley:zeno_path_sampling::FAST;
    if(!state.pathSamplingResources || samplerMode!=state.params.pathSampling.mode) {
        if(!state.pathSamplingResources)state.pathSamplingResources=std::make_unique<zeno_path_sampling::Resources>();
        const auto sequence=state.params.pathSampling.sampleIndex;
        state.params.pathSampling=state.pathSamplingResources->launch(samplerMode,sequence,0x1234abcdu);
        state.params.history_samples=0;
        zeno::log_info("Path sampler: mode={}, sequence={}, independent accumulation history",samplerMode,sequence);
    }
    cr::Frame cameraFrame;
    if(recordCamera) {
        static uint64_t epoch=0;static const void* asset=nullptr;static uint32_t sceneId=0;
        if(epoch!=cr::generation()||asset!=defaultScene.clusterAsset.get()) {
            epoch=cr::generation();asset=defaultScene.clusterAsset.get();
            const auto& s=defaultScene.clusterSettings;
            nlohmann::json meta={{"manifest",defaultScene.clusterAssetManifest},{"revision",defaultScene.clusterAssetRevision},
                {"geometry_budget_bytes",s.geometryBytes},{"clas_budget_bytes",s.clasBytes},{"texture_budget_mib",s.textureMiB},
                {"host_budget_mib",s.hostTextureMiB},{"loads_per_frame",s.loadsPerFrame},{"pixel_error",s.pixelError},
                {"started_with_resident_scene",previousCut!=0}};
            for(const char* key:{"ZENO_CLAS_TEXTURE_BATCH_MAP","ZENO_CLAS_TEXTURE_STANDBY","ZENO_CLAS_TEXTURE_COMPLETION_RECYCLE",
                "ZENO_CLAS_HOST_GEOMETRY_MIB","ZENO_CLAS_TEXTURE_INLINE_BATCH","ZENO_CLAS_TEXTURE_UPLOAD_PRIORITY","ZENO_CLAS_TEXTURE_RECLAIM_CREDITS",
                "ZENO_CLAS_TEXTURE_MAP_BATCH_SIZE","ZENO_CLAS_TEXTURE_SCHEDULER","ZENO_CLAS_TEXTURE_CACHE","ZENO_CLAS_TEXTURE_PRIMARY_PRIORITY",
                "ZENO_CLAS_TEXTURE_LOOKAHEAD","ZENO_CLAS_TEXTURE_RETENTION","ZENO_CLAS_ASYNC_RAYS","ZENO_CLAS_ASYNC_SHARC",
                "ZENO_CLAS_TEXTURE_DELIVERY","ZENO_CLAS_TEXTURE_MIN_MIP","ZENO_CLAS_TEXTURE_MATERIAL_SETS","ZENO_CLAS_TEXTURE_BUDGET_GOVERNOR","ZENO_CLAS_TEXTURE_TEST_PRESSURE_FRAMES",
                "ZENO_CLAS_HOST_TILES","ZENO_CLAS_TEXTURE_DENSE_COARSE","ZENO_CLAS_OPAQUE_SHADOWS","ZENO_CLAS_TEXTURE_REUSE_VERTICES",
                "ZENO_CLAS_TEXTURE_EVENT_REUSE","ZENO_CLAS_TEXTURE_COARSE_SIDE","ZENO_CLAS_TEXTURE_MISSING_BUCKETS","ZENO_CLAS_ASYNC_PICK","ZENO_OPTIX_VALIDATE",
                "ZENO_CLAS_TEXTURE_GPU_INFLIGHT","ZENO_CLAS_TEXTURE_SUBMIT_WINDOW_MS","ZENO_OPTIX_READBACK_STREAM_FENCE",
                "ZENO_CLAS_TEXTURE_SYNC_EVENT_TIMING","ZENO_CLAS_GPU_TIMING","CUDA_MODULE_LOADING","CUDA_MODULE_DATA_LOADING","ZENO_OPTIX_HITCH_PROBE","ZENO_CLAS_PAGE_REUSE","ZENO_CLAS_BACKGROUND_EVENT_QUERY","ZENO_OPTIX_READBACK_QUERY","ZENO_CLAS_BATCH_PICK_READBACK","ZENO_CLAS_TEXTURE_NONBLOCKING_MAP_CREDITS","ZENO_OPTIX_POST_READY_SYNC","ZENO_CLAS_RESIDENCY_CACHE_MIB"}) {
                const char* value=std::getenv(key);meta["environment"][key]=value?nlohmann::json(value):nlohmann::json(nullptr);
            }
            CUmoduleLoadingMode loadingMode{};
            const auto loadingStatus=cuModuleGetLoadingMode(&loadingMode);
            meta["cuda_module_loading_mode"]=loadingStatus==CUDA_SUCCESS?
                (loadingMode==CU_MODULE_LAZY_LOADING?"lazy":"eager"):"query failed";
            meta["sharc_settings"]={{"sharcDownscaleFactor",runtimeOptions.get2<int>("optix-sharc-update-spacing",4)},
                {"sharcSceneScale",runtimeOptions.get2<float>("optix-sharc-scene-scale",1.f)},
                {"sharcAccumulationFrameNum",runtimeOptions.get2<int>("optix-sharc-accumulation-frames",20)},
                {"sharcStaleFrameNum",runtimeOptions.get2<int>("optix-sharc-stale-frames",60)},
                {"sharcRoughnessMin",runtimeOptions.get2<float>("optix-sharc-roughness-min",.2f)},
                {"sharcMaterialDemodulation",runtimeOptions.get2<bool>("optix-sharc-material-demodulation",false)},
                {"sharcSHEncoding",runtimeOptions.get2<bool>("optix-sharc-sh-encoding",false)}};
            sceneId=cr::scene(meta.dump());
        }
        const auto& c=state.params.cam;
        auto vector=[&](cr::Field first,float3 value){cameraFrame.values[first]=value.x;cameraFrame.values[first+1]=value.y;cameraFrame.values[first+2]=value.z;};
        vector(cr::eye_x,c.eye);vector(cr::right_x,c.right);vector(cr::up_x,c.up);vector(cr::front_x,c.front);
#define SAVE_LENS(member,field) cameraFrame[cr::field]=c.member;
        SAVE_LENS(horizontal_shift,horizontal_shift) SAVE_LENS(vertical_shift,vertical_shift)
        SAVE_LENS(pitch,pitch) SAVE_LENS(yaw,yaw) SAVE_LENS(focal_length,focal_length)
        SAVE_LENS(aperture,aperture) SAVE_LENS(focal_distance,focal_distance) SAVE_LENS(width,sensor_width) SAVE_LENS(height,sensor_height)
#undef SAVE_LENS
        cameraFrame[cr::render_start_ms]=std::chrono::duration<double,std::milli>(renderStart.time_since_epoch()).count();
        cameraFrame[cr::width]=state.params.width;cameraFrame[cr::height]=state.params.height;
        cameraFrame[cr::samples]=samples;cameraFrame[cr::simple_render]=simpleRender;cameraFrame[cr::denoise]=denoise;
        cameraFrame[cr::max_bounce]=state.params.max_bounce;cameraFrame[cr::sharc]=runtimeOptions.get2<bool>("optix-sharc",true);
        cameraFrame[cr::debug_view]=debugView;cameraFrame[cr::adaptive_lod]=runtimeOptions.get2<bool>("optix-clas-adaptive-lod",true);
        cameraFrame[cr::lod_pixel_error]=runtimeOptions.get2<float>("optix-clas-pixel-error",0.f);
        cameraFrame[cr::keep_history]=keepHistory;cameraFrame[cr::history_limit]=historyLimit;cameraFrame[cr::two_sided]=twoSidedOpaque;
        cameraFrame[cr::seed]=state.params.outside_random_number;cameraFrame[cr::sample_start]=state.params.subframe_index;cameraFrame[cr::history_start]=state.params.history_samples;
        cameraFrame[cr::moving]=viewMoving;cameraFrame[cr::picking]=state.params.click_dirty?(isPosClick?1:2):0;
        cameraFrame[cr::click_x]=state.params.click_coord.x;cameraFrame[cr::click_y]=state.params.click_coord.y;
        cameraFrame[cr::scene_id]=sceneId;cameraFrame[cr::geometry_version]=clusterStats.sceneVersion;
        cameraFrame[cr::clear_textures]=clearTexturesForFrame;
        cameraFrame[cr::effective_lod]=clusterStats.effectivePixelError;cameraFrame[cr::geometry_pending]=clusterStats.pendingGroups;
        cameraFrame[cr::physical_aperture]=state.params.physical_camera_aperture;cameraFrame[cr::shutter_speed]=state.params.physical_camera_shutter_speed;
        cameraFrame[cr::iso]=state.params.physical_camera_iso;cameraFrame[cr::aces]=state.params.physical_camera_aces;cameraFrame[cr::exposure]=state.params.physical_camera_exposure;
        cameraFrame[cr::panorama]=state.params.physical_camera_panorama_camera;cameraFrame[cr::vr180]=state.params.physical_camera_panorama_vr180;
        cameraFrame[cr::pupil_distance]=state.params.physical_camera_pupillary_distance;cameraFrame[cr::show_background]=state.params.show_background;
        cameraFrame[cr::freeze_textures]=runtimeOptions.get2<bool>("optix-test-freeze-textures",false);cameraFrame[cr::freeze_geometry]=runtimeOptions.get2<bool>("optix-test-freeze-geometry",false);
        cameraFrame[cr::sharc_spacing]=runtimeOptions.get2<int>("optix-sharc-update-spacing",5);cameraFrame[cr::sharc_scale]=runtimeOptions.get2<float>("optix-sharc-scene-scale",50.f);
        cameraFrame[cr::sharc_accumulation]=runtimeOptions.get2<int>("optix-sharc-accumulation-frames",20);cameraFrame[cr::sharc_stale]=runtimeOptions.get2<int>("optix-sharc-stale-frames",60);
        cameraFrame[cr::sharc_roughness]=runtimeOptions.get2<float>("optix-sharc-roughness-min",.4f);cameraFrame[cr::sharc_debug]=runtimeOptions.get2<bool>("optix-sharc-debug",false);
        cameraFrame[cr::sharc_demodulation]=runtimeOptions.get2<bool>("optix-sharc-material-demodulation",false);cameraFrame[cr::sharc_sh]=runtimeOptions.get2<bool>("optix-sharc-sh-encoding",false);
        cameraFrame[cr::need_aov]=state.params.needAOV;
    }
    const bool boundedThisRender = state.cluster_history_bounded;
    timer.tick();
    const uint32_t textureRandomSeed=state.params.outside_random_number;
    const uint32_t textureSamplerIndex=state.params.pathSampling.sampleIndex;
    for(unsigned int texturePass=0;;++texturePass) {
    // Probe one sample while cold, then replay the full requested sample set.
    // Failed texture passes never become offline output. Interactive passes
    // keep bounded history while the demand loader processes requests.
    const bool textureProbe=materials&&!interactive&&!materials->settled();
    const int passSamples=textureProbe?1:samples;
    // The display target is unused until RR completes. Keep multiframe
    // accumulation, upscaling and debug paths on the regular reconstruction.
    state.params.water.reflectionLayer=useDlss && !upscaleDlss && !debugView && !textureProbe &&
        passSamples==1 && state.params.water.reflectionMask
        ? result_buffer_data : nullptr;
    const auto submitStart=std::chrono::steady_clock::now();
    if(materials) {
        if(!interactive)materials->wait();
        materials->prepare(interactive);materials->beginPass();
        state.params.cluster_materials=materials->launch(twoSidedOpaque,opaqueShadowAllowed);
    }
    if(hostTimings)materialBeginMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-submitStart).count();
    const auto beginEventStart=std::chrono::steady_clock::now();
    bool traceDefaultPrefix=profile && interactive && !renderStream;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    // Include SHARC update/resolve in the timer even when the query moves
    // to another stream. The resource-ready dependency orders these events.
    traceDefaultPrefix|=profile && interactive && sharc_enabled;
#endif
    if(traceDefaultPrefix)CUDA_CHECK(cudaEventRecord(traceBegin,0));
    if(profile)traceEventMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-beginEventStart).count();
    for (int f = 0; f < passSamples; f += max_samples_once) { // 张心欣不要改这里

        if (state.params.subframe_index == 0)
            state.params.history_samples = 0;
        state.cluster_history_bounded = keepHistory && state.cluster_history_recovery > 0;
        if (state.cluster_history_bounded)
            state.params.history_samples = std::min(state.params.history_samples, historyLimit - 1);
        state.params.samples_per_launch = std::min(passSamples - f, max_samples_once);
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        if (sharc_enabled) {
            sharc_enabled = launchSharcUpdate(state);
            if (!sharc_enabled) {
                state.params.sharc = {};
            }
        }
#endif
        state.params.dlss.sampleIndex = static_cast<unsigned>(f);
        launchSubframe( result_buffer_data, state, denoise,hostTimings?&uploadParamsMs:nullptr,hostTimings?&launchCallMs:nullptr,
                       hostTimings?&streamFenceMs:nullptr,renderStream,profile&&interactive&&renderStream&&!traceDefaultPrefix?traceBegin:nullptr,(capture||recordCamera)?&launchThreadMs:nullptr);
        advanceAccumulation(state.params);
        if (state.cluster_history_recovery && clusterStats.settled)
            --state.cluster_history_recovery;
    }
    // Interactive endPass submits CPU-side texture requests and can block on
    // loader locks. Exclude that host wait from the GPU trace interval.
    const auto endEventStart=std::chrono::steady_clock::now();
    if(profile && interactive){CUDA_CHECK(cudaEventRecord(traceEnd,renderStream));traceEndRecorded=true;}
    if(profile)traceEventMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-endEventStart).count();
    // Queue display DMA before releasing CLAS submission and before texture
    // request processing. The host waits only for this frame's copy fence.
    const auto displaySubmitStart=std::chrono::steady_clock::now();
    {
    if(batchPickReadback&&asyncClusterPicking&&state.params.click_dirty&&interactive&&defaultScene.clusterAsset&&
        !denoise&&output_buffer_type==sutil::CUDAOutputBufferType::CUDA_DEVICE) {
        const size_t offset=isPosClick?offsetof(PickInfo,pos):offsetof(PickInfo,meta);
        const size_t bytes=isPosClick?sizeof(float3):sizeof(uint4);
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(state.viewport_pick.data())+offset,
            reinterpret_cast<const char*>(state.params.pick_buffer)+offset,bytes,cudaMemcpyDeviceToHost,renderStream));
        try {state.viewport_pick_ready.record(renderStream);}
        catch(...) {
            // An unrecorded fence cannot protect the pinned destination.
            cudaStreamSynchronize(renderStream);
            throw;
        }
        queuedViewportPick=true;
    }
    if(interactive && hasMegaGeometry && !denoise)
        queuedViewportReadback=output_buffer_o->enqueueHostReadback();
    if(renderStream) {
        // endPass reduces/readbacks the feedback on stream 0. It must not
        // inspect or recycle the launch context before these rays finish.
        state.render_complete.record(renderStream);
        CUDA_CHECK(cudaStreamWaitEvent(nullptr,state.render_complete.event,0));
    }
    if(defaultScene.water)defaultScene.water->rendered(renderStream);
    if(defaultScene.megaSurfaces)defaultScene.megaSurfaces->rendered(renderStream);
    }
    if(hostTimings)displaySubmitMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-displaySubmitStart).count();
    if(profile)submitCpuMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-submitStart).count();
    if(!materials)break;
    const auto requestStart=std::chrono::steady_clock::now();
    materials->endPass(interactive,viewMoving);
    if(hostTimings)requestCpuMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-requestStart).count();
    if(interactive)break;
    const bool textureMiss=materials->missed();materials->wait();
    if(!textureMiss && (!textureProbe||samples==1))break;
    if(texturePass>=127)throw std::runtime_error("Demand textures did not settle within 128 passes; the working set may exceed the texture budget");
    const auto textureStats=materials->stats(true);
    zeno::log_info("CLAS texture retry: pass={}, missing={}, probe={}, tiles={}, GPU bytes={}, host mip bytes={}",
        texturePass,textureMiss,textureProbe,textureStats.tilesRead,textureStats.deviceBytes,textureStats.hostMipBytes);
    state.params.subframe_index=0;state.params.history_samples=0;state.params.outside_random_number=textureRandomSeed;
    state.params.pathSampling.sampleIndex=textureSamplerIndex;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    state.sharc_reset_pending=true;
    if(sharc_enabled)sharc_enabled=prepareSharc(state);
#endif
    }
    // Serialize CPU submission, not GPU completion. Candidate builds own
    // another stream and disjoint back-scene storage, so the preparation
    // worker can submit its next phase while this frame is tracing.
    if(clusterSubmission.owns_lock())clusterSubmission.unlock();
    // Rays may use a nonblocking stream. Their completed event was queued as
    // a dependency of stream 0 above; RR, display conversion and readback now
    // use that same ordered stream rather than copying before denoising ends.
    if(useDlss)output_buffer_o->setStream(nullptr);
    if(useDlss && state.params.dlss.surfaceHits) {
        SurfaceMotionInput input{state.params.dlss.surfaceHits,state.params.dlss.instances,state.params.dlss.motion,
            state.params.cam,state.params.dlss_previous_camera,unsigned(state.params.width),unsigned(state.params.height),state.params.dlss.historyValid,state.params.dlss.jitter,
            state.params.dlss.refraction};
        if(defaultScene.megaSurfaces)defaultScene.megaSurfaces->resolveMotion(input);
        if(defaultScene.water)defaultScene.water->resolveMotion(input);
    } else {
        if(defaultScene.megaSurfaces)defaultScene.megaSurfaces->clearMotion();
        if(defaultScene.water)defaultScene.water->clearMotion();
    }
    const bool finishMegaBeforeDenoise=!useDlss;
    if(deferMegaSurfaces && finishMegaBeforeDenoise)defaultScene.prepareMegaSurfaces();
    float traceMs=0;
    if(profile){
        if(!traceEndRecorded)CUDA_CHECK(cudaEventRecord(traceEnd,renderStream));
    }
    if (denoise) {
        const auto w=state.params.width, h=state.params.height;
        const auto& rr=state.params.dlss;
        const bool nativeWater = useDlss && defaultScene.water && rr.historyValid && rr.surfaceHits &&
            !state.params.cluster_debug_view && w==targetWidth && h==targetHeight;
        // The stationary ocean pass fuses RR unpack with accumulation in the display buffer.
        cudaSurfaceObject_t oceanImage = 0;
        if (useDlss && !state.dlss->evaluate(state.params.cam, state.params.normal_buffer,
                reinterpret_cast<float3*>(state.denoised_buffer.handle),dlssReason,
                nativeWater && progressiveOcean && historyStart != 0 ? &oceanImage : nullptr)) {
            zeno::log_warn("DLSS RR evaluation failed; falling back to OptiX: {}",dlssReason);
            state.dlssFailed=true;
            state.dlssReset=true;
            // The raw frame and OptiX guides were generated by the same launch.
            OptiXDenoiser::Data data={};
            data.width=w; data.height=h;
            data.color=state.accum_buffer_p.handle;
            data.albedo=state.albedo_buffer_p.handle;
            data.normal=state.normal_buffer_p.handle;
            data.outputs.push_back(state.denoised_buffer);
            state.denoiser.init(OptixUtil::context,data,0,0,false,false,false,
                               OPTIX_DENOISER_ALPHA_MODE_COPY,false);
            useDlss=false;
        }
        if (useDlss) {
            // Only correct native RR display pixels. Keep the path accumulation,
            // guides and the reconstruction history owned by NGX unchanged.
            if (nativeWater) {
                defaultScene.water->stabilizeOcean(rr.surfaceHits,rr.motion,rr.color,
                    reinterpret_cast<float3*>(state.denoised_buffer.handle),w,h,rr.frameIndex,oceanImage);
            }
            if (state.params.water.reflectionLayer)
                zeno::water::compositeReflections(state.params.water.reflectionLayer,rr.depth,
                    reinterpret_cast<float3*>(state.denoised_buffer.handle),w,h,rr.jitter);
            defaultScene.dlssMotion.commit();
            if(defaultScene.megaSurfaces)defaultScene.megaSurfaces->commitMotion();
            if(defaultScene.water)defaultScene.water->commitMotion();
            defaultScene.dlssSceneChanged = false;
        } else state.denoiser.exec();
        if (!state.denoiserDisplay) state.denoiserDisplay=std::make_unique<DenoiserDisplay>();
        // OptiX input is already exposed. RR input/output is scene-linear.
        float exposure=1.f;
        if (useDlss && state.params.physical_camera_exposure) {
            const float aperture=std::clamp(state.params.cam.aperture,0.f,100.f);
            const float a=aperture<.0001f?state.params.physical_camera_aperture:aperture;
            exposure=.18f*state.params.physical_camera_iso*state.params.physical_camera_shutter_speed/
                ((1000.f/65.f)*a*a);
        }
        if(useDlss && (targetWidth!=w || targetHeight!=h)){
            if(!dlss_output_buffer_o)dlss_output_buffer_o.emplace(sutil::CUDAOutputBufferType::CUDA_DEVICE,targetWidth,targetHeight);
            else if(dlss_output_buffer_o->width()!=targetWidth || dlss_output_buffer_o->height()!=targetHeight)
                dlss_output_buffer_o->resize(targetWidth,targetHeight);
            auto* pixels=dlss_output_buffer_o->map();
            state.denoiserDisplay->display(reinterpret_cast<float3*>(state.denoised_buffer.handle),
                pixels,targetWidth,targetHeight,exposure,state.params.physical_camera_aces,state.params.frame_time,
                1u,state.params.water.precipitation,w,h);
            dlss_output_buffer_o->unmap();
            state.dlssOutputActive=true;
        } else {
            state.denoiserDisplay->display(reinterpret_cast<float3*>(state.denoised_buffer.handle),
                result_buffer_data,w,h,exposure,state.params.physical_camera_aces,
                state.params.frame_time,up2x?2u:1u,state.params.water.precipitation,w,h);
            // Native RR writes this buffer on stream 0 after the ray fence.
            // Queue its pinned copy before the next pose's CLAS/GAS work.
            // finishHostReadback still waits for the complete display image.
            if(useDlss && interactive && hasMegaGeometry)
                queuedViewportReadback=output_buffer_o->enqueueHostReadback();
        }
    }
    // NGX may drain the context before inference. Submit the next pose after
    // that boundary, so it overlaps RR/display instead of delaying this image.
    if(deferMegaSurfaces && !finishMegaBeforeDenoise)defaultScene.prepareMegaSurfaces();
    const auto unmapStart=std::chrono::steady_clock::now();
    if(!queuedViewportReadback)output_buffer_o->unmap();
    if(profile)outputUnmapMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-unmapStart).count();
    double viewportReadbackMs=0;
    sutil::CUDAOutputBuffer<uchar4>::ReadbackWaitStats readbackStats{};
    if(queuedViewportReadback || (interactive && defaultScene.clusterAsset)) {
        zeno::cluster::TimelineRange readback("OptiX: display readback");
        const double readbackCpuStart=recordCamera?zeno::framecapture::threadMs():0.;
        const auto start=std::chrono::steady_clock::now();
        // Snapshot the completed frame once. getOptixImg() can then serve
        // the host pixels without another CUDA synchronization/readback.
        {
            state.viewport_pixels=queuedViewportReadback?output_buffer_o->finishHostReadback(recordCamera?&readbackStats:nullptr):output_buffer_o->getHostPointer();
        }
        state.viewport_width=output_buffer_o->width();
        state.viewport_height=output_buffer_o->height();
        viewportReadbackMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(recordCamera&&viewportReadbackMs>=60.)zeno::log_info(
            "OptiX recorded readback hitch: phase={}, wall={} ms, render-thread CPU={} ms",
            runtimeOptions.get2<int>("optix-test-phase",-1),viewportReadbackMs,zeno::framecapture::threadMs()-readbackCpuStart);
        if(recordCamera&&viewportReadbackMs>=60.&&readbackStats.queries)zeno::log_info(
            "OptiX readback query details: phase={}, queries={}, longest query={} ms, longest pause={} ms",
            runtimeOptions.get2<int>("optix-test-phase",-1),readbackStats.queries,readbackStats.maxQueryMs,readbackStats.maxPauseMs);
        if(recordCamera&&viewportReadbackMs>=60.&&std::getenv("ZENO_OPTIX_HITCH_RESOURCE_CHECKPOINTS"))
            zeno::getSession().userData().set2("optix-test-resource-checkpoint",std::string("readback-hitch-")+std::to_string(runtimeOptions.get2<int>("optix-test-phase",-1)));
    }
    if(profile) {
        // Output completion already fences tracing. Reuse timer events and
        // avoid an extra CPU wait or create/destroy pair in every frame.
        const auto waitStart=std::chrono::steady_clock::now();
        // Queued display DMA follows traceEnd on this same stream. Its
        // completed fence already covers the timer; another host sync can
        // additionally trim async allocator backing and skew diagnostics.
        if(!queuedViewportReadback)CUDA_CHECK(cudaEventSynchronize(traceEnd));
        CUDA_CHECK(cudaEventElapsedTime(&traceMs,traceBegin,traceEnd));
        traceWaitMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-waitStart).count();
    }
    if (state.params.click_dirty)
    {
        zeno::cluster::TimelineRange pickReadback("OptiX: pick readback");
        const auto pickStart=std::chrono::steady_clock::now();
        double pickCopyMs=0.;
        const auto copyPick=[&](void* destination,const void* source,size_t bytes) {
            const auto copyStart=std::chrono::steady_clock::now();
            if(queuedViewportPick) {
                // finishHostReadback fenced this earlier copy on the same
                // stream; consuming it needs no second driver round trip.
                const size_t offset=isPosClick?offsetof(PickInfo,pos):offsetof(PickInfo,meta);
                const auto* ready=reinterpret_cast<const char*>(state.viewport_pick.data())+offset;
                std::memcpy(destination,ready,bytes);
                if(std::getenv("ZENO_OPTIX_VERIFY_BATCH_PICK")) {
                    PickInfo reference{};
                    CUDA_CHECK(cudaMemcpy(&reference,source,bytes,cudaMemcpyDeviceToHost));
                    if(std::memcmp(&reference,ready,bytes))throw std::runtime_error("Batched pick readback differs from completed device result");
                    zeno::log_info("OptiX batched pick verified: phase={}, position={}, bytes={}",
                        runtimeOptions.get2<int>("optix-test-phase",-1),isPosClick,bytes);
                }
            } else if(asyncClusterPicking&&renderStream) {
                // Display completion already fenced this frame's ray writes.
                // Keep the small pick copy off the legacy default stream;
                // wait for this result only before invoking its CPU callback.
                CUDA_CHECK(cudaMemcpyAsync(destination,source,bytes,cudaMemcpyDeviceToHost,renderStream));
                const auto enqueued=std::chrono::steady_clock::now();
                CUDA_CHECK(cudaStreamSynchronize(renderStream));
                if(hostTimings) {
                    const auto finished=std::chrono::steady_clock::now();
                    if(std::chrono::duration<double,std::milli>(finished-copyStart).count()>=20.)
                        zeno::log_info("OptiX legacy pick copy detail: phase={}, enqueue={} ms, sync={} ms",
                            runtimeOptions.get2<int>("optix-test-phase",-1),
                            std::chrono::duration<double,std::milli>(enqueued-copyStart).count(),
                            std::chrono::duration<double,std::milli>(finished-enqueued).count());
                }
            } else CUDA_CHECK(cudaMemcpy(destination,source,bytes,cudaMemcpyDeviceToHost));
            if(hostTimings)pickCopyMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-copyStart).count();
        };
        if (isPosClick)
        {
            float3 click_result;
            auto ptr = (char*)state.params.pick_buffer + offsetof(PickInfo, pos);
            copyPick(&click_result,ptr,sizeof(float3));
            auto posWS = glm::vec3(click_result.x, click_result.y, click_result.z);
            clickPosCallback(posWS);
        } else {
            uint4 click_meta;
            auto ptr = (char*)state.params.pick_buffer + offsetof(PickInfo, meta);
            copyPick(&click_meta,ptr,sizeof(uint4));

            auto ids = glm::uvec4(click_meta.x, click_meta.y, click_meta.z, click_meta.w);
            if (ids != glm::uvec4())
            {
                uint64_t obj_id = *reinterpret_cast<uint64_t*>(&ids);
                if (defaultScene.gas_to_obj_id.count(obj_id)) {
                    auto name = defaultScene.gas_to_obj_id.at(obj_id);
                    auto mat_name = std::string();
                    if (defaultScene.dc_index_to_mat.count(ids[2])) {
                        mat_name = defaultScene.dc_index_to_mat[ids[2]];
                    }
                    clickIdCallback(std::tuple<std::string, std::string, uint32_t>(name, mat_name, ids[3]));
                }
            }
        }
        state.params.click_dirty = false;
        if(hostTimings) {
            const auto pickMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-pickStart).count();
            if(pickMs>=20.)zeno::log_info("OptiX recorded picking hitch: phase={}, total={} ms, copy={} ms, callback={} ms",
                runtimeOptions.get2<int>("optix-test-phase",-1),pickMs,pickCopyMs,std::max(0.,pickMs-pickCopyMs));
            if(pickMs>=20.&&std::getenv("ZENO_OPTIX_HITCH_RESOURCE_CHECKPOINTS"))
                zeno::getSession().userData().set2("optix-test-resource-checkpoint",std::string("pick-hitch-")+std::to_string(runtimeOptions.get2<int>("optix-test-phase",-1)));
        }
    }

    timer.tock();
    state.params.frame_time = timer.elapsed();
    if(queryTiming&&interactive) {
        if(!queryTimingRecorder)queryTimingRecorder=std::make_unique<zeno::framecapture::Recorder>(
            std::filesystem::u8path(queryTimingDirectory),"query-span",
            "phase,gpu_span_ms,launch_ms,readback_ms,setup_ms,geometry_wait_ms,event_wait_ms,picking",true);
        queryTimingRecorder->record(queryTimingStart,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-renderStart).count(),{
            double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(traceMs),launchCallMs,viewportReadbackMs,setupMs,
            clusterStats.submissionWaitMs+clusterSubmitWaitMs,traceWaitMs,double(pickingForFrame)});
    }
    const auto textureAdvanceStart=std::chrono::steady_clock::now();
    if(materials && interactive) {
        materials->frameComplete(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-renderStart).count(),
            clusterStats.planningPending,std::max(uint64_t(128)<<20,clusterStats.gasBytes/4));
        if(hostTimings) {
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-textureAdvanceStart).count();
            if(ms>=20.)zeno::log_info("OptiX recorded texture advance hitch: phase={}, wall={} ms",runtimeOptions.get2<int>("optix-test-phase",-1),ms);
        }
    }
    if(profile)textureAdvanceMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-textureAdvanceStart).count();
    // Integration capture: read the existing linear accumulation without an
    // extra render, a display transform, or a change of history policy.
    if (runtimeOptions.has("optix-test-linear-output")) {
        const auto path = runtimeOptions.get2<std::string>("optix-test-linear-output");
        const auto writeCheckpoint = [&](const char* component,const std::string& filename) {
            const auto pixels=optixgetimg_extra2(component,state.params.width,state.params.height);
            std::ofstream output(filename,std::ios::binary);
            output << "PF\n" << state.params.width << ' ' << state.params.height << "\n-1.0\n";
            output.write(reinterpret_cast<const char*>(pixels.data()),pixels.size()*sizeof(float));
            if (!output) throw std::runtime_error("Cannot write linear integration checkpoint: "+filename);
        };
        writeCheckpoint("color",path);
        if(interactive && state.params.cluster_materials.textureHistory) {
            std::vector<unsigned int> history(size_t(state.params.width)*state.params.height);
            CUDA_CHECK(cudaMemcpy(history.data(),state.params.cluster_materials.textureHistory,history.size()*sizeof(unsigned int),cudaMemcpyDeviceToHost));
            size_t missing=0,recovering=0;
            for(const auto pixel:history){missing+=(pixel>>24)==64;recovering+=(pixel>>24)!=0;}
            zeno::log_info("[texture checkpoint] primaryMissing={}, recovering={}, pixels={}",missing,recovering,history.size());
        }
        if (enable_output_aov) writeCheckpoint("mask",path+".mask.pfm");
        zeno::getSession().userData().erase("optix-test-linear-output");
    }
    if (runtimeOptions.has("optix-test-resource-checkpoint")) {
        size_t freeBytes{}, totalBytes{};
        CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        zeno::log_info("[viewport resources] label={}, gpuUsed={}, gpuTotal={}",
            runtimeOptions.get2<std::string>("optix-test-resource-checkpoint"), totalBytes-freeBytes, totalBytes);
        zeno::getSession().userData().erase("optix-test-resource-checkpoint");
    }
    if(recordCamera) {
        if(launchCallMs>=60.)zeno::log_info("OptiX recorded launch hitch: wall={} ms, render-thread CPU={} ms",launchCallMs,launchThreadMs);
        if(materialBeginMs>=20. || uploadParamsMs>=20. || streamFenceMs>=20. || displaySubmitMs>=20.)
            zeno::log_info("OptiX recorded submission hitch: phase={}, material={} ms, params={} ms, fences={} ms, display={} ms",
                runtimeOptions.get2<int>("optix-test-phase",-1),materialBeginMs,uploadParamsMs,streamFenceMs,displaySubmitMs);
        // CPU counters only: no loader-wide statistics scan or CUDA query.
        zeno::cluster::MaterialQueueStats q{};
        {
            const auto start=std::chrono::steady_clock::now();
            if(materials)q=materials->queueStats();
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(ms>=20.)zeno::log_info("OptiX recorded queue stats hitch: phase={}, wall={} ms",runtimeOptions.get2<int>("optix-test-phase",-1),ms);
        }
        cameraFrame[cr::texture_ticket_slots]=q.ticketSlots;cameraFrame[cr::texture_batches]=q.batches;
        cameraFrame[cr::texture_cpu_tasks]=q.cpuTasks;cameraFrame[cr::texture_uploads]=q.uploads;
        cameraFrame[cr::texture_prepared]=q.prepared;cameraFrame[cr::texture_feedback_contexts]=q.feedbackContexts;
        cameraFrame[cr::texture_callbacks_queued]=q.callbacksQueued;cameraFrame[cr::texture_callbacks_active]=q.callbacksActive;
        cameraFrame[cr::texture_oldest_batch_ms]=q.oldestBatchMs;cameraFrame[cr::texture_oldest_callback_ms]=q.oldestCallbackMs;
        cameraFrame[cr::renderer_ms]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-renderStart).count();
        cameraFrame[cr::geometry_ms]=clusterSetupMs;cameraFrame[cr::setup_ms]=setupMs;
        cameraFrame[cr::launch_ms]=launchCallMs;cameraFrame[cr::request_ms]=requestCpuMs;cameraFrame[cr::readback_ms]=viewportReadbackMs;
        cameraFrame[cr::geometry_wait_ms]=clusterStats.submissionWaitMs+clusterSubmitWaitMs;
        cr::publishRender(cameraFrame);
    }
    if(capture) {
        unsigned int capturedSharcPass=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        capturedSharcPass=state.params.sharc.pass;
#endif
        static thread_local zeno::framecapture::Recorder recorder("renderer",
            "thread_ms,phase,moving,width,height,setup_ms,cluster_ms,root_ms,material_ms,map_ms,submit_ms,launch_wall_ms,launch_thread_ms,params_ms,fences_ms,request_ms,readback_ms,gpu_span_ms,texture_advance_ms,geometry_loads,geometry_evictions,geometry_pending,geometry_version,geometry_frozen,textures_frozen,allowed,pending,ready_tiles,ready_samplers,mip_loads,source_bytes,read_ms,decode_ms,decoded_bytes,delivered_bytes,host_bytes,host_hits,host_misses,host_reloads,primary_pixels,primary_missing,geometry_wait_ms,background_wait_ms,geometry_gpu_ms,picking,async_rays,events_created,events_reused,events_cached,retained_pages,prefetch_issued,prefetch_useful,prefetch_unused,resident_pages,prefetch_candidates,primary_missing_pages,active_resident_pages,prefetch_late,sharc_requested,sharc_pass,sharc_clears,texture_evictions,texture_evict_ms,texture_evict_max_ms");
        if(materials)materials->missed(false);
        const auto t=materials?materials->stats(false):zeno::cluster::MaterialStats{};
        const auto g=defaultScene.clusterAsset?defaultScene.clusterAsset->stats():zeno::cluster::RuntimeStats{};
        recorder.record(captureStart,zeno::framecapture::nowMs()-captureStart,{
            zeno::framecapture::threadMs()-captureThreadStart,double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(viewMoving),
            double(state.params.width),double(state.params.height),setupMs,clusterSetupMs,rootSetupMs,materialSetupMs,mapSetupMs,
            submitCpuMs,launchCallMs,launchThreadMs,uploadParamsMs,streamFenceMs,requestCpuMs,viewportReadbackMs,double(traceMs),textureAdvanceMs,
            double(g.loads),double(g.evictions),double(g.pendingGroups),double(g.sceneVersion),double(runtimeOptions.get2<bool>("optix-test-freeze-geometry",false)),
            double(runtimeOptions.get2<bool>("optix-test-freeze-textures",false)),double(t.requestsAllowed),double(t.pendingRequests),double(t.readyTileMappings),double(t.readySamplerMappings),
            double(t.mipLoads),double(t.sourceBytes),t.sourceReadMs,t.decodeMs,double(t.decodedBytes),double(t.deliveredBytes),double(t.hostMipBytes),
            double(t.cacheHits),double(t.cacheMisses),double(t.cacheReloads),double(t.primaryPixels),double(t.primaryMissingPixels),
            g.submissionWaitMs+clusterSubmitWaitMs,g.backgroundSubmissionWaitMs,g.gpuSceneMs,double(pickingForFrame),double(renderStream!=nullptr),
            double(t.uploadEventsCreated),double(t.uploadEventsReused),double(t.uploadEventsCached),double(t.retainedPages),double(t.prefetchIssued),
            double(t.prefetchUseful),double(t.prefetchUnused),double(t.residentPages),double(t.prefetchCandidates),double(t.primaryMissingPages),
            double(t.activeResidentPages),double(t.prefetchLate),double(runtimeOptions.get2<bool>("optix-sharc",true)),double(capturedSharcPass),
            double(state.sharc_clear_count),double(t.liveTextureEvictions),t.evictionSubmitMs,t.maxEvictionSubmitMs});
        static thread_local zeno::framecapture::Recorder optionsRecorder("render-options","phase,samples,simple_render,denoise,sharc_requested,sharc_pass,width,height");
        optionsRecorder.record(captureStart,zeno::framecapture::nowMs()-captureStart,
            {double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(samples),double(simpleRender),double(denoise),
             double(runtimeOptions.get2<bool>("optix-sharc",true)),double(capturedSharcPass),double(state.params.width),double(state.params.height)});
        static thread_local zeno::framecapture::Recorder hostRecorder("host-cache","phase,ram_tiles,total_bytes,peak_bytes,workspace_bytes,workspace_budget,tile_bytes,tile_budget,tile_hits,tile_misses,demand_fills,prefetched,prefetch_hits,neighbor_bytes,tile_evictions,neighbor_evictions,prefetch_skipped,shared_waits,space_waits,workspace_evictions,tile_retention_active");
        hostRecorder.record(captureStart,zeno::framecapture::nowMs()-captureStart,
            {double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(t.ramTiles),double(t.hostMipBytes),double(t.hostPeakBytes),
             double(t.hostWorkspace.bytes),double(t.hostWorkspaceBudget),double(t.hostTiles.bytes),double(t.hostTileBudget),
             double(t.hostTiles.hits),double(t.hostTiles.misses),double(t.hostTiles.demandFills),double(t.hostTiles.prefetched),
             double(t.hostTiles.prefetchHits),double(t.hostTiles.neighborBytes),double(t.hostTiles.evictions),double(t.hostTiles.prefetchEvictions),
             double(t.hostTiles.prefetchSkipped),double(t.hostWorkspace.sharedWaits),double(t.hostWorkspace.spaceWaits),double(t.hostWorkspace.evictions),
             double(t.hostTileRetentionActive)});
        const auto queues=materials?materials->queueStats():zeno::cluster::MaterialQueueStats{};
        static thread_local zeno::framecapture::Recorder queueRecorder("texture-queues","phase,batches,unknown_batches,cpu_tasks,uploads,prepared,feedback_contexts,callbacks_queued,callbacks_active,callbacks_peak,callbacks_completed,oldest_batch_ms,oldest_callback_ms,active_callback_ms,admission_limit,admission_pending,admission_unknown,admission_allowed,ticket_slots,completed_tickets");
        queueRecorder.record(captureStart,zeno::framecapture::nowMs()-captureStart,
            {double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(queues.batches),double(queues.unknownBatches),
             double(queues.cpuTasks),double(queues.uploads),double(queues.prepared),double(queues.feedbackContexts),
             double(queues.callbacksQueued),double(queues.callbacksActive),double(queues.callbacksPeak),double(queues.callbacksCompleted),
             queues.oldestBatchMs,queues.oldestCallbackMs,queues.activeCallbackMs,double(queues.admissionLimit),
             double(queues.admissionPending),double(queues.admissionUnknown),double(queues.admissionAllowed),
             double(queues.ticketSlots),double(queues.completedTickets)});
        // Read the published snapshot, never the preparation worker's pools.
        // This separates resident storage/AS churn from a growing job queue
        // without adding CUDA queries or synchronization to the capture.
        static thread_local zeno::framecapture::Recorder geometryRecorder("geometry-runtime",
            "phase,resident_groups,pending_groups,geometry_bytes,geometry_reserved,clas_bytes,clas_reserved,gas_bytes,gas_reserved,gas_compactions,rebuilt_gases,reused_gases,deferred_updates,allocation_calls,free_calls,sync_calls,sync_ms,host_task_ms,background_prepare_ms,scene_latency_ms,settled,host_geometry_bytes,host_geometry_peak,host_geometry_hits,host_geometry_misses,host_geometry_evictions,host_geometry_restored_bytes,host_geometry_restore_ms,host_geometry_store_ms");
        geometryRecorder.record(captureStart,zeno::framecapture::nowMs()-captureStart,{
            double(runtimeOptions.get2<int>("optix-test-phase",-1)),double(g.residentGroups),double(g.pendingGroups),
            double(g.geometryBytes),double(g.geometryReservedBytes),double(g.clasBytes),double(g.clasReservedBytes),
            double(g.gasBytes),double(g.gasReservedBytes),double(g.gasCompactions),double(g.rebuiltGases),double(g.reusedGases),
            double(g.deferredUpdates),double(g.allocationCalls),double(g.freeCalls),double(g.syncCalls),g.syncMs,
            g.hostTaskMs,g.backgroundPrepareMs,g.sceneLatencyMs,double(g.settled),double(g.hostGeometryBytes),
            double(g.hostGeometryPeak),double(g.hostGeometryHits),double(g.hostGeometryMisses),double(g.hostGeometryEvictions),
            double(g.hostGeometryRestoredBytes),g.hostGeometryRestoreMs,g.hostGeometryStoreMs});
    }
    if (verbose) {
        const double totalMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-renderStart).count();
        if(interactive && defaultScene.clusterAsset)
            zeno::log_info("OptiX viewport snapshot: readback={} ms",viewportReadbackMs);
        zeno::log_info("OptiX render: {} samples, {}x{}, setup={} ms, GPU={} ms ({} ms/sample), total={} ms, debugView={}, subframe={}, historySamples={}",
                       samples,state.params.width,state.params.height,setupMs,traceMs,traceMs/std::max(samples,1),totalMs,
                       debugView,state.params.subframe_index,state.params.history_samples);
        if(setupMs>10.)zeno::log_info("OptiX setup hitch: camera={} ms, cluster={} ms, root={} ms, materials={} ms, state={} ms, map={} ms, denoiser={} ms, event={} ms",
            cameraSetupMs,clusterSetupMs,rootSetupMs,materialSetupMs,stateSetupMs,mapSetupMs,denoiserSetupMs,eventSetupMs);
        if(submitCpuMs>10.)zeno::log_info("OptiX submit hitch: material begin={} ms, parameters={} ms, launch={} ms, stream fence={} ms, events={} ms, display submit={} ms",
            materialBeginMs,uploadParamsMs,launchCallMs,streamFenceMs,traceEventMs,displaySubmitMs);
        zeno::log_info("OptiX host stages: submit={} ms, texture requests={} ms, trace wait={} ms, output unmap={} ms, readback={} ms, texture advance={} ms",
                       submitCpuMs,requestCpuMs,traceWaitMs,outputUnmapMs,viewportReadbackMs,textureAdvanceMs);
        if (defaultScene.clusterAsset)
            zeno::log_info("CLAS history: sceneChanged={}, cutChanged={}, sceneVersion={}, cutVersion={}, keep={}, bounded={}, sampleStart={}, historyStart={}, historySamples={}, recovery={}, settled={}, sharcClears={}",
                clusterChanged,cutChanged,clusterStats.sceneVersion,clusterStats.cutVersion,keepHistory,boundedThisRender,
                sampleStart,historyStart,state.params.history_samples,state.cluster_history_recovery,clusterStats.settled,state.sharc_clear_count);
        if(defaultScene.clusterAsset){
            const auto s=defaultScene.clusterAsset->stats();
            zeno::log_info("CLAS update: {} ms, planning={} ms, loading={} ms, AS={} ms, settled={}, pending={}, plans={}, staticSkips={}, loads={}, evictions={}, GAS builds={}, IAS builds={}",
                s.updateMs,s.planningMs,s.loadingMs,s.accelerationMs,s.settled,s.pendingGroups,s.plans,s.staticSkips,s.loads,s.evictions,s.gasBuilds,s.iasBuilds);
            zeno::log_info("CLAS GPU: LOD={} ms, CLAS={} ms, GAS={} ms, IAS={} ms, scene={} ms, upload={} ms; host staging={} ms, background prepare={} ms, background IO={} ms, version={}",
                s.gpuLodMs,s.gpuClasMs,s.gpuGasMs,s.gpuIasMs,s.gpuSceneMs,s.gpuUploadMs,s.hostStreamingMs,s.backgroundPrepareMs,s.pageReadMs,s.sceneVersion);
            zeno::log_info("CLAS residency: AS pool={} bytes, reserved={} bytes, new GAS={}, reused GAS={}, ready latency={} ms, preparation pending={}",
                s.gasBytes,s.gasReservedBytes,s.rebuiltGases,s.reusedGases,s.sceneLatencyMs,s.planningPending);
            zeno::log_info("CLAS memory: geometry used={} reserved={}, CLAS used={} reserved={}, GAS used={} reserved={} bytes",
                s.geometryBytes,s.geometryReservedBytes,s.clasBytes,s.clasReservedBytes,s.gasBytes,s.gasReservedBytes);
            zeno::log_info("CLAS scheduling: render submission wait={} ms, background submission wait={} ms, render event wait={} ms",
                s.submissionWaitMs+clusterSubmitWaitMs,s.backgroundSubmissionWaitMs,s.syncMs);
            zeno::log_info("CLAS completed task: active host work={} ms",s.hostTaskMs);
        }
        if(materials) {
            const auto s=materials->stats(!interactive);
            if(!interactive)
                zeno::log_info("CLAS textures: settled={}, textures={}, virtual={} bytes, GPU={} bytes, transferred={} bytes, tiles={}, evictions={}, host mip={} bytes, host peak={} bytes",
                    materials->settled(),s.textures,s.virtualBytes,s.deviceBytes,s.transferredBytes,s.tilesRead,s.evictions,s.hostMipBytes,s.hostPeakBytes);
            else
                zeno::log_info("CLAS texture preview: settled={}, host mip={} bytes, host peak={} bytes",materials->settled(),s.hostMipBytes,s.hostPeakBytes);
            zeno::log_info("CLAS texture CPU: prepare={} ms, request={} ms, statistics={} ms; cumulative mip loads={}, source={} bytes, read={} ms, decode={} ms; admitted={}, pending={}",
                s.prepareMs,s.requestMs,s.statisticsMs,s.mipLoads,s.sourceBytes,s.sourceReadMs,s.decodeMs,s.requestsAllowed,s.pendingRequests);
            zeno::log_info("CLAS texture cache: tiles={}, bytes={}, fallbackTiles={}, errors={}",s.cacheTileLoads,s.cacheTileBytes,s.cacheFallbackTiles,s.cacheTileErrors);
            zeno::log_info("CLAS texture pipeline: queued={} ({} bytes), inFlight={}, prepared={}, submitted={} ({} bytes), cumulative submit={} ms, max job={} ms, mean ready-to-submit={} ms",s.preparedQueued,s.preparedBytes,s.uploadsInFlight,s.preparedTiles,s.submittedTiles,s.submittedBytes,s.submitCpuMs,s.maxSubmitCpuMs,s.readyToSubmitMs);
            zeno::log_info("CLAS texture upload stream: cumulative span={} ms, max job span={} ms",s.uploadGpuMs,s.maxUploadGpuMs);
            zeno::log_info("CLAS texture ready: tiles={}, samplers={}",s.readyTileMappings,s.readySamplerMappings);
        }
    }

#ifdef OPTIX_BASE_GL
    displaySubframe( state.dlssOutputActive ? *dlss_output_buffer_o : *output_buffer_o, *gl_display_o, state, fbo );
#endif
    if (ud.has("optix_image_path")) {
        auto path = ud.get2<std::string>("optix_image_path");
        auto p = (*output_buffer_o).getHostPointer();
        auto w = (*output_buffer_o).width();
        auto h = (*output_buffer_o).height();
        stbi_flip_vertically_on_write(true);

        bool enable_output_exr = zeno::getSession().userData().get2<bool>("output_exr", true);
        bool enable_output_mask = zeno::getSession().userData().get2<bool>("output_mask", false);
        auto exr_path = path.substr(0, path.size() - 4) + ".exr";
        if (enable_output_mask) {
            auto mask_path = path.substr(0, path.size() - 4);
            save_png_data(mask_path + "_mask.png", w, h,  optixgetimg_extra2("mask", w, h).data());
        }
        if (enable_output_exr) {
            zeno::create_directories_when_write_file(exr_path);
            if (enable_output_aov) {
                SaveMultiLayerEXR_half(
                        {
                                optixgetimg_extra3("color", w, h).data(),
                                optixgetimg_extra3("diffuse", w, h).data(),
                                optixgetimg_extra3("specular", w, h).data(),
                                optixgetimg_extra3("transmit", w, h).data(),
                                optixgetimg_extra3("background", w, h).data(),
                                optixgetimg_extra3("mask", w, h).data(),
                        },
                        w,
                        h,
                        {
                                "",
                                "diffuse.",
                                "specular.",
                                "transmit.",
                                "background.",
                                "mask.",
                        },
                        exr_path.c_str()
                );

            }
            else {
                save_exr((float3 *)optixgetimg_extra2("color", w, h).data(), w, h, exr_path);
            }
        }
        else {
            std::string jpg_native_path = zeno::create_directories_when_write_file(path);
            if (denoise) {
                const auto& float_data = state.denoiser.getResult(0);
                int output_w = up2x ? 2 * w: w;
                int output_h = up2x ? 2 * h: h;
                std::vector<uint8_t> u8_data(output_w * output_h * 3);
                for (auto i = 0; i < u8_data.size(); i++) {
                    u8_data[i] = int(glm::clamp(pow(float_data[i], 1.0f/2.2f) * 255.0f, 0.0f, 255.0f));
                }
                stbi_write_jpg(jpg_native_path.c_str(), output_w, output_h, 3, u8_data.data(), 100);
            }
            else {
                stbi_write_jpg(jpg_native_path.c_str(), w, h, 4, p, 100);
            }
            if (enable_output_aov) {
                path = path.substr(0, path.size() - 4);
                save_png_color(path + ".aov.diffuse.png",   w, h,  optixgetimg_extra2("diffuse", w, h).data());
                save_png_color(path + ".aov.specular.png",  w, h,  optixgetimg_extra2("specular", w, h).data());
                save_png_color(path + ".aov.transmit.png",  w, h,  optixgetimg_extra2("transmit", w, h).data());
                save_png_data(path + ".aov.background.png", w, h,  optixgetimg_extra2("background", w, h).data());
                save_png_data(path + ".aov.mask.png",       w, h,  optixgetimg_extra2("mask", w, h).data());
            }
        }
        zeno::log_info("optix: saving screenshot {}x{} to {}", w, h, path);
        ud.erase("optix_image_path");

        imageRendered = true;
    }
}

void *optixgetimg(int &w, int &h) {
    if(state.dlssOutputActive) {
        w=dlss_output_buffer_o->width();h=dlss_output_buffer_o->height();
        return dlss_output_buffer_o->getHostPointer();
    }
    w = output_buffer_o->width();
    h = output_buffer_o->height();
    if(state.viewport_pixels && w==state.viewport_width && h==state.viewport_height)
        return state.viewport_pixels;
    return output_buffer_o->getHostPointer();
}

//void optixsaveimg(const char *outfile) {
    //sutil::ImageBuffer buffer;
    //buffer.data         = output_buffer_o->getHostPointer();
    //buffer.width        = output_buffer_o->width();
    //buffer.height       = output_buffer_o->height();
    //buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;

    //sutil::saveImage( outfile, buffer, false );
//}

void optixCleanup() {

    queryTimingRecorder.reset();
    CUDA_SYNC_CHECK();
    state.viewport_pixels=nullptr;
    state.cluster_view_upload={};
    state.render_resources_ready={};state.render_complete={};
    decltype(state.cluster_view_host){}.swap(state.cluster_view_host);
    state.cluster_view_transform.reset();state.cluster_view_handle=0;
    if(state.frame_trace_begin){CUDA_CHECK(cudaEventDestroy(state.frame_trace_begin));state.frame_trace_begin=nullptr;}
    if(state.frame_trace_end){CUDA_CHECK(cudaEventDestroy(state.frame_trace_end));state.frame_trace_end=nullptr;}
    state.lightSelectionDirty = true;
    OptixUtil::pipeline.reset();
    OptixUtil::pipelineMark = {};

    state.dlights = {};
    state.params.dlights_ptr = 0u;

    state.plights = {};
    state.params.plights_ptr = 0u;

    defaultScene.lightsWrapper.reset();
    state.finite_lights_ptr.reset();
    
    state.params.sky_strength = 1.0f;

    std::vector<OptixUtil::TexKey> keys;

    for (auto& [k, _] : OptixUtil::tex_lut) {
        if (k.path != OptixUtil::default_sky_tex) {
            keys.push_back(k);
        }
    }

    for (auto& k : keys) {
        OptixUtil::removeTexture(k);
    }
   
    OptixUtil::sky_tex = OptixUtil::default_sky_tex;

    for (auto const& [key, val] : defaultScene._vdb_grids_cached) {
        cleanupVolume(*val);
    }
    
    defaultScene = {};
    OptixUtil::g_ies.clear();

    globalShaderBufferGroup.reset();

    using namespace OptixUtil;

}

void optixDestroy() {
    using namespace OptixUtil;
    discardPendingSurfacePrograms();
    try {
        CUDA_SYNC_CHECK();
    }
    catch (std::exception const& e) {
        std::cerr << "OptixCleanupSyncError: " << e.what() << std::endl;
    }
    catch (...) {
        std::cerr << "OptixCleanupSyncError: unknown exception" << std::endl;
    }

    try {
        if (!state.denoiser.empty()) state.denoiser.reset();
        state.params.pathSampling={};
        state.dlss.reset();
        state.denoiserDisplay.reset();
        dlss_output_buffer_o.reset(); state.dlssOutputActive=false;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
        // SHARC owns CUDA allocations and a CUDA module in the primary
        // context; release them before OptixUtil destroys that context.
        state.sharc.reset();
#endif
        state.viewport_pick_ready=CudaUploadFence{};
        state.pathSamplingResources.reset();state.params.pathSampling={};
        decltype(state.viewport_pick){}.swap(state.viewport_pick);
        defaultScene.megaSurfaces.reset();defaultScene.megaSurfaceSettings.clear();defaultScene.megaSurfaceNames.clear();defaultScene.megaSurfaceMaterials.clear();defaultScene.megaSurfacePlacements.clear();defaultScene.megaSurfaceUnloadPending.clear();
        defaultScene.precipitation.clear();defaultScene.weatherFields.clear();defaultScene.weatherUnloadPending.clear();
        defaultScene.water.reset();defaultScene.waterSettings.clear();defaultScene.waterMaterialNames.clear();defaultScene.waterUnloadPending.clear();
        defaultScene.waterObjectNames.clear();defaultScene.waterPlacements.clear();defaultScene.waterVisible=false;
        defaultScene.clusterPlacements.clear();defaultScene.clusterObjectName.clear();defaultScene.clearScenePublications();
        defaultScene.placementsDirty=true;defaultScene.streamPlacementsChanged=false;
        defaultScene.clusterMaterials.reset();defaultScene.clusterAsset.reset();
        optixCleanup();

        // Program groups must be released before the modules they reference.
        rtMaterialShaders.clear();
        clearShaderCoreLUT();
        output_buffer_o.reset();
        state.stream.reset();
        OptixUtil::resetAll();
    }
    catch (std::exception const& e) {
        std::cout << "OptixCleanupError: " << e.what() << std::endl;
    }
    catch (...) {
        std::cout << "OptixCleanupError: unknown exception" << std::endl;
    }

    cluster_texture_module.handle=0;
    cluster_texture_library_group.handle=0;
    context                  .handle=0;
    pipeline                 .handle=0;
    raygen_module            .handle=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    sharc_update_raygen_module.handle=0;
#endif
    sphere_ism               .handle=0;
    raygen_prog_group        .handle=0;
#if defined(ZENO_WITH_SHARC) && ZENO_WITH_SHARC
    sharc_update_raygen_prog_group.handle=0;
#endif
    radiance_miss_group      .handle=0;
    occlusion_miss_group     .handle=0;

    try {
        state = {};
        pipelineMark = {};
    }
    catch (std::exception const& e) {
        std::cerr << "OptixCleanupFinalizerError: " << e.what() << std::endl;
    }
    catch (...) {
        std::cerr << "OptixCleanupFinalizerError: unknown exception" << std::endl;
    }
}

#if 0
        if( outfile.empty() )
        {
            //GLFWwindow* window = sutil::initUI( "optixPathTracer", state.params.width, state.params.height );
            //glfwSetMouseButtonCallback( window, mouseButtonCallback );
            //glfwSetCursorPosCallback( window, cursorPosCallback );
            //glfwSetWindowSizeCallback( window, windowSizeCallback );
            //glfwSetWindowIconifyCallback( window, windowIconifyCallback );
            //glfwSetKeyCallback( window, keyCallback );
            //glfwSetScrollCallback( window, scrollCallback );
            //glfwSetWindowUserPointer( window, &state.params );

            //
            // Render loop
            //
            {

                //sutil::GLDisplay gl_display;

                std::chrono::duration<double> state_update_time( 0.0 );
                std::chrono::duration<double> render_time( 0.0 );
                std::chrono::duration<double> display_time( 0.0 );

                do
                {
                    auto t0 = std::chrono::steady_clock::now();
                    glfwPollEvents();

                    updateState( output_buffer, state.params );
                    auto t1 = std::chrono::steady_clock::now();
                    state_update_time += t1 - t0;
                    t0 = t1;

                    launchSubframe( output_buffer, state );
                    t1 = std::chrono::steady_clock::now();
                    render_time += t1 - t0;
                    t0 = t1;

                    displaySubframe( output_buffer, gl_display, window );
                    t1 = std::chrono::steady_clock::now();
                    display_time += t1 - t0;

                    sutil::displayStats( state_update_time, render_time, display_time );

                    glfwSwapBuffers( window );

                    advanceAccumulation(state.params);
                } while( !glfwWindowShouldClose( window ) );
                CUDA_SYNC_CHECK();
            }

            sutil::cleanupUI( window );
        }
        else
        {
            if( output_buffer_type == sutil::CUDAOutputBufferType::GL_INTEROP )
            {
                sutil::initGLFW();  // For GL context
                sutil::initGL();
            }

            sutil::CUDAOutputBuffer<uchar4> output_buffer(
                    output_buffer_type,
                    state.params.width,
                    state.params.height
                    );

            handleCameraUpdate( state.params );
            handleResize( output_buffer, state.params );
            launchSubframe( output_buffer, state );

            sutil::ImageBuffer buffer;
            buffer.data         = output_buffer.getHostPointer();
            buffer.width        = output_buffer.width();
            buffer.height       = output_buffer.height();
            buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;

            sutil::saveImage( outfile.c_str(), buffer, false );

            if( output_buffer_type == sutil::CUDAOutputBufferType::GL_INTEROP )
            {
                glfwTerminate();
            }
        }

#endif
}
