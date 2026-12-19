#include "DlssDenoiser.h"
#include "DlssCameraMatrices.h"
#include "DenoiserDisplay.h"
#include "DenoiserGuides.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#ifdef ZENO_WITH_DLSS
#include <sutil/Exception.h>
#include <nvsdk_ngx_helpers_dlssd_cuda.h>
#endif

namespace xinxinoptix
{
#ifdef ZENO_WITH_DLSS
namespace
{
void ngxCheck(NVSDK_NGX_Result result, const char *operation)
{
    if (NVSDK_NGX_FAILED(result))
    {
        std::ostringstream message;
        message << operation << " failed (NGX 0x" << std::hex << unsigned(result) << ")";
        throw std::runtime_error(message.str());
    }
}
constexpr const char *projectId = "62a4eb32-d493-4bf1-a1c7-6f0f4dda9a93";
void NVSDK_CONV ngxLog(const char *message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature)
{
    const char *diagnostic = std::getenv("ZENO_DLSS_DIAGNOSTICS");
    if (!diagnostic || diagnostic[0] != '1') return;
    static std::mutex logMutex;
    std::lock_guard<std::mutex> lock(logMutex);
    std::clog << "NGX: " << message << '\n';
}
struct NgxRuntime
{
    std::mutex mutex;
    unsigned users = 0;
    std::map<int, NVSDK_NGX_FeatureRequirement> requirements;
    NVSDK_NGX_FeatureCommonInfo info = {};
    std::wstring cache;
    void acquire(int device)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cache.empty()) {
            auto path = std::filesystem::temp_directory_path() / "Zeno" / "NGX";
            std::filesystem::create_directories(path);
            cache = path.wstring();
            info.LoggingInfo.LoggingCallback = ngxLog;
            info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
            info.LoggingInfo.DisableOtherLoggingSinks = true;
        }
        // Discovery is supported before initialization. Reject unsupported
        // devices without entering the global NGX lifetime.
        if (!requirements.count(device)) {
            NVSDK_NGX_FeatureDiscoveryInfo discovery = {};
            discovery.SDKVersion = NVSDK_NGX_Version_API;
            discovery.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
            discovery.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
            discovery.Identifier.v.ProjectDesc = {projectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "Zeno"};
            discovery.ApplicationDataPath = cache.c_str();
            discovery.FeatureInfo = &info;
            NVSDK_NGX_FeatureRequirement requirement = {};
            ngxCheck(NVSDK_NGX_CUDA_GetFeatureRequirements(device, &discovery, &requirement),
                     "Query DLSS RR requirements");
            requirements.emplace(device, requirement);
        }
        if (requirements.at(device).FeatureSupported != NVSDK_NGX_FeatureSupportResult_Supported)
            throw std::runtime_error("DLSS RR hardware, driver or OS requirements are not met");
        if (!users)
            ngxCheck(NVSDK_NGX_CUDA_Init_with_ProjectID(projectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                "Zeno", cache.c_str(), &info), "Initialize NGX CUDA");
        ++users;
    }
    void release()
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (users && !--users) NVSDK_NGX_CUDA_Shutdown1(nullptr);
    }
};
NgxRuntime &ngxRuntime()
{
    // The renderer can outlive other static objects during process teardown.
    static auto *runtime = new NgxRuntime;
    return *runtime;
}
struct ContextScope
{
    bool pushed = false;
    explicit ContextScope(CUcontext owner)
    {
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS)
            throw std::runtime_error("Cannot query CUDA context for DLSS");
        if (owner && current != owner) {
            if (cuCtxPushCurrent(owner) != CUDA_SUCCESS)
                throw std::runtime_error("Cannot enter DLSS owner CUDA context");
            pushed = true;
        }
    }
    ~ContextScope() { if (pushed) { CUcontext ignored; cuCtxPopCurrent(&ignored); } }
};
struct Image
{
    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    cudaSurfaceObject_t surface = 0;
    void *staging = nullptr;
    size_t rowBytes = 0;
    Image() = default;
    Image(const Image &) = delete;
    ~Image() { clear(); }
    void clear()
    {
        if (texture)
            cudaDestroyTextureObject(texture);
        if (surface)
            cudaDestroySurfaceObject(surface);
        if (array)
            cudaFreeArray(array);
        if (staging)
            cudaFree(staging);
        texture = 0;
        surface = 0;
        array = nullptr;
        staging = nullptr;
    }
    template <class T> void allocate(unsigned w, unsigned h, bool input = true)
    {
        clear();
        rowBytes = size_t(w) * sizeof(T);
        auto format = cudaCreateChannelDesc<T>();
        if constexpr (std::is_same_v<T, ushort4> || std::is_same_v<T, ushort2>)
            format.f = cudaChannelFormatKindFloat; // FP16 bits, not integer texels
        CUDA_CHECK(cudaMallocArray(&array, &format, w, h, cudaArraySurfaceLoadStore));
        cudaResourceDesc resource = {};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaTextureDesc desc = {};
        desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeClamp;
        desc.filterMode = cudaFilterModePoint;
        desc.readMode = cudaReadModeElementType;
        CUDA_CHECK(cudaCreateTextureObject(&texture, &resource, &desc, nullptr));
        CUDA_CHECK(cudaCreateSurfaceObject(&surface, &resource));
        if (input)
            CUDA_CHECK(cudaMalloc(&staging, rowBytes * h));
    }
    void upload(unsigned h)
    {
        CUDA_CHECK(cudaMemcpy2DToArrayAsync(array, 0, 0, staging, rowBytes, rowBytes, h,
                                            cudaMemcpyDeviceToDevice, 0));
    }
};
float halton(unsigned i, unsigned base)
{
    float value = 0, f = 1;
    while (i)
    {
        f /= base;
        value += f * (i % base);
        i /= base;
    }
    return value;
}
float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
} // namespace
#endif
struct DlssDenoiser::Impl
{
#ifdef ZENO_WITH_DLSS
    bool initialized = false, reset = true, hasPrevious = false;
    NVSDK_NGX_Handle *feature = nullptr;
    NVSDK_NGX_Parameter *parameters = nullptr;
    unsigned width = 0, height = 0, outputWidth = 0, outputHeight = 0, frame = 0;
    unsigned preset = 5;
    bool reflectionMotion = false, materialGuides = true;
    CameraInfo previous = {};
    float2 jitter = {};
    Image color, diffuse, specular, normal, depth, motion, specularHitDistance, output;
    DlssGuideSurfaces *guideSurfaces = nullptr;
    SurfaceMotionHit* surfaceHits=nullptr;
    size_t surfaceHitBytes=0;
    CUcontext context = nullptr;
    std::unique_ptr<DenoiserDisplay> conversion = std::make_unique<DenoiserDisplay>();
    void checkContext() const
    {
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current || (context && current != context))
            throw std::runtime_error("DLSS used outside its owner CUDA context");
    }
    void releaseFeature()
    {
        // No allocation is released while NGX is using its surfaces.
        CUDA_CHECK(cudaStreamSynchronize(0));
        if (guideSurfaces) { CUDA_CHECK(cudaFree(guideSurfaces)); guideSurfaces = nullptr; }
        if(surfaceHits){CUDA_CHECK(cudaFree(surfaceHits));surfaceHits=nullptr;surfaceHitBytes=0;}
        if (feature)
            ngxCheck(NVSDK_NGX_CUDA_ReleaseFeature(feature), "Release DLSS RR");
        feature = nullptr;
        reset = true;
        hasPrevious = false;
    }
    ~Impl()
    {
        if (!initialized) return;
        const char *setting = std::getenv("ZENO_DLSS_DIAGNOSTICS");
        const bool diagnostic = setting && setting[0] == '1';
        const auto trace = [diagnostic](const char *step) {
            if (diagnostic) std::clog << "DLSS cleanup: " << step << '\n';
        };
        try {
            ContextScope scope(context);
            trace("synchronize");
            cudaStreamSynchronize(0);
            if (guideSurfaces) cudaFree(guideSurfaces);
            if(surfaceHits)cudaFree(surfaceHits);
            trace("release feature");
            if (feature) NVSDK_NGX_CUDA_ReleaseFeature(feature);
            trace("destroy parameters");
            if (parameters) NVSDK_NGX_CUDA_DestroyParameters(parameters);
            for (auto *image : {&color, &diffuse, &specular, &normal, &depth, &motion,
                               &specularHitDistance, &output}) image->clear();
            trace("unload conversion");
            conversion.reset();
            trace("release runtime");
            if (initialized) ngxRuntime().release();
            trace("complete");
        } catch (const std::exception &e) {
            std::clog << "DLSS cleanup: " << e.what() << '\n';
        }
    }
#endif
};
DlssDenoiser::DlssDenoiser() : impl(std::make_unique<Impl>()) {}
DlssDenoiser::~DlssDenoiser() = default;
bool DlssDenoiser::compiled()
{
#ifdef ZENO_WITH_DLSS
    return true;
#else
    return false;
#endif
}
bool DlssDenoiser::prepare(unsigned w, unsigned h, std::string &reason, unsigned requestedPreset,
                            unsigned outputWidth, unsigned outputHeight)
{
#ifdef ZENO_WITH_DLSS
    try
    {
        auto &s = *impl;
        outputWidth = outputWidth ? outputWidth : w;
        outputHeight = outputHeight ? outputHeight : h;
        if (outputWidth < 32 || outputHeight < 32 || !w || !h) {
            reason = "DLSS output dimensions must be at least 32 pixels";
            return false;
        }
        s.checkContext();
        if (!s.initialized) {
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            ngxRuntime().acquire(device);
            s.initialized = true;
            cuCtxGetCurrent(&s.context);
        }
        if (!s.parameters) {
            NVSDK_NGX_Parameter *capabilities = nullptr;
            ngxCheck(NVSDK_NGX_CUDA_GetCapabilityParameters(&capabilities), "Query NGX capabilities");
            int available = 0;
            capabilities->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &available);
            NVSDK_NGX_CUDA_DestroyParameters(capabilities);
            if (!available)
                throw std::runtime_error("DLSS Ray Reconstruction is unavailable on this GPU/driver");
            ngxCheck(NVSDK_NGX_CUDA_AllocateParameters(&s.parameters), "Allocate DLSS parameters");
        }
        // Process-level diagnostic override for the implemented RR models.
        auto preset = static_cast<NVSDK_NGX_RayReconstruction_Hint_Render_Preset>(requestedPreset);
        std::string presetName;
        if (const char *value = std::getenv("ZENO_DLSS_RR_PRESET"))
        {
            const std::string name(value);
            if (name == "D")
                preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D;
            else if (name == "E")
                preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E;
            else if (name == "F")
                preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;
            else if (name == "Default")
                preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
            else
                throw std::runtime_error("ZENO_DLSS_RR_PRESET must be D, E, F, or Default");
        }
        switch (preset)
        {
        case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default: presetName = "Default"; break;
        case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D: presetName = "D"; break;
        case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E: presetName = "E"; break;
        case NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F: presetName = "F"; break;
        default: throw std::runtime_error("Unsupported DLSS RR preset");
        }
        const char* reflectionSetting=std::getenv("ZENO_DLSS_REFLECTION_MOTION");
        const bool reflectionMotion=reflectionSetting && reflectionSetting[0]=='1';
        if (s.feature && s.reflectionMotion==reflectionMotion && s.width == w && s.height == h && s.outputWidth == outputWidth && s.outputHeight == outputHeight && s.preset == unsigned(preset))
            return true;
        s.releaseFeature();
        s.width = w;
        s.height = h;
        s.outputWidth = outputWidth;
        s.outputHeight = outputHeight;
        s.preset = unsigned(preset);
        s.reflectionMotion = reflectionMotion;
        s.color.allocate<float4>(w, h);
        s.diffuse.allocate<ushort4>(w, h, reflectionMotion);
        s.specular.allocate<ushort4>(w, h, reflectionMotion);
        s.normal.allocate<ushort4>(w, h, false);
        if (!reflectionMotion) {
            const DlssGuideSurfaces handles{s.diffuse.surface, s.specular.surface, s.normal.surface};
            CUDA_CHECK(cudaMalloc(&s.guideSurfaces, sizeof(handles)));
            CUDA_CHECK(cudaMemcpy(s.guideSurfaces, &handles, sizeof(handles), cudaMemcpyHostToDevice));
        }
        s.depth.allocate<float>(w, h);
        s.motion.allocate<float2>(w, h);
        if (reflectionMotion)
            s.specularHitDistance.allocate<ushort2>(w, h);
        else
            s.specularHitDistance.allocate<float>(w, h);
        s.output.allocate<float4>(outputWidth, outputHeight, false);
        NVSDK_NGX_CUDA_DLSSD_Create_Params create = {};
        auto &f = create.Feature;
        f.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        f.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        f.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
        f.InWidth = w; f.InTargetWidth = outputWidth;
        f.InHeight = h; f.InTargetHeight = outputHeight;
        const float ratio=std::fmax(float(outputWidth)/w,float(outputHeight)/h);
        f.InPerfQualityValue = ratio<=1.f ? NVSDK_NGX_PerfQuality_Value_DLAA :
            ratio<=1.5f ? NVSDK_NGX_PerfQuality_Value_MaxQuality :
            ratio<=1.8f ? NVSDK_NGX_PerfQuality_Value_Balanced :
            ratio<=2.2f ? NVSDK_NGX_PerfQuality_Value_MaxPerf : NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        f.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
        CUcontext context = nullptr;
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
            throw std::runtime_error("No current CUDA context for DLSS");
        create.InCUContext = context;
        create.InCUStream = nullptr;
        for(const char* key:{NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance})
            s.parameters->Set(key,static_cast<unsigned>(preset));
        s.parameters->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
        ngxCheck(NGX_CUDA_CREATE_DLSSD_EXT(&s.feature, s.parameters, &create), "Create DLSS RR (DLAA)");
        std::clog << "DLSS RR created: " << w << 'x' << h << " -> " << outputWidth << 'x' << outputHeight << " (preset " << presetName << ", CUDA)\n";
        return true;
    }
    catch (const std::exception &e)
    {
        reason = e.what();
        return false;
    }
#else
    reason = "This build has no DLSS support (configure with ZENO_ENABLE_DLSS=ON)";
    return false;
#endif
}
void DlssDenoiser::suspend()
{
#ifdef ZENO_WITH_DLSS
    auto &s = *impl;
    if (!s.feature && !s.color.array)
        return;
    ContextScope scope(s.context);
    s.releaseFeature();
    for (auto *image : {&s.color, &s.diffuse, &s.specular, &s.normal, &s.depth, &s.motion,
                        &s.specularHitDistance, &s.output})
        image->clear();
    s.width = s.height = 0;
#endif
}
void DlssDenoiser::invalidate()
{
#ifdef ZENO_WITH_DLSS
    impl->reset = true;
#endif
}
bool DlssDenoiser::reflectionMotionEnabled() const
{
#ifdef ZENO_WITH_DLSS
    return impl->reflectionMotion;
#else
    return false;
#endif
}

void DlssDenoiser::beginFrame(const CameraInfo &c, bool reset, DlssLaunchParameters &launch,
                              CameraInfo &previous,bool proceduralMotion, bool progressiveJitter, bool waterMotion)
{
#ifdef ZENO_WITH_DLSS
    auto &s = *impl;
    const char *guides = std::getenv("ZENO_DLSS_MATERIAL_GUIDES");
    const bool materialGuides = !guides || guides[0] != '0';
    reset |= materialGuides != s.materialGuides;
    s.materialGuides = materialGuides;
    if (s.hasPrevious)
    {
        const auto &p = s.previous;
        // Translation is covered by reprojection. Lens focus distance does
        // not measure scene scale and cannot distinguish travel from a cut.
        reset |= c.width != p.width || c.height != p.height || c.focal_length != p.focal_length ||
                 c.horizontal_shift != p.horizontal_shift || c.vertical_shift != p.vertical_shift ||
                 dot3(c.front, p.front) < .5f || dot3(c.up, p.up) < .5f;
    }
    s.reset |= reset;
    previous = s.hasPrevious && !s.reset ? s.previous : c;
    // A short repeating cycle locks subpixel whitecaps to the same 32 samples.
    const unsigned phase = (s.frame % (progressiveJitter ? 65536u : 32u)) + 1;
    s.jitter = {halton(phase, 2) - .5f, halton(phase, 3) - .5f};
    launch.color = static_cast<float4 *>(s.color.staging);
    if (s.reflectionMotion)
        launch.diffuse = static_cast<ushort4 *>(s.diffuse.staging);
    else
        launch.guideSurfaces = s.guideSurfaces;
    launch.specular = static_cast<ushort4 *>(s.specular.staging);
    launch.depth = static_cast<float *>(s.depth.staging);
    launch.specularHitDistance = static_cast<float *>(s.specularHitDistance.staging);
    launch.motion = static_cast<float2 *>(s.motion.staging);
    const size_t pixels=size_t(s.width)*s.height;
    const unsigned columns=(s.width+7)/8, tiles=columns*((s.height+7)/8);
    const size_t bank=waterMotion && proceduralMotion && !s.reflectionMotion ? tiles+1 : 0;
    const auto surfaceBytes=proceduralMotion?pixels*sizeof(SurfaceMotionHit)+2*bank*sizeof(unsigned):0;
    if(surfaceBytes!=s.surfaceHitBytes) {
        s.reset=true;
        if(s.surfaceHits)CUDA_CHECK(cudaFreeAsync(s.surfaceHits,0));
        s.surfaceHits=nullptr;s.surfaceHitBytes=surfaceBytes;
        if(surfaceBytes)CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&s.surfaceHits),surfaceBytes,0));
    }
    launch.surfaceHits=s.surfaceHits;
    launch.refraction={};
    if (bank) {
        auto* base=reinterpret_cast<unsigned*>(s.surfaceHits+pixels);
        auto* current=base+(s.frame&1u)*bank;
        CUDA_CHECK(cudaMemsetAsync(current,0,bank*sizeof(unsigned),0));
        launch.refraction={current,base+((s.frame&1u)^1u)*bank,columns,tiles};
    }
    launch.jitter = s.jitter;
    launch.sampleIndex = 0;
    launch.frameIndex = s.frame;
    launch.enabled = 1;
    launch.materialGuides = s.materialGuides;
    launch.reflectionMotion = s.reflectionMotion;
    launch.historyValid = !s.reset;
#endif
}
void DlssDenoiser::readMaterialGuides(std::vector<float4> &diffuse, std::vector<float4> &specular,
                                     std::vector<float4> &normal) const
{
#ifdef ZENO_WITH_DLSS
    const auto &s = *impl;
    std::vector<ushort4> packed(size_t(s.width) * s.height);
    auto read = [&](std::vector<float4> &pixels, const Image &image) {
        pixels.resize(packed.size());
        if (pixels.empty()) return;
        CUDA_CHECK(cudaMemcpy2DFromArray(packed.data(), image.rowBytes, image.array,
            0, 0, image.rowBytes, s.height, cudaMemcpyDeviceToHost));
        for (size_t i=0; i<packed.size(); ++i) pixels[i] = denoiserUnpack4(packed[i]);
    };
    read(diffuse, s.diffuse);
    read(specular, s.specular);
    read(normal, s.normal);
#else
    diffuse.clear(); specular.clear(); normal.clear();
#endif
}
bool DlssDenoiser::evaluate(const CameraInfo &c, const ushort4 *normal, float3 *output, std::string &reason,
                            cudaSurfaceObject_t *deferredOutput)
{
#ifdef ZENO_WITH_DLSS
    try
    {
        auto &s = *impl;
        s.checkContext();
        for (auto *image : {&s.color, &s.depth, &s.motion, &s.specularHitDistance})
            image->upload(s.height);
        if (s.reflectionMotion) {
            s.diffuse.upload(s.height);
            s.specular.upload(s.height);
            s.conversion->uploadNormals(normal, s.normal.surface, s.width, s.height);
        }
        NVSDK_NGX_CUDA_DLSSD_Eval_Params eval = {};
        eval.pInColor = &s.color.texture;
        eval.pInOutput = &s.output.surface;
        eval.pInDiffuseAlbedo = &s.diffuse.texture;
        eval.pInSpecularAlbedo = &s.specular.texture;
        eval.pInNormals = &s.normal.texture;
        eval.pInSpecularHitDistance = &s.specularHitDistance.texture;
        eval.pInDepth = &s.depth.texture;
        eval.pInMotionVectors = &s.motion.texture;
        eval.InJitterOffsetX = -s.jitter.x;
        eval.InJitterOffsetY = s.jitter.y;
        eval.InMVScaleX = eval.InMVScaleY = 1.f;
        eval.InPreExposure = 1.f;
        eval.InExposureScale = 1.f;
        eval.InReset = s.reset;
        eval.InRenderSubrectDimensions = {s.width, s.height};
        auto matrices = dlssCameraMatrices(c);
        eval.pInWorldToViewMatrix = matrices.worldToView;
        eval.pInViewToClipMatrix = matrices.viewToClip;
        if(s.reflectionMotion){
            eval.pInMotionVectorsReflections=&s.specularHitDistance.texture;
            eval.pInSpecularHitDistance=nullptr;
            eval.pInWorldToViewMatrix=nullptr;eval.pInViewToClipMatrix=nullptr;
        }
        ngxCheck(NGX_CUDA_EVALUATE_DLSSD_EXT(s.feature, s.parameters, &eval), "Evaluate DLSS RR");
        if (const char *diagnostic = std::getenv("ZENO_DLSS_DIAGNOSTICS"); diagnostic && diagnostic[0] == '1')
            std::clog << "DLSS RR evaluated: frame=" << s.frame << " preset=" << s.preset << " reset=" << s.reset << " size=" << s.width
                      << 'x' << s.height << " jitter=" << s.jitter.x << ',' << s.jitter.y << '\n';
        if (deferredOutput)
            *deferredOutput = s.output.surface;
        else
            s.conversion->unpack(s.output.surface, output, s.outputWidth, s.outputHeight);
        s.previous = c;
        s.hasPrevious = true;
        s.reset = false;
        ++s.frame;
        return true;
    }
    catch (const std::exception &e)
    {
        impl->reset = true;
        reason = e.what();
        return false;
    }
#else
    reason = "DLSS is disabled in this build";
    return false;
#endif
}
} // namespace xinxinoptix
