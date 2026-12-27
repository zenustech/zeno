#pragma once
#define USE_SHORT 1
#include <optix.h>
#include <Shape.h>

#include "LightBounds.h"
#include "LightSelection.h"
#include "SharcLaunchParameters.h"
#include "ClusterDevice.h"
#include "ClusterMaterialDevice.h"
#include "WaterDevice.h"
#include "MegaSurfaceDevice.h"
#include "DlssLaunchParameters.h"
#include "PathSamplingLaunch.h"
#include "DenoiserGuides.h"
#include "RenderCamera.h"
#include <zeno/types/LightObject.h>

#define TRI_PER_MESH (1<<29) //2^29

// Experimental secondary-ray filter for coincident, opposing planar lights.
// Rebuild both the host and embedded shaders when toggling this switch.
#if 0
#define ZENO_PLANAR_RADIANCE_ANYHIT
#endif

enum RayType
{
    RAY_TYPE_RADIANCE  = 0,
    RAY_TYPE_OCCLUSION = 1,
    RAY_TYPE_COUNT
};

enum VisibilityMask {
    NothingMask    = 0u,
    DefaultMatMask = 1u << 0,
    LightMatMask   = 1u << 1,
    VolumeMaskAnalytics     = 1u << 2,
    VolumeMaskHeterogeneous = 1u << 3,
    VolumeMatMask = VolumeMaskAnalytics | VolumeMaskHeterogeneous,
    EverythingMask = 255u
}; 

struct GenericLight
{
    float3 T, B, N;
    float3 color;
    float intensity;
    float vIntensity;

    float spreadMajor;
    float spreadMinor;
    float spreadNormalize;
    float maxDistance;
    float falloffExponent;

    uint16_t mask = EverythingMask;

    zeno::LightType type {};
    zeno::LightShape shape{};
    uint8_t config = zeno::LightConfigNull;

    unsigned long long ies=0u;
    cudaTextureObject_t tex{};
    float texGamma = 1.0f;
    union {
        PlanarLightGeometry planar;
        SphereShape sphere;

        ConeShape cone;
        PointShape point;
        TriangleShape triangle;
    };

    bool isDeltaLight() {
        if (type == zeno::LightType::Direction || type == zeno::LightType::IES)
            return true;
        else 
            return false;
    }

    pbrt::LightBounds bounds() {

        auto Phi = intensity * dot(color, make_float3(1.f/3.f));
        bool doubleSided = config & zeno::LightConfigDoubleside;

        if (this->type == zeno::LightType::IES) {
            // A profile extending past the equator can have a separate uplight lobe.
            // Keep all directions eligible and let the measured table determine emission.
            if (cone.cosFalloffEnd < cosf(0.5f * M_PIf))
                return PointShape{cone.p, 0.0f}.BoundAsLight(Phi, false);
            return this->cone.BoundAsLight(Phi, false);
        }

        if (this->type == zeno::LightType::Spot) {
            return this->cone.BoundAsLight(Phi, false);
        }
        
        switch (this->shape) {
        case zeno::LightShape::Plane:
        case zeno::LightShape::Ellipse:
        {
            const auto frame=planar.frame(N);
            const float area=frame.Area()*(shape==zeno::LightShape::Ellipse ? 0.25f*M_PIf : 1.0f);
            // Keep the default hemisphere bound for Direction even when the UI spread is zero.
            const float spread = type == zeno::LightType::Direction ? 1.0f : spreadMajor;
            return frame.BoundAsLight(Phi,area,spread,doubleSided);
        }
        case zeno::LightShape::Sphere:
            return this->sphere.BoundAsLight(Phi, doubleSided);
        case zeno::LightShape::Point:
            return this->point.BoundAsLight(Phi, false);
        case zeno::LightShape::TriMesh:
            return this->triangle.BoundAsLight(Phi, doubleSided);
        }

        return pbrt::LightBounds();
    }

    void setConeData(const float3& p, const float3& dir, float range, float spreadAngle, float innerAngle=1e-2f) {
        this->cone.p = p;
        this->cone.range = range;

        if(innerAngle >= spreadAngle) {
            innerAngle = 0.99f * spreadAngle;
        }

        this->cone.dir = dir;
        this->cone.cosFalloffStart = cosf(innerAngle);
        this->cone.cosFalloffEnd = cosf(spreadAngle);
    }

    void setPlanarData(const float3& corner, const float3& edgeX, const float3& edgeY) {
        planar={corner,edgeX,edgeY};
    }

    void setSphereData(const float3& center, float radius) {
        this->sphere.center = center;
        this->sphere.radius = radius;
        this->sphere.area = M_PIf * 4 * radius * radius;
    }

    void setTriangleData(const float3& p0, const float3& p1, const float3& p2, const float3& normal, uint32_t coordsBufferOffset, uint32_t normalBufferOffset) {
        this->triangle.p0 = p0;
        this->triangle.p1 = p1;
        this->triangle.p2 = p2;

        this->triangle.coordsBufferOffset = coordsBufferOffset;
        this->triangle.normalBufferOffset = normalBufferOffset;
        
        this->triangle.faceNormal = normal;
        this->triangle.area = this->triangle.Area();
    }
};


struct PickInfo {
    float3 pos;
    uint4 meta;
};

namespace zeno_water_device { struct RainBatch; }

struct Params
{
    // CPU and raygen share this bound. Larger frame sample counts use successive launches.
    static constexpr int maxSamplesPerLaunch = 1;
    uint32_t subframe_index;
    uint32_t history_samples; // Effective history weight, independent of the RNG sequence.
    uint16_t     frame_time;
    uint32_t     sceneFrame;
    float3*      accum_buffer;
    float3*      accum_buffer_D;
    float3*      accum_buffer_S;
    float3*      accum_buffer_T;
    ushort1*     accum_buffer_B;
    uchar4*      frame_buffer;
    ushort3*     frame_buffer_M;
    
    PickInfo*    pick_buffer;

    float3*      denoised_buffer;
    ushort3*     albedo_buffer; // FP16 OptiX albedo
    ushort4*     normal_buffer; // shared FP16 world normal (xyz), RR roughness (w)
    
    float4* d_uniforms;
    void** global_buffers;

    uint2 click_coord;
    bool pause;
    bool click_dirty;

    unsigned int width;
    unsigned int height;
    unsigned int samples_per_launch;
    unsigned int max_bounce;

    CameraInfo cam;
    CameraInfo dlss_previous_camera;
    DlssLaunchParameters dlss;

    uint32_t num_lights;
    GenericLight *lights;
    uint32_t firstRectLightIdx;
    uint32_t firstSphereLightIdx;
    uint32_t firstTriangleLightIdx;

    uint32_t maxInstanceID;

    unsigned long long lightTreeSampler;
    unsigned long long triangleLightCoordsBuffer;
    unsigned long long triangleLightNormalBuffer;

    void*    dlights_ptr;
    void*    plights_ptr;
    // Finalized on the CPU when light/sky inputs change; shared by NEE/MIS shaders.
    LightSelection::Distribution lightSelection;

    OptixTraversableHandle handle;
    const zeno_cluster_device::Cluster* cluster_data;
    zeno_cluster_device::ViewFeedback cluster_feedback;
    unsigned int cluster_debug_view;
    zeno_cluster_device::MaterialLaunch cluster_materials;
    zeno_water_device::SceneLaunch water;
    zeno_water_device::MeshWeather meshWeather;
    zeno_water_device::RainBatch* rainBatch;
    zeno_mega_surface::Launch megaSurfaces;
    zeno_path_sampling::Launch pathSampling;

    int usingHdrSky;
    cudaTextureObject_t sky_texture;

    float* skycdf;
    int* sky_start;

    uint32_t skynx;
    uint32_t skyny;
    float envavg;

    float sky_strength;
    float4 sky_rotation[3];
    float4 sky_onitator[3];

    float sunLightDirX;
    float sunLightDirY;
    float sunLightDirZ;
    float sunLightIntensity;
    float colorTemperatureMix;
    float colorTemperature;

    float windDirX;
    float windDirY;
    float windDirZ;

    float sunSoftness;
    float elapsedTime;

    unsigned int outside_random_number;
    bool show_background  :1;

    bool denoise : 1;
    bool needAOV : 1;

    float physical_camera_aperture;
    float physical_camera_shutter_speed;
    float physical_camera_iso;
    bool  physical_camera_aces;
    bool  physical_camera_exposure;
    bool  physical_camera_panorama_camera;
    bool  physical_camera_panorama_vr180;
    float physical_camera_pupillary_distance;

    SharcLaunchParameters sharc;
    float skySunRadius;
    float3 waveIrradiance;
    float waveRadius;
    float4 waveLight; // Distant light in world space or sky highlight before HDR rotation.
};


struct RayGenData
{
};


struct MissData
{
    float4 bg_color;
};

enum class TransmittanceMethod : uint8_t
{
    RatioTracking, DeltaTracking
};

struct WaterOptics {
    float3 sun;
    float cosAngle, strength, spacing, focusDepth, fadeDepth;
};

struct HitGroupData
{
    uint16_t dc_index;
    float opacity = FLT_MAX;
    uint16_t vol_depth=0;
    float vol_extinction=1.0f;
    TransmittanceMethod vol_transmittance = TransmittanceMethod::RatioTracking;

    bool binaryShadowTestDirectRay;
    bool binaryShadowTestIndirectRay;
    bool causticReceiver = false;
    bool causticCaster = false;
    
    cudaTextureObject_t textures[32];
    // Water and volume programs never share a hit record.
    union {
        unsigned long long vdb_grids[8];
        WaterOptics waterOptics;
    };
    float vdb_max_v[8];
    bool shadowClosestHit=false;
    bool sunInterface=false;
    bool waterGeometry=false;
    bool additiveEmission=false;
    uchar3 maskRGB{};
    float shadowTransparency = -1.f;
    const unsigned* materialValues = nullptr;
};
