#include <optix.h>
#include <cuda/random.h>
#include <cuda/helpers.h>
#include <sutil/vec_math.h>

#include "optixPathTracer.h"
#include "TraceStuff.h"
#include "ClusterTextureHistory.h"
#include "DlssReflection.h"
#include "DisneyBSDF.h"
#include "zxxglslvec.h"
#include "proceduralSky.h"

#include <cuda_fp16.h>
#include <volume.h>
#include <Light.h>
#include <OSD.h>

#ifndef __CUDACC_RTC__
#define __AOV__ 1
#define DENOISE 1
#endif

#ifndef DLSS_RAYGEN
#define DLSS_RAYGEN 0
#endif
#ifndef DLSS_REFLECTED_MOTION
#define DLSS_REFLECTED_MOTION 0
#endif

#ifndef SHARC_UPDATE_PASS
#define SHARC_UPDATE_PASS 0
#endif

#if SHARC_UPDATE_PASS
#include "SharcDevice.h"
#endif

extern "C" {
__constant__ Params params;

}
//------------------------------------------------------------------------------
//
//
//
//------------------------------------------------------------------------------
#include "DisplayColor.h"

__inline__ __device__ bool isBadVector(const float3 & vector) {

    bool bad = !isfinite(vector.x) || !isfinite(vector.y) || !isfinite(vector.z);
    return bad? true : lengthSquared(vector) == 0.0f;
}


#if SHARC_UPDATE_PASS
static __forceinline__ __device__ void zenoApplySharcUpdateAfterTrace(
    RadiancePRD& prd, SharcState& sharcState, const SharcParameters& sharcParameters)
{
    const RadianceCacheEvent event = static_cast<RadianceCacheEvent>(prd.radianceCache.event);

    if (event == RadianceCacheEvent::Surface) {
        if (prd.radianceCache.queryEligible == 0u) {
            SharcUpdateMiss(sharcParameters, sharcState, zenoSharcSanitizeSignal(prd.radiance));
            prd.done = true;
            return;
        }
        const SharcHitData hit = zenoSharcHitData(
            prd.radianceCache.positionWorld,
            prd.radianceCache.geometryNormalWorld,
            prd.radianceCache.materialDemodulation,
            prd.radianceCache.radianceDirectionWorld,
            prd.radianceCache.radianceDirectionWeight);
        const bool continueTracing = SharcUpdateHit(sharcParameters, sharcState, hit, zenoSharcSanitizeSignal(prd.radiance), rnd(prd.seed));

        if (!continueTracing) {
            prd.done = true;
        } else if (!prd.done) {
            SharcSetRadianceDirectionWeight(sharcState, prd.radianceCache.radianceDirectionWeight);
            SharcSetThroughput(sharcState, zenoSharcSanitizeSignal(prd.radianceCache.throughput));
        }
    } else if (event == RadianceCacheEvent::Terminal) {
        SharcUpdateMiss(sharcParameters, sharcState, zenoSharcSanitizeSignal(prd.radiance));
        prd.done = true;
    }
}
#endif

// Only volume.cu can populate homo_matid for this lighting path.
#ifndef ZENO_NO_VOLUME_PRIMITIVES
void homoVolumeLight(const RadiancePRD& prd, float _tmax_, float3 ray_origin, float3 ray_dir, float3& result, float3& attenuation) {
    
    const auto& vol = prd.vol;
    
    float tmax = fminf(_tmax_, vol.t1) - vol.t0;

    VolumeOut fog_out;
    optixDirectCall<void, void*, VolumeOut&>( prd.vol.homo_matid, nullptr, fog_out);

    const vec3& sigma_t = fog_out.extinction;
    auto seed = prd.seed;

    auto sum = dot(sigma_t, vec3(1.0f));
    auto weight = (sum > 1e-6f)? sigma_t/sum : vec3(1.f/3.f);

    const auto transmittance = exp(-sigma_t * tmax);
    // CDF at tmax: 1 - exp(-sigma_t * tmax), stable even in thin fog.
    vec3 cdf;
    #pragma unroll
    for (int i=0; i<3; ++i)
        cdf[i] = -expm1f(-sigma_t[i] * tmax);

    auto Xi = rnd(seed);
    int K = (Xi < weight[0]) ? 0 : (Xi < weight[0] + weight[1]) ? 1 : 2;

    const float& sig_K = sigma_t[K];
    const float& cdf_K = cdf[K];

    float u = rnd(seed);
    float DT = cdf_K > 0.0f ? -log1pf(-u * cdf_K) / sig_K : u * tmax;
    DT = fminf(DT, tmax);

    let new_orig = ray_origin + (prd.vol.t0) * ray_dir;
    //let new_orig = ray_origin + (prd.vol.t0 + dt) * ray_dir;
    
    ShadowPRD shadowPRD {};
    shadowPRD.seed = seed ^ 0x9e3779b9u;
    
    shadowPRD.fog_dt = DT;
    shadowPRD.fog_tmax = tmax;
    shadowPRD.fog_extinction = &sigma_t;
    shadowPRD.ShadowNormal = ray_dir;
    shadowPRD.depth = prd.depth;
    shadowPRD.textureConeWidth=prd.textureConeWidth;shadowPRD.textureConeSpread=prd.textureConeSpread;
    shadowPRD.origin = new_orig;
    shadowPRD.attanuation = vec3(1.0f);

    auto evalBxDF = [&](const float3& _wi_, const float3& _wo_, float& thisPDF) -> float3 {

        auto dt = shadowPRD.fog_dt;
        vec3 va = sigma_t * dt;
        vec3 tr = vec3(1.0f);
        #pragma unroll
        for (char i=0; i<3; ++i) {
            auto& s = va[i];
            // Use second-order Taylor expansion: exp(-s) ≈ 1 - s + s^2/2
            if (s < 1e-4f)
                tr[i] = (1.0f - s + 0.5f * s * s);
            else
                tr[i] = expf(-s);
        }
        vec3 pdf = sigma_t * tr;
        #pragma unroll
        for (int i=0; i<3; ++i)
            pdf[i] = cdf[i] > 0.0f ? pdf[i] / cdf[i] : 1.0f / tmax;

        pbrt::HenyeyGreenstein hg(fog_out.anisotropy);

        auto distPDF = dot(pdf, weight);
        auto phase = hg.p(_wo_, _wi_);

        thisPDF = phase;

        float3 sigma_s = fog_out.albedo * sigma_t;
        // DirectLighting already includes the distance PDF for local lights.
        if (shadowPRD.lightIdx == UINT_MAX)
            return sigma_s * tr * phase / distPDF;
        else
            return sigma_s * tr * phase * 4.0f * M_PIf;
    };
    
    DirectLighting<true>(shadowPRD, new_orig+params.cam.eye, ray_dir, evalBxDF);

    result = shadowPRD.radiance * fog_out.albedoAmp;
    attenuation = transmittance;
};
#endif


#if DENOISE
constexpr bool useDlss = DLSS_RAYGEN != 0;
constexpr bool reflectedMotion = DLSS_REFLECTED_MOTION != 0;

static __forceinline__ __device__ void rrBeginPrimary(unsigned image_index, unsigned dlss_index)
{
    // Primary misses and untracked geometry keep these defaults.
    if constexpr (reflectedMotion) {
        const auto black = denoiserPack4(make_float3(0.f), 1.f);
        params.dlss.diffuse[dlss_index] = black;
        params.dlss.specular[dlss_index] = black;
        params.normal_buffer[image_index].w = denoiserHalf(1.f);
    }
    // During the primary trace motion.xy/depth hold the previous point.
    // A NaN z marks untracked history; all slots are finalized below.
    params.dlss.motion[dlss_index] = make_float2(0.f);
    params.dlss.depth[dlss_index] = __int_as_float(0x7fc00000);
    if(params.dlss.surfaceHits)params.dlss.surfaceHits[dlss_index].object=SurfaceMotionInvalid;
    if constexpr (reflectedMotion)params.dlss.specularHitDistance[dlss_index]=__int_as_float(0x7fc00000);
}

static __forceinline__ __device__ void rrFinishPrimaryPosition(const RadiancePRD& prd,
    float3 ray_origin, float3 ray_direction, const CameraInfo& cam, unsigned w, unsigned h,
    unsigned dlss_index, float2& dlssSurfaceMotion, float& dlssViewDepth)
{
    const bool background = !(prd._tmax_ < 1.e16f);
    const float3 p = background ? ray_direction : ray_origin+ray_direction*prd._tmax_;
    const float2 previousXY = params.dlss.motion[dlss_index];
    const float3 previousPoint = make_float3(previousXY.x,previousXY.y,params.dlss.depth[dlss_index]);
    if constexpr (!reflectedMotion) params.dlss.specularHitDistance[dlss_index] = 1.e8f;
    dlssViewDepth = background ? 1.e8f : fmaxf(dot(p,cam.front),1.e-4f);
    float2 motion = make_float2(0.f);
    if (params.dlss.historyValid) {
        if (background || isfinite(previousPoint.z))
            motion = dlssReproject(cam,params.dlss_previous_camera,p,background ? p : previousPoint,w,h);
        else motion = make_float2(1.e9f);
    }
    // Reflected motion still needs the previous point in these slots
    // at the second hit. Primary motion can publish its final values now.
    if constexpr (reflectedMotion) {
        dlssSurfaceMotion = motion;
    } else {
        params.dlss.motion[dlss_index] = motion;
        params.dlss.depth[dlss_index] = dlssViewDepth;
    }
}

static __forceinline__ __device__ void rrWritePrimaryMaterial(const RadiancePRD& prd,
    unsigned x, unsigned row, unsigned image_index)
{
    // The primary hit already returned half precision. Keep the
    // fallback denoiser inputs valid without carrying floats across bounces.
    const ushort3 n = prd.denoiser_normal;
    const auto& dst = *params.dlss.guideSurfaces;
    auto roughness = prd.rrMaterialRoughness;
    if (roughness == RadiancePRD::noGuideRoughness) {
        const auto black = denoiserPack4(make_float3(0.f), 1.f);
        surf2Dwrite(black, dst.diffuse, x * sizeof(ushort4), row);
        surf2Dwrite(black, dst.specular, x * sizeof(ushort4), row);
        roughness = denoiserHalf(1.f);
    }
    const ushort4 normalRoughness = {n.x, n.y, n.z, roughness};
    surf2Dwrite(normalRoughness, dst.normalRoughness, x * sizeof(ushort4), row);
    params.albedo_buffer[image_index] = prd.denoiser_albedo;
    params.normal_buffer[image_index] = {n.x, n.y, n.z, denoiserHalf(1.f)};
}
#endif

#if !SHARC_UPDATE_PASS && ZENO_SCENE_RAIN
#include "RainScene.h"
#endif

// Integrate camera-path spray up to the first visible hit. The plume is
// local to the pool and rises from the same impact curve as the whitewater.
__device__ __noinline__ float waterfallTransmittance(float3 eye,float3 ray,float distance) {
    using namespace zeno_water_device;
    float opticalDepth=0.f;
    auto mask=params.water.mistMask;
    while(mask) {
        const unsigned slot=__ffsll(mask)-1;mask&=mask-1;
        const auto& o=params.water.objects[slot];
        if(!o.surfaceCount)continue;
        const auto& f=o.surfaces->fall;
        if(!f.impact)continue;
        const auto* m=f.worldToLocal;
        const auto project=[&](float3 p,float w) {
            return make_float3(dot(make_float3(m[0],m[1],m[2]),p)+m[3]*w,
                dot(make_float3(m[4],m[5],m[6]),p)+m[7]*w,
                dot(make_float3(m[8],m[9],m[10]),p)+m[11]*w);
        };
        const float3 origin=project(eye,1.f)-make_float3(0,f.level,0),dir=project(ray,0.f);
        float lo=0.f,hi=distance;
        const float extent=(FallMapSize-1)/f.mapScale;
        auto clip=[&](float p,float v,float a,float b) {
            if(fabsf(v)<1.e-9f){if(p<a || p>b)hi=-1.f;return;}
            const float l=(a-p)/v,h=(b-p)/v;
            lo=fmaxf(lo,fminf(l,h));hi=fminf(hi,fmaxf(l,h));
        };
        clip(origin.x,dir.x,f.mapX,f.mapX+extent);
        clip(origin.y,dir.y,0.f,f.height*1.75f);
        clip(origin.z,dir.z,f.mapZ,f.mapZ+extent);
        if(hi<=lo)continue;
        const float inv=1.f/f.height,t=f.time;
        const float span=(hi-lo)*length(dir)*inv;
        const int steps=32;
        const float dt=(hi-lo)/steps;
        float fog=0.f;
        for(int i=0;i<steps;++i) {
            const float3 p=origin+dir*(hi-(i+.5f)*dt);
            const float h=p.y*inv;
            const float dist=fallDistance(f,p.x-h*h*f.height*.24f,p.z+h*f.height*.28f)*inv;
            if(dist>2.4f)continue;
            const float x=p.x*inv,z=p.z*inv;
            const float cloud=fallNoise(2.7f*x+z-.13f*t,3.1f*h-2.3f*z-.21f*t);
            const float billow=fallNoise(9.f*x+cloud,8.f*(z+h)-.55f*t);
            const float fume=fallSat(.73f+.46f*cloud+.32f*billow);
            const float w=dist/(.36f+.54f*h);
            fog+=f.mist*fume*fallRamp(1.f-h/1.75f)*expf(-1.8f*w*w-.95f*h)*2.f;
            if(h<.48f && dist<.65f) {
                const float jet=fallNoise(33.f*x+billow,39.f*h-19.f*z-4.f*t);
                fog+=f.spray*fallSat(1.f+jet+billow)*expf(-14.f*dist*dist-8.f*h)*fallRamp(1.f-h/.48f)*3.f;
            }
        }
        opticalDepth+=fog*(span/steps);
    }
    return expf(-opticalDepth);
}

extern "C" __global__ void __raygen__rg()
{
#if !SHARC_UPDATE_PASS && ZENO_SCENE_MESH_WEATHER
    // Test the centre once per queued crystal, before CUDA shades its
    // footprint. The macro crystal pass consumes the same visibility.
    if(optixGetLaunchDimensions().z==4) {
        using Queue=zeno_water_device::SnowQueue;
        using Crystal=zeno_water_device::SnowCrystal;
        const auto idx=optixGetLaunchIndex();
        const unsigned i=idx.x+idx.z*optixGetLaunchDimensions().x;
        auto& q=*params.meshWeather.shadows;
        if(i<Queue::Capacity ? i>=q.count : i-Queue::Capacity>=q.smallCount)return;
        auto& flake=i<Queue::Capacity?q.flakes[i]:q.smallFlakes[i-Queue::Capacity];
        unsigned flags=0;
        float top;
        float2 slope;
        if(zeno_water_device::weatherSurface(params.meshWeather.map,flake.center.x,flake.center.z,top,slope)
           && top>flake.center.y+.04f)flags|=Crystal::Sheltered;
        if(dot(q.key,q.key)>0.f) {
            optixTraverse(params.handle,flake.center,q.key,.001f,1.e16f,0.f,DefaultMatMask,
                          OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                          RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION);
            if(optixHitObjectIsHit())flags|=Crystal::Shadow;
        }
        flake.light|=flags;
        return;
    }
    // Use the finalized camera-relative IAS, including instancing and CLAS.
    // A first water hit already has an analytic receiver in the FFT pass.
    if(optixGetLaunchDimensions().z==3) {
        using Map=zeno_water_device::WeatherMap;
        const auto& map=params.meshWeather.map;
        const auto pixel=optixGetLaunchIndex();
        const unsigned row=pixel.y+pixel.z*(Map::side/3);
        // Evaluate (floor(eye * scale) + offset) / scale - eye without
        // rounding either the map corner or a large world cell to float.
        const auto coordinate=[](float eye, int index, float bias) {
            const float scaled=eye*Map::scale;
            const float fraction=scaled-truncf(scaled);
            const int offset=index-Map::side/2-int(fraction<0.f);
            return __fsub_rn(float(offset)+bias,fraction)/Map::scale;
        };
        // Break ties on grid-aligned edges. An exactly coincident ray can
        // still round to either side when traversing an instance transform.
        // These fixed sub-cell offsets move only the probes (61 and 92 um).
        const float3 origin={coordinate(params.cam.eye.x,pixel.x,2.f/2048.f),256.f,
                             coordinate(params.cam.eye.z,row,3.f/2048.f)};
        optixTraverse(params.handle,origin,make_float3(0.f,-1.f,0.f),0.f,512.f,0.f,DefaultMatMask,
                      OPTIX_RAY_FLAG_DISABLE_ANYHIT,RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION);
        float level=Map::empty;
        if(optixHitObjectIsHit()) {
            const auto* data=reinterpret_cast<const HitGroupData*>(optixHitObjectGetSbtDataPointer());
            if(!data->waterGeometry)level=origin.y-optixHitObjectGetRayTmax();
        }
        map.heights[row*Map::side+pixel.x]=level;
        return;
    }
#endif
#if !SHARC_UPDATE_PASS && ZENO_SCENE_RAIN
    // The main frame is a 2D launch. A separate two-slice dispatch
    // reuses its scene, shader binding table and launch parameters.
    if(optixGetLaunchDimensions().z==2) {
        rainLight::run();
        return;
    }
#endif
    const auto w = params.width;
    const auto h = params.height;

    uint3 idx = optixGetLaunchIndex();

#if SHARC_UPDATE_PASS
    if (!zenoSharcIsPass(params.sharc, SharcPass::Update)) {
        return;
    }

    // The update launch contains one thread per updateSpacing x updateSpacing
    // image block. Map that compact launch index back to one full-resolution
    // pixel. A per-block permutation offset keeps neighboring blocks from
    // selecting the same subpixel while still visiting every pixel over time.
    const uint updateSpacing = max(params.sharc.updateSpacing, 1u);
    const uint blockOriginX = idx.x * updateSpacing;
    const uint blockOriginY = idx.y * updateSpacing;
    if (blockOriginX >= w || blockOriginY >= h) {
        return;
    }

    const uint blockWidth = min(updateSpacing, w - blockOriginX);
    const uint blockHeight = min(updateSpacing, h - blockOriginY);
    const uint blockPixelCount = blockWidth * blockHeight;
    const uint3 launchDimensions = optixGetLaunchDimensions();
    const uint blockIndex = idx.y * launchDimensions.x + idx.x;
    const uint permutationOffset = pcg_hash(blockIndex ^ 0x9e3779b9u);
    const uint blockPixelIndex =
        (params.sharc.frameIndex + permutationOffset) % blockPixelCount;
    idx.x = blockOriginX + blockPixelIndex % blockWidth;
    idx.y = blockOriginY + blockPixelIndex / blockWidth;
#else
    if (idx.x >= w || idx.y >= h) {
        return;
    }
#endif

    const unsigned int image_index  = idx.y * w + idx.x;
#if DENOISE
    const unsigned int dlss_index = (h - 1 - idx.y) * w + idx.x;
#endif
    // Sample phase survives accumulation and RR-history resets.
    const unsigned int sampleIndex = params.pathSampling.sampleIndex;
    const unsigned int subframe_index = params.subframe_index;
    const CameraInfo cam = params.cam;

    unsigned int seed;

    //seed changes every subframe
    seed = tea<4>( idx.y * w + idx.x, sampleIndex) + params.outside_random_number;
    seed = pcg_hash(seed);
    rnd(seed);

    float focalPlaneDistance = cam.focal_distance>0.01f? cam.focal_distance: 0.01f;
    float aperture = clamp(cam.aperture,0.0f,100.0f);
    float physical_aperture = 0.0f;
    if(aperture < 0.05f || aperture > 24.0f){
        physical_aperture = 0.0f;
    }else{
        physical_aperture = cam.focal_length / aperture;
    }
    
    float3 result = make_float3( 0.0f );
    bool primaryTextureMissing=false;

#if __AOV__
    float3 aov[4] {};
    float3& result_d = aov[1];
    float3& result_s = aov[2];
    float3& result_t = aov[3];
    float&  result_b = aov[0].x;
#endif

#if !SHARC_UPDATE_PASS && (DLSS_RAYGEN || (!DENOISE && !__AOV__))
    const unsigned launchSamples = Params::maxSamplesPerLaunch == 1 ? 1u : params.samples_per_launch;
#else
    const unsigned launchSamples = params.samples_per_launch;
#endif
    int i = launchSamples;
    
#if DENOISE
    float3 tmp_albedo{};
    float3 tmp_normal{};
#endif 

    unsigned int samplerOffset = 0;
    float3 mask_value = make_float3( 0.0f );

    do{
        // The center of each pixel is at fraction (0.5,0.5)
        const unsigned pathIndex = sampleIndex + samplerOffset;
        float2 subpixel_jitter;
#if DENOISE
        if constexpr (useDlss) subpixel_jitter = params.dlss.jitter + make_float2(.5f);
        else
#endif
            subpixel_jitter = zeno_path_sampling::sample2(
                params.pathSampling,image_index,w,pathIndex,zeno_path_sampling::CameraFilter);
        float2 d = 2.0f * make_float2(
            ( static_cast<float>( idx.x ) + subpixel_jitter.x ) / static_cast<float>( w ),
            ( static_cast<float>( idx.y ) + subpixel_jitter.y ) / static_cast<float>( h )
            ) - 1.0f;

        const float2 r01 = physical_aperture > 0.f ? zeno_path_sampling::sample2(
            params.pathSampling,image_index,w,pathIndex,zeno_path_sampling::CameraLens) : make_float2(0.f);

        float r0 = r01.x * 2.0f * M_PIf;
        float r1 = sqrtf(r01.y) * physical_aperture;

        float sin_yaw = sinf(cam.yaw);
        float cos_yaw = cosf(cam.yaw);
        float sin_pitch = sinf(cam.pitch);
        float cos_pitch = cosf(cam.pitch);

        mat3 tile_transform = mat3(
            cos_yaw, -sin_yaw * cos_pitch,  sin_pitch*sin_yaw,
            sin_yaw, cos_yaw * cos_pitch,   - cos_yaw * sin_pitch,
            0.0f,    sin_pitch,             cos_pitch
        );

        mat3 camera_transform = mat3(
            cam.right.x, cam.up.x, cam.front.x,
            cam.right.y, cam.up.y, cam.front.y,
            cam.right.z, cam.up.z, cam.front.z
        );

        // Under camer local space, cam.eye as origin, cam.right as X axis, cam.up as Y axis, cam.front as Z axis.
        float3 eye_shake     = r1 * (cosf(r0) * make_float3(1.0f,0.0f,0.0f) + sinf(r0) * make_float3(0.0f,1.0f,0.0f)); // r1 * ( cos(r0) , sin(r0) , 0 );
        float3 focal_plane_center = make_float3(cam.horizontal_shift*cam.width, cam.vertical_shift*cam.height, cam.focal_length);
        float3 old_direction =   focal_plane_center + make_float3(cam.width * 0.5f * d.x, cam.height * 0.5f * d.y, 0.0f);
        float3 tile_normal =  make_float3(sin_pitch*sin_yaw, - cos_yaw * sin_pitch, cos_pitch);

        float D = - dot(tile_normal , focal_plane_center);//surcface equaltion is Ax+By+Cz+D = 0 
        
        /*to sphere coordinate
        x = r * sin(theta) * cos(phi) = r * C1;
        y = r * sin(theta) * sin(phi) = r * C2;
        z = r * cos(phi) = r* C3;
        */
        float old_r = length(old_direction);
        float3 C_vector = old_direction/old_r;
        float new_r = -D / dot(tile_normal,C_vector); 
        /*
        Ax+By+Cz+D = A*C1*r + B*C2*r + C*C3*r + D = ((A,B,C) dot (C1,C2,C3)) * r + D =0
        old_direction/old_r = (C1,C2,C3)
        */
        float3 terminal_point = new_r * C_vector;
        terminal_point = terminal_point * (cam.focal_distance/cam.focal_length);//focal_length control

        //transform to world space
        terminal_point = camera_transform * terminal_point;
        eye_shake = camera_transform * eye_shake;

        float3 ray_origin    = eye_shake;
        float3 ray_direction = terminal_point - eye_shake; 
        ray_direction = normalize(ray_direction);
        if (params.physical_camera_panorama_camera) {
            ray_origin    = make_float3(0.0f, 0.0f, 0.0f);
            float phi = (float(idx.x) + subpixel_jitter.x) / float(w) * 2.0f * M_PIf;
            mat3 camera_transform = mat3(
                    cam.right.x, cam.up.x, -cam.front.x,
                    cam.right.y, cam.up.y, -cam.front.y,
                    cam.right.z, cam.up.z, -cam.front.z
            );
            if (params.physical_camera_panorama_vr180) {
                int idxx = idx.x >= w/2? idx.x - w/2 : idx.x;
                phi = ((float(idxx) + subpixel_jitter.x) / float(w / 2) + 0.5f) * M_PIf;
                if (idx.x < w / 2) {
                    ray_origin = camera_transform * make_float3(-params.physical_camera_pupillary_distance / 2.0f, 0.0f, 0.0f);
                }
                else {
                    ray_origin = camera_transform * make_float3(params.physical_camera_pupillary_distance / 2.0f, 0.0f, 0.0f);
                }
            }
            float theta = (float(idx.y) + subpixel_jitter.y) / float(h) * M_PIf;
            float y = -cosf(theta);
            float z = sinf(theta) * cosf(phi);
            float x = sinf(theta) * sinf(-phi);

            ray_direction = camera_transform * make_float3(x, y, z);
        }

        RadiancePRD prd {};
        prd.samplerPixel=image_index;prd.samplerOffset=samplerOffset++;
#if SHARC_UPDATE_PASS
        SharcState sharcState = {};
        const SharcParameters sharcParameters = zenoSharcBuildParameters(params.sharc, params.cam.eye);
        SharcInit(sharcState);
#endif
        prd.print_info = params.click_dirty && params.click_coord.x==idx.x && params.click_coord.y==idx.y;
        prd.pixel_area   = cam.height/(float)(h)/(cam.focal_length);
        prd.textureConeWidth=0.f;prd.textureConeSpread=prd.pixel_area;
        if(params.physical_camera_panorama_camera) {
            const float theta=(float(idx.y)+subpixel_jitter.y)/float(h)*M_PIf;
            prd.pixel_area=fmaxf(M_PIf/float(h),2.f*M_PIf*sinf(theta)/float(w));
            prd.textureConeSpread=prd.pixel_area;
        }

        prd.emission     = make_float3(0.f);
        prd.radiance     = make_float3(0.f);
        prd.attenuation  = make_float3(1.f);
        prd.done         = false;
#if SHARC_UPDATE_PASS
        prd.sharcQuery   = false;
#else
        prd.sharcQuery   = params.sharc.pass == static_cast<uint32_t>(SharcPass::Query);
#endif
        prd.seed         = seed;
        prd.maxDistance  = 1e16f;
        prd.medium       = DisneyBSDF::PhaseFunctions::vacuum;

        prd.origin = ray_origin;
        prd.direction = ray_direction;
        prd.samplePdf = 1.0f;
        prd.mask_value = make_float3( 0.0f );

        prd.depth = 0;
        prd.diffDepth = 0;
        prd.hair_depth = 0;
        prd.alphaDepth = 0;
        prd.isSS = false;
        prd.volume_depth = 0;
        prd.curMatIdx = 0;
        prd.test_distance = false;
        prd.ss_alpha_queue[0] = half3(-1.0f);
        prd.minSpecRough = 0.01;
        prd.samplePdf = 1.0f;
        prd.hit_type = 0;
        prd.max_depth = static_cast<uint8_t>(min(params.max_bounce, 255u));
        prd.sssDepth = 0;
        auto _tmin_ = prd._tmin_;
        auto _mask_ = prd._mask_;
    #if __AOV__ 
        prd.__aov__ = true;
    #endif
    #if DENOISE && !SHARC_UPDATE_PASS
        prd.denoise = true;
    #endif
        rnd(prd.seed);

        auto _attenuation = prd.attenuation;
#if DENOISE
        if constexpr (useDlss) {
            rrBeginPrimary(image_index, dlss_index);
            if(params.water.reflectionLayer)params.water.reflectionLayer[image_index]={};
        }
#endif
        // Primary Ray
        do {
            _tmin_ = prd._tmin_; 
            _mask_ = prd._mask_;
            prd._tmin_ = 0.f;
            prd._mask_ = 255;
            prd.alphaHit = false;
            prd.radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::None);
            // RR hits write guides at the camera pixel. Skip explicit reordering
            // on these coherent rays. Indirect bounces still use reordering.
#if DLSS_RAYGEN && !SHARC_UPDATE_PASS
            traceRadiance(params.handle, ray_origin, ray_direction, _tmin_, prd.maxDistance, &prd, _mask_);
#elif !DENOISE && !SHARC_UPDATE_PASS && (defined(ZENO_CLUSTER_TEXTURE_LIBRARY) || ZENO_SCENE_MESH_WEATHER)
            // Keep coherent camera rays together. Secondary rays and SHARC
            // retain the original shader execution reordering path.
            if (params.sharc.pass == static_cast<uint32_t>(SharcPass::Disabled))
                traceRadiance(params.handle, ray_origin, ray_direction, _tmin_, prd.maxDistance, &prd, _mask_);
            else
                traceRadianceSER(params.handle, ray_origin, ray_direction, _tmin_, prd.maxDistance, &prd, _mask_);
#else
            traceRadianceSER(params.handle, ray_origin, ray_direction, _tmin_, prd.maxDistance, &prd, _mask_);
#endif
        } while (prd.alphaHit); // skip alpha

#if SHARC_UPDATE_PASS
        zenoApplySharcUpdateAfterTrace(prd, sharcState, sharcParameters);
#endif

#if !SHARC_UPDATE_PASS
        // One ray owns the pixel. Cull before following reflection or
        // refraction paths, so a drop never shows through a nearer object.
        if(params.water.precipitation && i==launchSamples) {
            auto& drop=params.water.precipitation[image_index];
            if(drop!=~0ull) {
                if(prd._tmax_<1.e16f && dot(ray_origin+ray_direction*prd._tmax_,cam.front)
                        <denoiserFloat(unsigned(drop>>48)))
                    drop=~0ull;
            }
        }
        if ( params.click_dirty && params.click_coord.x==idx.x && params.click_coord.y==idx.y )
        {
            float3 click_pos {0,0,0};
            uint4 record {0,0,0,0};

            if (prd._tmax_ < FLT_MAX) {
                click_pos = ray_origin + ray_direction * prd._tmax_;
                record = prd.record;
            }
            *params.pick_buffer = PickInfo { click_pos, record };
        }
#endif
#if DENOISE
        float2 dlssSurfaceMotion={0.f,0.f};
        float dlssViewDepth=0.f;
        if constexpr (useDlss) {
            rrFinishPrimaryPosition(prd, ray_origin, ray_direction, cam, w, h, dlss_index, dlssSurfaceMotion, dlssViewDepth);
        }
#endif
        if(params.pause) return;
        
        //fuck, SSS or other scattering scheme may return a small maxDistance
        //value, how can we set it back to FLT_MAX here????
        //prd.maxDistance = FLT_MAX;
        
        float3 m = prd.mask_value;
        mask_value = mask_value + m;

    #if __AOV__
        const auto primary_hit_type = prd.hit_type;
        result_b += primary_hit_type? 1:0;
        if(primary_hit_type > 0) {
            result_d = prd.aov[0] * _attenuation;
            result_s = prd.aov[1] * _attenuation;
            result_t = prd.aov[2] * _attenuation;
        }
    #endif

    #if DENOISE
        if constexpr (useDlss && !reflectedMotion) {
            rrWritePrimaryMaterial(prd, idx.x, h - 1 - idx.y, image_index);
        } else {
            tmp_albedo = denoiserUnpack3(prd.denoiser_albedo);
            tmp_normal = denoiserUnpack3(prd.denoiser_normal);
        }
        prd.denoise = false;
    #endif

#if DENOISE
        bool dlssSpecularDistancePending=useDlss && prd.hit_type==SPECULAR_HIT;
        if constexpr (useDlss && reflectedMotion){
            auto packed=denoiserPack4(tmp_normal,1.f);packed.w=params.normal_buffer[image_index].w;
            params.normal_buffer[image_index]=packed;
            prd.denoise=dlssSpecularDistancePending;
            if(!dlssSpecularDistancePending)reinterpret_cast<ushort2*>(params.dlss.specularHitDistance)[dlss_index]={0,0};
        }
#endif
#if !SHARC_UPDATE_PASS
        if(params.water.mistMask) {
            const float tr=waterfallTransmittance(ray_origin+params.cam.eye,ray_direction,prd._tmax_);
            const auto key=params.waveLight;
            float3 light=make_float3(key.x,key.y,key.z);
            if(params.lightSelection.pmf(LightSelection::Group::Distant)==0.f) {
                const auto& rot=params.sky_onitator;
                light=optix_impl::optixTransformVector(rot[0],rot[1],rot[2],light);
            }
            const float cosine=fmaxf(0.f,dot(ray_direction,light));
            // Approximate multiple scattering with the available environment
            // mean. Preserve the key's actual color and forward lobe.
            const float ambient=params.usingHdrSky?fmaxf(0.f,params.envavg*params.sky_strength)*.07957747f:0.f;
            const float phase=.105f+.31f*cosine*cosine*cosine;
            const auto scatter=make_float3(.91f,.966f,1.f)*ambient+
                params.waveIrradiance*(key.w*phase*fmaxf(0.f,light.y));
            result+=_attenuation*scatter*(1.f-tr);
            _attenuation*=tr;prd.attenuation*=tr;
        }
#endif
        for(;;)
        {
#ifndef ZENO_NO_VOLUME_PRIMITIVES
            if (prd.vol.homo_matid!=UINT_MAX && prd.vol.t1 > prd.vol.t0 && prd._tmax_ > prd.vol.t0) {
                float3 vol_lighting;
                float3 vol_attenuation;
                homoVolumeLight(prd, prd._tmax_, ray_origin, ray_direction, vol_lighting, vol_attenuation);
                result += vol_lighting * _attenuation;

#if DLSS_RAYGEN && !SHARC_UPDATE_PASS
                // With intervening media keep the fully attenuated ray in RR.
                if(params.water.reflectionLayer && prd.depth<=1)params.water.reflectionLayer[image_index]={};
#endif
                _attenuation *= vol_attenuation;
                prd.attenuation *= vol_attenuation;
            }
#endif
            
            prd.vol = {};
            prd._tmin_ = 0;
            prd._tmax_ = FLT_MAX;
            prd._mask_ = EverythingMask;

            ray_origin = prd.origin;
            ray_direction = prd.direction;

            {
                auto temp_radiance = (prd.radiance + prd.emission) * _attenuation;

                float upperBound = prd.fromDiff?10.0f:1000.0f;
                float3 clampped = clamp(vec3(temp_radiance), vec3(0), vec3(10.0f));

                result += prd.depth>1?clampped:temp_radiance;
            #if __AOV__
                if(primary_hit_type > 0 && ( prd.depth>1 || (prd.depth==1 && prd.hit_type == 0) )) {
                    aov[primary_hit_type] += prd.depth>1?clampped:temp_radiance;
                }
            #endif
            }
            prd.radiance = make_float3(0);
            prd.emission = make_float3(0);

            if( prd.done || (prd.depth > prd.max_depth) ) {
                break;
            }

            // Ocean reflection sampling already compensates the throughput.
            // Roulette here would discard most sky samples on grazing slopes.
            if (prd.depth > 1 && !prd.oceanReflection) {
                float RRprob = RgbToY(prd.attenuation);//max(max(prd.attenuation.x, prd.attenuation.y), prd.attenuation.z);
                if (prd.volume_depth >= 4) {
                    RRprob = fminf(RRprob, 0.85f);
                } else {
                    RRprob = fminf(RRprob, 1.00f);
                }

                if(RRprob <= 0.0f || prd.sample1D(zeno_path_sampling::RouletteBase+unsigned(prd.depth)*4u) > RRprob) {
                    break;
                } else {
                    // RRprob = fmaxf(RRprob, 1e-3f);
                    prd.attenuation = prd.attenuation / RRprob;
                }
            }

            // Only the hit that produced this continuation can opt out.
            if (!prd.oceanReflection) prd.oceanStratum = 0;
            prd.oceanReflection = false;
            const uint8_t mark = prd.diffDepth>0? ~VolumeMaskAnalytics:EverythingMask;

            do {
                _attenuation = prd.attenuation;

                _tmin_ = prd._tmin_;
                _mask_ = prd._mask_;
                prd._tmin_ = 0.f;
                prd._mask_ = 255;
                prd.alphaHit = false;
                prd.radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::None);
                traceRadianceSER(params.handle, ray_origin, ray_direction, _tmin_, prd.maxDistance, &prd, _mask_ & mark);
            } while(prd.alphaHit);
#if DENOISE
            if (dlssSpecularDistancePending) {
                if constexpr (reflectedMotion){
                    if(prd.denoise)reinterpret_cast<ushort2*>(params.dlss.specularHitDistance)[dlss_index]=denoiserPackMotion({65504.f,65504.f});
                    prd.denoise=false;
                } else params.dlss.specularHitDistance[dlss_index]=fminf(prd._tmax_,1.e8f);
                dlssSpecularDistancePending=false;
            }
#endif

#if SHARC_UPDATE_PASS
            zenoApplySharcUpdateAfterTrace(prd, sharcState, sharcParameters);
#endif
        }
        primaryTextureMissing=primaryTextureMissing||prd.primaryTextureMissing;
#if DENOISE
        if constexpr (useDlss && reflectedMotion) {
            params.dlss.motion[dlss_index]=dlssSurfaceMotion;
            params.dlss.depth[dlss_index]=dlssViewDepth;
            if(dlssSpecularDistancePending)reinterpret_cast<ushort2*>(params.dlss.specularHitDistance)[dlss_index]={0,0};
            params.dlss.diffuse[dlss_index].w=params.dlss.specular[dlss_index].w=denoiserHalf(1.f);
        }
#endif
        seed = prd.seed;
    }
    while( --i );
#if SHARC_UPDATE_PASS
    return;
#endif
    aperture      = aperture < 0.0001 ? params.physical_camera_aperture: aperture;
    float shutter_speed = params.physical_camera_shutter_speed;
    float iso           = params.physical_camera_iso;
    float midGray       = 0.18f;

    bool need_manual_exposure = params.physical_camera_exposure && !params.cluster_debug_view;
    bool need_tone_mapping = params.physical_camera_aces && !params.cluster_debug_view;

    const auto samples_per_launch = static_cast<float>(launchSamples);

    const auto tmp = 1.0f / launchSamples;
    auto& accum_color    = result; accum_color *= tmp;
#if !DENOISE
    if(params.water.precipitation)
        accum_color=zeno_water_device::applyPrecipitation(accum_color,params.water.precipitation[image_index]);
#endif
#if __AOV__
    auto& accum_color_d  = aov[1]; accum_color_d *= tmp;
    auto& accum_color_s  = aov[2]; accum_color_s *= tmp;
    auto& accum_color_t  = aov[3]; accum_color_t *= tmp;

    auto accum_color_b  = result_b * tmp;
    auto accum_mask     = mask_value * tmp;
#endif

#if DENOISE
    if constexpr (useDlss) {
        // RR receives fresh, unexposed scene-linear samples. Accumulate only
        // this frame's spp, never the progressive image from earlier frames.
        const float4 prev = params.dlss.sampleIndex ? params.dlss.color[dlss_index] : make_float4(0.f);
        const float a=1.f/float(params.dlss.sampleIndex+1);
        float3 input=accum_color;
        if(params.water.reflectionLayer)
            input=fmaxf(input-zeno_water_device::unpackReflection(params.water.reflectionLayer[image_index]),
                        make_float3(0.f));
        params.dlss.color[dlss_index] = make_float4(lerp(make_float3(prev),input,a),1.f);
    }
#endif
    if (need_manual_exposure) {
        auto manual_exposure = [&](float3& color){
            color = PhysicalCamera(color, aperture, shutter_speed, iso, midGray, true, false);
        };
        manual_exposure(accum_color);
    #if __AOV__ 
        manual_exposure(accum_color_d);
        manual_exposure(accum_color_s);
        manual_exposure(accum_color_t);
    #endif
    }

    unsigned int history=params.history_samples;
    if(params.cluster_materials.primaryCoverage && primaryTextureMissing)
        params.cluster_materials.primaryCoverage[image_index]|=1u;
    if(params.cluster_materials.textureHistory)
        history=clusterMaterial::textureHistory(params.cluster_materials.textureHistory[image_index],history,primaryTextureMissing);
    if( history > 0
#if DENOISE
        && !useDlss
#endif
      )
    {
        const float a = 1.0f / (static_cast<float>(history) + 1.0f);
        const float3 accum_color_prev   = params.accum_buffer[ image_index ];
        accum_color = mix( accum_color_prev, accum_color, a );
    #if __AOV__
        const float3 accum_color_prev_d = params.accum_buffer_D[ image_index ];
        const float3 accum_color_prev_s = params.accum_buffer_S[ image_index ];
        const float3 accum_color_prev_t = params.accum_buffer_T[ image_index ];
        const float accum_color_prev_b  = __half2float(*(__half*)&params.accum_buffer_B[image_index]);
        const float3 accum_mask_prev    = half3_to_float3(params.frame_buffer_M[ image_index ]);

        accum_color_d = mix( vec3(accum_color_prev_d), accum_color_d, a );
        accum_color_s = mix( vec3(accum_color_prev_s), accum_color_s, a );
        accum_color_t = mix( vec3(accum_color_prev_t), accum_color_t, a );
        accum_color_b = mix( accum_color_prev_b, accum_color_b, a );
        accum_mask    = lerp( accum_mask_prev, accum_mask, a);
    #endif

        #if DENOISE
            const float3 accum_albedo_prev = denoiserUnpack3(params.albedo_buffer[ image_index ]);
            tmp_albedo = lerp(accum_albedo_prev, tmp_albedo, a);
            const float3 accum_normal_prev = make_float3(denoiserUnpack4(params.normal_buffer[ image_index ]));
            tmp_normal = lerp(accum_normal_prev, tmp_normal, a);
        #endif
    }

    params.accum_buffer[ image_index ] = accum_color;
    #if DENOISE
        if constexpr (!useDlss || reflectedMotion) {
            params.albedo_buffer[image_index] = denoiserPack3(tmp_albedo);
            auto normal = denoiserPack4(tmp_normal, 1.f);
            if constexpr (useDlss) normal.w = params.normal_buffer[image_index].w;
            params.normal_buffer[image_index] = normal;
        }
    #endif

    #if __AOV__
        params.accum_buffer_D[ image_index ] = accum_color_d;
        params.accum_buffer_S[ image_index ] = accum_color_s;
        params.accum_buffer_T[ image_index ] = accum_color_t;
        auto h3 = float3_to_half3(accum_mask);
        params.frame_buffer_M[ image_index ] = reinterpret_cast<ushort3&>(h3);
        auto accum_buffer_B = reinterpret_cast<__half*>(params.accum_buffer_B);
        accum_buffer_B[image_index] = __float2half(accum_color_b);
    #endif


#if DENOISE
    // Both RR and its same-frame fallback display their own converted output.
    // Keep the exposed linear color, fallback guides and explicit AOVs above.
    if constexpr (useDlss) return;
#endif
    auto uv = float2{idx.x+0.5f, idx.y+0.5f};
    auto dither = InterleavedGradientNoise(uv);

    dither = (dither-0.5f);
    if (need_tone_mapping) {
        accum_color = ACESFitted(accum_color);
    }
    auto& pixel = params.frame_buffer[image_index];
    pixel = makeSRGB( accum_color, 2.2f, dither);

    if (params.frame_time > 0) {
        drawOSD((uchar3*)&pixel, params.frame_time, uv, 20);
    }
}

extern "C" __global__ void __miss__radiance()
{
    vec3 sunLightDir = vec3(
            params.sunLightDirX,
            params.sunLightDirY,
            params.sunLightDirZ
            );
    MissData* rt_data  = reinterpret_cast<MissData*>( optixGetSbtDataPointer() );
    RadiancePRD* prd = getPRD();
    if(params.cluster_data && params.cluster_debug_view && !prd->test_distance) {
        // A diagnostic miss must not resemble a dark surface or depend on the
        // user's background/lighting setting.
        prd->radiance=make_float3(1.f,0.f,1.f);prd->denoiser_albedo=denoiserPack3(prd->radiance);
        prd->done=true;prd->hit_type=MISS_HIT;return;
    }
#if DLSS_REFLECTED_MOTION
    if(prd->denoise && prd->depth==1){
        const auto pixel=optixGetLaunchIndex();const unsigned image=pixel.y*params.width+pixel.x;
        const unsigned guide=(params.height-1-pixel.y)*params.width+pixel.x;
        const float3 origin=optixGetWorldRayOrigin();
        const float3 point=origin+optixGetWorldRayDirection()*1.e8f;
        const float3 previousPoint=point+params.cam.eye-params.dlss_previous_camera.eye;
        dlssWriteReflection(params,guide,image,origin,point,previousPoint,true);
        prd->denoise=false;
    }
#endif
    prd->radiance *= 0;
    if(prd->medium != DisneyBSDF::PhaseFunctions::isotropic){
        float upperBound = 100.0f;
        float envPdf = 0.0f;
        vec3 skysample =
            envSky(
            normalize(prd->direction),
            sunLightDir,
            make_float3(0., 0., 1.),
            40, // be careful
            .45,
            15.,
            1.030725f * 0.3f,
            params.elapsedTime,
            envPdf,
            upperBound,
            0.0
        );

        const float skyPMF = params.lightSelection.pmf(LightSelection::Group::Environment);
        envPdf = skyPMF > 0.0f ? envPdf * skyPMF : 0.0f;

        float misWeight = BRDFBasics::BalanceHeuristic(prd->samplePdf, envPdf);

        misWeight = misWeight>0.0f?misWeight:0.0f;
        misWeight = envPdf>0.0f?misWeight:1.0f;
        misWeight = prd->depth>=1?misWeight:1.0f;
        misWeight = prd->samplePdf>0.0f?misWeight:1.0f;
        
        prd->radiance = skysample*misWeight;

        if (params.show_background == false) {
            prd->radiance = prd->depth>=1?prd->radiance:make_float3(0,0,0);
        }
        prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::Terminal);
        prd->done      = true;
        prd->hit_type  = 0;
        return;
    }

    vec3 sigma_t, ss_alpha;
    //vec3 sigma_t, ss_alpha;
    prd->readMat(sigma_t, ss_alpha);


    vec3 transmittance;
    if (ss_alpha.x < 0.0f) { // is inside Glass
        transmittance = DisneyBSDF::Transmission(sigma_t, prd->maxDistance);

    } else {
        transmittance = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, prd->maxDistance, false);
    }
    prd->attenuation *= transmittance;//DisneyBSDF::Transmission(prd->extinction,optixGetRayTmax());

    prd->origin += prd->direction * ( prd->maxDistance);
    if (!isfinite(prd->origin)) {
        prd->done = true;
        prd->hit_type = 0;
        return;
    }
    prd->_tmin_ = 0.0f;
    prd->direction = DisneyBSDF::SampleScatterDirection(prd->seed);


    vec3 channelPDF = vec3(1.0f/3.0f);
    prd->channelPDF = channelPDF;
    if (ss_alpha.x < 0.0f) { // is inside Glass
        prd->maxDistance = DisneyBSDF::SampleDistance(prd->seed, prd->scatterDistance);
    } else
    {
        prd->maxDistance = DisneyBSDF::sample_scatter_distance(prd->attenuation,sigma_t*ss_alpha,sigma_t,prd->seed,channelPDF);
        prd->channelPDF = channelPDF;
    }
    prd->radiance = vec3(0);
    prd->depth++;
}

extern "C" __global__ void __miss__occlusion()
{
    auto flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT; 
    if (optixGetRayFlags() == flags){
        ShadowPRD* prd = getPRD<ShadowPRD>();
        prd->attanuation = vec3(1.0f);
    }
}

