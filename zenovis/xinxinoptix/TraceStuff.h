#pragma once

#include <optix.h>
#include <optix_device.h>
#include "zxxglslvec.h"
#include "optixPathTracer.h"

#include <Sampling.h>
#include "PathSampling.h"
#include <cuda/random.h>
#include <cuda/climits.h>

extern "C" { extern __constant__ Params params; }

#define _FLT_MAX_ __FLT_MAX__
#define _FLT_MIN_ __FLT_MIN__
#define _FLT_EPL_ __FLT_EPSILON__

#ifndef __CUDACC_RTC__
#include "Host.h"
#endif

#define MISS_HIT 0
#define DIFFUSE_HIT 1
#define SPECULAR_HIT 2
#define TRANSMIT_HIT 3

static __forceinline__ __device__ void* unpackPointer( unsigned int i0, unsigned int i1 )
{
    const unsigned long long uptr = static_cast<unsigned long long>( i0 ) << 32 | i1;
    void*           ptr = reinterpret_cast<void*>( uptr );
    return ptr;
}

static __forceinline__ __device__ void  packPointer( const void* ptr, unsigned int& i0, unsigned int& i1 )
{
    auto& uptr = reinterpret_cast<const uint64_t&>( ptr );
    i0 = uptr >> 32;
    i1 = uptr & 0x00000000ffffffff;
}

enum medium{
    vacum,
    isotropicScatter
};

struct VolumePRD {
    uint homo_matid=UINT_MAX;
    
    float t0;
    float t1;
    half density_min;
    half density_max;
};

struct CommonPRD {
    bool test_distance;
    float maxDistance;

    // The sole mutable RNG state, for variable-length sampling paths.
    // Fixed-purpose BSDF draws derive their scrambles from the coordinates.
    uint32_t seed;
    unsigned samplerPixel=0xffffffffu, samplerOffset=0, samplerDimension=zeno_path_sampling::SequentialBase;
    __device__ float sample1D(unsigned dimension) {
        if(samplerPixel!=0xffffffffu)
            return zeno_path_sampling::sample(params.pathSampling,samplerPixel,params.width,params.pathSampling.sampleIndex+samplerOffset,dimension);
        return rnd(seed);
    }
    __device__ float2 sample2D(unsigned dimension) {
        if(samplerPixel!=0xffffffffu)
            return zeno_path_sampling::sample2(params.pathSampling,samplerPixel,params.width,params.pathSampling.sampleIndex+samplerOffset,dimension);
        const float x=rnd(seed),y=rnd(seed);return make_float2(x,y);
    }
    __device__ float rndf() {
        if(samplerPixel!=0xffffffffu)return sample1D(samplerDimension++);
        return rnd(seed);
    }
    __device__ float2 rnd2f() {
        if(samplerPixel!=0xffffffffu) {
            const auto dimension=(samplerDimension+1u)&~1u;samplerDimension=dimension+2u;
            return sample2D(dimension);
        }
        const float x=rnd(seed),y=rnd(seed);return make_float2(x,y);
    }

    VolumePRD vol {};
};

struct ShadowPRD : CommonPRD {
    uint32_t lightIdx = UINT_MAX;
    
    float3 origin;
    float3 radiance;
    float3 attanuation;

    float fog_dt;
    float fog_tmax;
    const vec3* fog_extinction = nullptr;
    
    uint8_t depth;
    bool sunCandidate = false;
    bool waterLeg = false;
    float sunRadius = 0.f;
    // Selection consumes the receiver normal before visibility starts.
    union {
        float3 ShadowNormal;
        float3 airDirection;
    };
    float textureConeWidth=0.f,textureConeSpread=0.f;
    float resumeShadowT=-1.f;
};

enum class RadianceCacheEvent : uint8_t {
    None = 0u,
    Surface = 1u,
    Terminal = 2u,
};

// Closest-hit owns runtime SHARC queries. Update raygen consumes the published
// surface/terminal event after optixTrace returns.
struct RadianceCacheProxy {
    float3 positionWorld;
    float3 geometryNormalWorld;
    float3 throughput;
    float3 materialDemodulation;
    float3 radianceDirectionWorld;
    float pathRoughness;
    float segmentLength;
    float radianceDirectionWeight;
    uint8_t event;
    uint8_t queryEligible;
};

struct RadiancePRD : CommonPRD {
    bool         print_info = false;
    int          alphaDepth;
    float3       radiance;
    float3       aov[3];
    float3       emission;
    float3       attenuation;
    float3       sssAttenBegin;
    float3       sssDirBegin;
    float3       origin;
    float3       direction;


    // Shared primary-hit guides. RR-specific guides go directly to their
    // pixel buffers and do not travel through every subsequent path segment.
    ushort3 denoiser_albedo {};
    ushort3 denoiser_normal {};
    
    float        minSpecRough;

    float        scatterDistance;

    float        pixel_area;
    float        textureConeWidth=0.f,textureConeSpread=0.f;
    bool         primaryTextureMissing=false;

    float        samplePdf;
    vec3         mask_value;
    
    uint4 record;

    uint8_t      depth;
    uint8_t      max_depth;
    uint8_t      diffDepth;
    uint8_t      hair_depth;
    uint8_t      sssDepth;
    uint8_t      volume_depth;

    bool done         : 1;
    bool __aov__      : 1;
    bool isSS         : 1;
    bool alphaHit     : 1;
    bool fromDiff     : 1; 
    bool denoise      : 1;
    bool sharcQuery   : 1;
    bool oceanReflection : 1;
    uint8_t hit_type  : 4;

    uint8_t _mask_ = EverythingMask;
    uint8_t oceanStratum = 0; // Conditional reflection sample, 0 outside a wave chain.
    // Unwritten on a primary miss. A valid roughness is FP16 in [0, 1].
    static constexpr unsigned short noGuideRoughness = 0xffffu;
    unsigned short rrMaterialRoughness = noGuideRoughness;
    float   _tmin_ = 0.0f;
    float   _tmax_ = FLT_MAX;

    //cihou SS
    vec3 sigma_t {};
    vec3 ss_alpha {};

    uint8_t medium;
    uint8_t curMatIdx=0;

    half3 sigma_t_queue[8];
    half3 ss_alpha_queue[8];
    
    vec3 channelPDF;
    
    float3 geometryNormal;
    RadianceCacheProxy radianceCache;

    __device__ __forceinline__ vec3 sigma_s() {
        return sigma_t * ss_alpha;
    }

    __device__ __forceinline__ void updateAttenuation(float3& multiplier) {
        attenuation *= multiplier;
    }

    __device__ __forceinline__ vec3 extinction() {
        auto idx = min(curMatIdx, 7);
        return half3_to_float3(sigma_t_queue[idx]);
    }

    __device__ int pushMat(vec3 extinction, vec3 ss_alpha = vec3(-1.0f))
    {
        auto cached = this->extinction();
        vec3 d = abs(cached - extinction);
        float c = dot(d, vec3(1,1,1));
        if(curMatIdx<7)
        {
            curMatIdx++;
            sigma_t_queue[curMatIdx] = float3_to_half3(extinction);
            ss_alpha_queue[curMatIdx] = float3_to_half3(ss_alpha);
        }
        return curMatIdx;
    }

    __device__ void readMat(vec3& sigma_t, vec3& ss_alpha) {

        auto idx = min(curMatIdx, 7);

        sigma_t = half3_to_float3(sigma_t_queue[idx]);
        ss_alpha = half3_to_float3(ss_alpha_queue[idx]);
    }

    __device__ int popMat(vec3& sigma_t, vec3& ss_alpha)
    {
        curMatIdx = max(min(--curMatIdx, 7),0);
        sigma_t = half3_to_float3(sigma_t_queue[curMatIdx]);
        ss_alpha = half3_to_float3(ss_alpha_queue[curMatIdx]);
        return curMatIdx;
    }
};

static __forceinline__ __device__ void traceRadiance(
	OptixTraversableHandle handle,
	float3                 ray_origin,
	float3                 ray_direction,
	float                  tmin,
	float                  tmax,
	void                   *prd,
    OptixVisibilityMask    mask=255u)
{
    unsigned int u0, u1;
    packPointer( prd, u0, u1 );

    if(!handle) {
        optixMakeMissHitObject(RAY_TYPE_RADIANCE,ray_origin,ray_direction,tmin,tmax,0.f,OPTIX_RAY_FLAG_DISABLE_ANYHIT);
        optixInvoke(u0,u1);return;
    }

    optixTrace( handle,
            ray_origin, ray_direction,
            tmin, tmax,
            0.0f,                     // rayTime
            (mask),
            OPTIX_RAY_FLAG_DISABLE_ANYHIT,
            RAY_TYPE_RADIANCE,        // SBT offset
            RAY_TYPE_COUNT,           // SBT stride
            RAY_TYPE_RADIANCE,        // missSBTIndex
            u0, u1);
}

static __forceinline__ __device__ void traceRadianceSER(
    OptixTraversableHandle handle,
    float3                 ray_origin,
    float3                 ray_direction,
    float                  tmin,
    float                  tmax,
    void*                  prd,
    OptixVisibilityMask    mask = 255u)
{
    unsigned int u0, u1;
    packPointer(prd, u0, u1);

    if(!handle) {
        optixMakeMissHitObject(RAY_TYPE_RADIANCE,ray_origin,ray_direction,tmin,tmax,0.f,OPTIX_RAY_FLAG_DISABLE_ANYHIT);
        optixInvoke(u0,u1);return;
    }

    optixTraverse(
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax,
        0.0f,                       // rayTime
        mask,
#ifdef ZENO_PLANAR_RADIANCE_ANYHIT
        static_cast<RadiancePRD*>(prd)->depth > 0 ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT,
#else
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
#endif
        RAY_TYPE_RADIANCE,          // SBT offset
        RAY_TYPE_COUNT,             // SBT stride
        RAY_TYPE_RADIANCE,          // missSBTIndex
        u0, u1);

    unsigned int coherence_hint = 0u; // Reserved miss key.
    if (optixHitObjectIsHit()) {
        const auto* rt_data = (const HitGroupData*)optixHitObjectGetSbtDataPointer();
    }
    // optixReorder(coherence_hint, params.ser_material_hint_bits);
    optixReorder();
    optixInvoke(u0, u1);
}

static __forceinline__ __device__ bool traceShadowCheap(
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax,
        void                   *prd,
        OptixVisibilityMask    mask=255u) 
{
    unsigned int u0, u1;
    packPointer( prd, u0, u1 );

    optixTraverse(handle,
            ray_origin, ray_direction,
            tmin, tmax,
            0.0f,  // rayTime
            (mask),
#ifdef ZENO_PLANAR_RADIANCE_ANYHIT
            OPTIX_RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
#else
            OPTIX_RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE,
#endif
            RAY_TYPE_RADIANCE,      // SBT offset
            RAY_TYPE_COUNT,          // SBT stride
            RAY_TYPE_RADIANCE,      // missSBTIndex
            u0, u1);
    
    return !optixHitObjectIsMiss() ;   
}

template<bool BendSun=false>
static __forceinline__ __device__ void traceOcclusion(
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax,
        void                   *prd,
        OptixVisibilityMask    mask=255u)
{
    unsigned int u0, u1;
    packPointer( prd, u0, u1 );

    // Proven opaque CLAS primitives can terminate in traversal hardware.
    // Alpha / graph materials still execute their existing any-hit programs.
    // Enforce any-hit again when authored one-sided opaque rendering is used.
    const auto& materials=params.cluster_materials;
    const unsigned int flags=materials.materials && materials.opaqueShadowFastPath && materials.twoSidedOpaque ?
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : OPTIX_RAY_FLAG_ENFORCE_ANYHIT;

    if(!handle)return;

    auto* shadow=static_cast<ShadowPRD*>(prd);
    while(tmin<tmax) {
        const bool submerged=BendSun && shadow->waterLeg && shadow->sunCandidate;
        float end=tmax;
        // Distant-light samples share the first traversal even if only
        // some samples in this group fall inside the caustic light cone.
        // An opaque character can terminate in any-hit. Avoid probing the
        // whole scene before tracing the same wave visibility ray again.
        if((params.megaSurfaces.count && !params.megaSurfaces.opaqueShadows) ||
           (BendSun && params.water.sunMask && shadow->sunCandidate)) {
            optixTraverse(handle,ray_origin,ray_direction,tmin,tmax,0.f,mask,
                OPTIX_RAY_FLAG_DISABLE_ANYHIT,RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION,u0,u1);
            if(optixHitObjectIsMiss()) {
                // This traversal never sets DISABLE_CLOSESTHIT. Its occlusion
                // miss program leaves visibility untouched, including tint
                // already accumulated along the underwater segment.
                if(!submerged)return;
                // A displaced finite rim can miss the predicted crossing.
                // Retry the original sample with its unmodified light direction.
                shadow->waterLeg=false;
                shadow->attanuation=make_float3(1.f);
                ray_direction=shadow->airDirection;
                tmin=0.f;
                continue;
            }
            const auto* data=reinterpret_cast<const HitGroupData*>(optixHitObjectGetSbtDataPointer());
            // When we already resolved the nearest surface, evaluate its
            // water material here for both straight and refracted samples.
            // This keeps neighboring light samples in the same hit program.
            if(data->shadowClosestHit || (BendSun && data->sunInterface)) {
                shadow->resumeShadowT=-1.f;
                optixInvoke(u0,u1);
                const float t=shadow->resumeShadowT;
                if(t<0.f)return;
                if(submerged && !shadow->sunCandidate) {
                    // The nearest transmitting water hit supplied Fresnel,
                    // tint and caustics. Continue in air from that exact hit.
                    ray_origin+=t*ray_direction;
                    ray_direction=shadow->airDirection;
                    tmin=fmaxf(.00005f,2.e-6f*fmaxf(t,length(ray_origin)));
                } else {
                    const float next=nextafterf(t,tmax);
                    if(!(next>tmin))return;
                    tmin=next;
                }
                continue;
            }
            // Run the normal any-hit code just through this cutout. A
            // transparent sample must not skip the interface behind it.
            if(submerged)end=nextafterf(optixHitObjectGetRayTmax(),tmax);
        }
        optixTrace(handle,ray_origin,ray_direction,tmin,end,0.f,mask,flags,
                   RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION,u0,u1);
        if(!submerged || !(end>tmin) || lengthSquared(shadow->attanuation)==0.f)return;
        tmin=end;
    }
}

template <typename TypePRD = RadiancePRD>
static __forceinline__ __device__ TypePRD* getPRD()
{
    const unsigned int u0 = optixGetPayload_0();
    const unsigned int u1 = optixGetPayload_1();
    return reinterpret_cast<TypePRD*>( unpackPointer( u0, u1 ) );
}


extern "C" {
extern __constant__ Params params;
}

struct Onb
{
  __forceinline__ __device__ Onb(const vec3& normal)
  {
    m_normal = normal;

    if( fabs(m_normal.x) > fabs(m_normal.z) )
    {
      m_binormal.x = -m_normal.y;
      m_binormal.y =  m_normal.x;
      m_binormal.z =  0;
    }
    else
    {
      m_binormal.x =  0;
      m_binormal.y = -m_normal.z;
      m_binormal.z =  m_normal.y;
    }

    m_binormal = normalize(m_binormal);
    m_tangent = cross( m_binormal, m_normal );
  }

  __forceinline__ __device__ void inverse_transform(vec3& p) const
  {
    p = p.x*m_tangent + p.y*m_binormal + p.z*m_normal;
  }

  vec3 m_tangent;
  vec3 m_binormal;
  vec3 m_normal;
};


static __forceinline__ __device__ void cosine_sample_hemisphere(const float u1, const float u2, vec3& p)
{
  // Uniformly sample disk.
  const float r   = sqrtf( u1 );
  const float phi = 2.0f*M_PIf * u2;
  p.x = r * cosf( phi );
  p.y = r * sinf( phi );

  // Project up to hemisphere.
  p.z = sqrtf( fmaxf( 0.0f, 1.0f - p.x*p.x - p.y*p.y ) );
}
