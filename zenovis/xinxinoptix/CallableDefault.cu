#include <optix.h>
#include <cuda/random.h>
#include <cuda/helpers.h>
#include <sutil/vec_math.h>

#include "TraceStuff.h"
#include "zxxglslvec.h"
#include "IOMat.h"
#include "Bevel.h"

// Evaluated only by materials requesting a shoreline attribute. The receiving
// bed and WaterShore map share local X/Z, independent of camera translation.
static __forceinline__ __device__ float3 shoreContact(float3 point) {
    float3 result=make_float3(0.f,0.f,0.f);
    for(unsigned slot=0;slot<params.water.objectCount;++slot) {
        const auto& entry=params.water.objects[slot];
        for(unsigned i=0;i<entry.surfaceCount;++i) {
            const auto& g=entry.surfaces[i].shore;
            if(!g.contact)continue;
            const float u=(point.x-g.x)*g.scale,v=(point.z-g.z)*g.scale;
            if(!(u>=0.f && v>=0.f && u<g.size-1 && v<g.size-1))continue;
            const unsigned x=unsigned(u),y=unsigned(v);
            const auto* p=g.contact+y*g.size+x;
            const auto decode=[](uint2 texel) {
                const unsigned q=texel.x;
                return make_float3(float(q&255u),float((q>>8)&255u),float((q>>16)&255u))*(1.f/255.f);
            };
            const float a=u-x,b=v-y;
            const float3 c=(1.f-b)*((1.f-a)*decode(p[0])+a*decode(p[1]))+
                             b*((1.f-a)*decode(p[g.size])+a*decode(p[g.size+1]));
            result=make_float3(fmaxf(result.x,c.x),fmaxf(result.y,c.y),fmaxf(result.z,c.z));
        }
    }
    return result;
}

//COMMON_CODE
__device__ __forceinline__ vec4 parallaxCall(TriangleInput& attrs, cudaTextureObject_t tex, float2 uv, float2 uvtiling, vec4 h) {

    //attrs.gas;
    let pos = attrs.wldPos + params.cam.eye;
    let v0 = transformPoint(attrs.vertices[0], attrs.objectToWorld) + params.cam.eye;
    let v1 = transformPoint(attrs.vertices[1], attrs.objectToWorld) + params.cam.eye;
    let v2 = transformPoint(attrs.vertices[2], attrs.objectToWorld) + params.cam.eye;

    let vidx = attrs.vertex_idx;
    let uv_ptr = attrs.uvPtr();
    if (uv_ptr == nullptr) return {};
    const auto& uv0 = uv_ptr[vidx.x];
    const auto& uv1 = uv_ptr[vidx.y];
    const auto& uv2 = uv_ptr[vidx.z];

    bool forced_hit = true;
    uint32_t& seed = attrs.seed;
    Onb onb(attrs.objNorm);
    float3 axis[3] = {onb.m_normal, onb.m_binormal, onb.m_tangent};
    auto thisMat = attrs.sbtIdx;

    vec3 barys3 = attrs.barys();
    return parallax2D(tex, uv, uvtiling, barys3,
                        uv0, uv1, uv2, v0, v1, v2,
                        pos, -attrs.V, attrs.N,
                        attrs.isShadowRay, attrs.pOffset, attrs.depth, h, forced_hit);
}

// The callable returns exactly N floats by value. The hit shader owns the
// mapping and can consume different return widths in the same hit group.
#if defined(ZENO_MATERIAL_RESOLVE) || defined(ZENO_MATERIAL_CHANNELS)
template<unsigned N> struct MaterialChannels {
    float lane[N];

    template<unsigned M>
    __forceinline__ __device__ void load(MaterialChannels<M> other) {
        static_assert(M <= N, "channel buffer too small");
        #pragma unroll
        for (unsigned i = 0; i < M; ++i) lane[i] = other.lane[i];
    }

    __forceinline__ __device__ float get(unsigned word) const {
        // The host accepts only finite literals. Reserve 16 non-finite bit
        // patterns for the lane numbers without changing any literal bits.
        return word >= 0xfffffff0u ? lane[word & 15u] : __uint_as_float(word);
    }
};
#endif

#ifdef ZENO_MATERIAL_RESOLVE
static __forceinline__ __device__ MatOutput resolveMaterial(HitGroupData* binding, WrapperInput& attrs) {
#elif defined(ZENO_MATERIAL_CHANNELS)
#ifdef ZENO_CHANNEL_INPUT
extern "C" __device__ ZENO_CHANNEL_TYPE __direct_callable__evalmat(ZENO_CHANNEL_INPUT) {
#else
extern "C" __device__ ZENO_CHANNEL_TYPE __direct_callable__evalmat(cudaTextureObject_t zenotex[], WrapperInput& attrs) {
#endif
#ifndef __FORWARD__
    return {};
#endif
#else
extern "C" __device__ MatOutput __direct_callable__evalmat(cudaTextureObject_t zenotex[], WrapperInput& attrs) {
#endif

    let uniforms = params.d_uniforms;
    let buffers = params.global_buffers;
#ifndef ZENO_CHANNEL_INPUT
    /* MODMA */
    auto att_pos = attrs.wldPos + params.cam.eye;
    const float att_waterFoam = attrs.waterFoam;
    const float att_waterBubbles = attrs.waterBubbles;
    auto att_clr = attrs.clr();
    auto att_uv = attrs.uv();
    auto att_nrm = attrs.N;
    auto att_tang = attrs.T;

    auto att_priIdx = attrs.priIdx;
    auto att_instId = attrs.instId;
    auto att_instIdx = attrs.instIdx;

    auto att_rayLength = attrs.rayLength;
    auto att_isBackFace = attrs.isBackFace;
    auto att_isShadowRay = attrs.isShadowRay;
    const float att_incidence = dot(attrs.V, vec3(attrs.wldNorm));

    vec3 b = normalize(cross(attrs.T, attrs.N));
    vec3 t = normalize(cross(attrs.N, b));
    vec3 n = attrs.N;

    auto att_N        = vec3(0.0f,0.0f,1.0f);
    auto att_T        = vec3(1.0f,0.0f,0.0f);
    auto att_L        = vec3();
    auto att_V        = normalize(vec3(dot(t, attrs.V), dot(b, attrs.V), dot(n, attrs.V)));
    auto att_H        = vec3(0.0f,0.0f,1.0f);
    auto att_NoL      = att_L.z;
    auto att_LoV      = dot(att_L, att_V);
    auto att_reflectance = attrs.reflectance;
    auto att_fresnel  = attrs.fresnel;
    auto att_worldNrm = n;
    auto att_worldTan = t;
    auto att_worldBTn = b;
    auto att_camFront = vec3(params.cam.front);
    auto att_camUp    = vec3(params.cam.up);
    auto att_camRight = vec3(params.cam.right);
#endif

#if defined(__FORWARD__) || defined(ZENO_MATERIAL_RESOLVE)
#ifdef ZENO_MATERIAL_RESOLVE
    const unsigned* materialValues = binding->materialValues;
#elif defined(ZENO_MATERIAL_VALUES)
    const unsigned* materialValues = *reinterpret_cast<const unsigned* const*>(optixGetSbtDataPointer());
#endif
    //GENERATED_BEGIN_MARK

    //GENERATED_END_MARK
#ifdef ZENO_MATERIAL_CHANNELS
    return ZENO_CHANNEL_RESULT;
#endif
#elif !defined(ZENO_MATERIAL_CHANNELS)

    float mat_base = 1.0f;
    vec3 mat_basecolor = vec3(1.0f, 1.0f, 1.0f);
    float mat_roughness = 0.5f;
    float mat_metallic = 0.0f;
    float mat_specular = 0.0f;
    float mat_specularTint = 0.0f;
    float mat_anisotropic = 0.0f;
    float mat_anisoRotation = 0.0f;

    float mat_subsurface = 0.0f;
    vec3  mat_sssParam = vec3(0.0f,0.0f,0.0f);
    float  mat_sssScale = 1.0f;
    vec3  mat_sssColor = vec3(0.0f,0.0f,0.0f);
    float mat_scatterDistance = 0.0f;
    bool mat_scatterStep = false;
    
    float mat_sheen = 0.0f;
    float mat_sheenTint = 0.0f;

    float mat_clearcoat = 0.0f;
    float mat_clearcoatRoughness = 0.0f;
    float mat_clearcoatIOR = 1.5f;
    float mat_opacity = 0.0f;

    float mat_specTrans = 0.0f;
    vec3 mat_transColor = vec3(1.0f,1.0f,1.0f);
    vec3 mat_transTint = vec3(1.0f,1.0f,1.0f);
    float mat_transTintDepth = 0.0f;
    float mat_ior = 1.0f;

    float mat_diffraction = 0.0f;
    vec3  mat_diffractColor = vec3(0.0f);

    bool mat_flatness = false;
    bool mat_thin = false;
    bool mat_doubleSide = false;
    float mat_smoothness = 0.0f;
    vec3  mat_normal = vec3(0.0f, 0.0f, 1.0f);
    float mat_emissionIntensity = float(0);
    vec3 mat_emission = vec3(1.0f, 1.0f, 1.0f);
    bool mat_emissionOnly = false;
    bool mat_shadowReceiver = false;
    float mat_shadowTerminatorOffset = 0.0f;
    bool mat_isHair = false;
    float mat_HairRough2 = 1.0f;
    float mat_FurCoat = 0.0f;
    
    bool sssFxiedRadius = false;
    float mat_F0 = 0.04;

#endif // _FALLBACK_

#ifndef ZENO_MATERIAL_CHANNELS
    MatOutput mats{};
    /* MODME */
    mats.basecolor = mat_base * mat_basecolor;
    mats.roughness = clamp(mat_roughness, 0.01, 0.99);
    mats.metallic = clamp(mat_metallic, 0.0f, 1.0f);
    mats.specular = mat_specular;
    mats.specularTint = mat_specularTint;
    mats.anisotropic = clamp(mat_anisotropic, 0.0f, 1.0f);
    mats.anisoRotation = clamp(mat_anisoRotation, 0.0f, 1.0f);

    mats.subsurface = mat_subsurface;
    mats.sssColor = clamp(mat_sssColor,vec3(0.01f),vec3(0.99f));
    mats.sssParam = max(mat_sssParam * mat_sssScale, vec3(0.0001f));
    mats.scatterDistance = max(0.0f,mat_scatterDistance);
    mats.scatterStep = mat_scatterStep;

    mats.sheen = mat_sheen;
    mats.sheenTint = mat_sheenTint;

    mats.clearcoat = max(mat_clearcoat, 0.0f);
    mats.clearcoatRoughness = clamp(mat_clearcoatRoughness, 0.01, 0.99);
    mats.clearcoatIOR = mat_clearcoatIOR;
    
    mats.specTrans = clamp(mat_specTrans, 0.0f, 1.0f);
    mats.transColor = mat_transColor;
    mats.transTint = mat_transTint;
    mats.transTintDepth = max(0.0f,mat_transTintDepth);
    mats.ior = max(0.0f,mat_ior);

    mats.diffraction = clamp(mat_diffraction, 0.0f, 1.0f);
    mats.diffractColor = clamp(mat_diffractColor, vec3(0.0f), vec3(1.0f));

    mats.opacity = mat_opacity;
    mats.emission = mat_emissionIntensity * mat_emission;

    mats.flatness = mat_flatness;
    mats.isHair = mat_isHair;
    mats.thin = mat_thin;
    mats.doubleSide = mats.isHair || mat_doubleSide;
    mats.shadowReceiver = mat_shadowReceiver;
    mats.emissionOnly = mat_emissionOnly;
    mats.shadowTerminatorOffset = mat_shadowTerminatorOffset;

    mats.smoothness = mat_smoothness;
    mats.sssFxiedRadius = sssFxiedRadius;
    mats.hair_rough2 = mat_HairRough2;
    mats.m0_rough = 1.0f - mat_FurCoat;
    mats.F0 = mat_F0;

    const bool has_nrm = mat_normal != vec3{0,0,1};
    if (mat_smoothness < 1.0f) {
        mats.nrm = attrs.interpNorm(mat_smoothness);
    } else {
        mats.nrm = attrs.N;
    }

    if (mats.doubleSide || mats.thin) {
        mats.nrm = faceforward( mats.nrm, attrs.V, mats.nrm );
    }

if (mats.nrm != n) {
    n = mats.nrm;
    b = cross(t, n);
    t = cross(n, b);
}

    if (has_nrm) { // has input from node graph
        float c = abs(dot(att_V,att_N));
        mat_normal = mix(vec3(0,0,1),mat_normal,c);
        n = mat_normal.x * t + mat_normal.y * b + mat_normal.z * n;
        b = cross(t, n);
        t = cross(n, b);
    }
    attrs.B = b;
    attrs.T = t;
    mats.nrm = n;
    return mats;
#endif
}
