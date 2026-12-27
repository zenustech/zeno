#include <optix.h>
#include <cuda/random.h>
#include <cuda/helpers.h>

#include <sutil/vec_math.h>
#include "optixPathTracer.h"

#include "TraceStuff.h"
#include "DlssReflectance.h"
#include "DlssReflection.h"
#include "zxxglslvec.h"

#include "IOMat.h"
#include "Light.h"

#include "DisneyBRDF.h"
#include "DisneyBSDF.h"
#if !defined(ZENO_SHADER_MNEE) || ZENO_SHADER_MNEE
#include "Mnee.h"
#endif
#include "SharcDevice.h"
#include "ClusterMaterialShader.h"
#include "WaterGeometry.h"
#if defined(ZENO_MESH_RAIN) || defined(ZENO_MESH_SNOW)
#define ZENO_MESH_WEATHER 1
#include "SnowAccumulation.h"
#ifdef ZENO_MESH_SNOW
#include "SnowBreakup.h"
#endif
#endif
#ifdef ZENO_WATER_CAUSTICS
#include "WaterCaustics.h"
#endif
#ifdef ZENO_WATER_REFLECTION
#include "WaterReflection.h"
#endif
#include "MegaSurfaceGeometry.h"
#include "ShadingNormal.h"

#include <OptiXToolkit/ShaderUtil/SelfIntersectionAvoidance.h>

#ifndef __CUDACC_RTC__
#define _P_TYPE_ 0
#endif

#if (_P_TYPE_==2)
#include "Curves.h"
#endif

__inline__ __device__ bool isBadVector(const vec3& vector) {

    bool bad = !isfinite(vector[0]) || !isfinite(vector[1]) || !isfinite(vector[2]);
    return bad? true : lengthSquared(vector) == 0.0f;
}

__inline__ __device__ bool isBadVector(const float3& vector) {
    return isBadVector(reinterpret_cast<const vec3&>(vector));
}

__inline__ __device__ float3 zenoSharcMaterialDemodulation(const MatOutput& material, const SharcLaunchParameters& launch)
{
    if (launch.materialDemodulation == 0u) {
        return make_float3(1.0f);
    }

    const float metallic = fminf(fmaxf(material.metallic, 0.0f), 1.0f);
    const float transmission = fminf(fmaxf(material.specTrans, 0.0f), 1.0f);
    const float specular = fminf(fmaxf(material.specular, 0.0f), 1.0f);
    const vec3 baseColor = clamp(material.basecolor, vec3(0.0f), vec3(1.0f));
    const vec3 diffuseAlbedo = baseColor * ((1.0f - metallic) * (1.0f - transmission));
    const vec3 specularF0 = mix(vec3(0.04f * specular), baseColor, metallic);
    const vec3 specularFAvg = specularF0 + (vec3(1.0f) - specularF0) * (1.0f / 21.0f);
    const float specularLuminance = 0.2126f * specularFAvg.x + 0.7152f * specularFAvg.y + 0.0722f * specularFAvg.z;
    const vec3 demodulation = max(diffuseAlbedo, vec3(0.05f)) +
        max(specularF0, vec3(0.02f)) * specularLuminance;
    return make_float3(demodulation.x, demodulation.y, demodulation.z);
}

extern "C" __global__ void __closesthit__shadow_opaque()
{
#if defined(ZENO_WATER_ONLY)
    waterGeometry::recordHit(false);
#endif
    auto prd=getPRD<ShadowPRD>();
    prd->radiance=make_float3(0.f);
    prd->attanuation=make_float3(0.f);
}

template<bool ClosestHit> __forceinline__ __device__ void ignoreShadowIntersection(ShadowPRD* prd) {
    if constexpr(ClosestHit)prd->resumeShadowT=optixGetRayTmax();
    else optixIgnoreIntersection();
}
template<bool ClosestHit> __forceinline__ __device__ void stopShadowIntersection(ShadowPRD* prd) {
    if constexpr(ClosestHit)prd->resumeShadowT=-1.f;
    else optixTerminateRay();
}

// Structured surfaces share material and hit handling. The geometry adapters
// retain their native data, including the full wave field at the water hit.
#if (defined(ZENO_CLAS_ONLY) + defined(ZENO_WATER_ONLY) + defined(ZENO_MEGA_SURFACE_ONLY)) > 1
#error Select only one Mega Geometry variant
#endif
#if defined(ZENO_WATER_ONLY) || defined(ZENO_MEGA_SURFACE_ONLY)
constexpr bool structuredHit = true;
#else
constexpr bool structuredHit = false;
#endif

namespace structuredGeometry {
#if defined(ZENO_WATER_ONLY)
namespace decoder = waterGeometry;
constexpr bool water = true;
#else
namespace decoder = megaSurfaceGeometry;
constexpr bool water = false;
#endif

using decoder::debug;
__forceinline__ __device__ void motionHit(SurfaceMotionHit& hit,float3 point,unsigned transform,const float2* uv) {
#if defined(ZENO_WATER_ONLY)
    decoder::motionHit(hit,point,transform,uv);
#else
    decoder::motionHit(hit,point,transform);
#endif
}

__forceinline__ __device__ void attributes(MatInput& attrs, float2* uv, bool shadow, float3* variance=nullptr, float footprint=0.f, float2* foamSlope=nullptr, float* crestLight=nullptr, zeno_water_device::IceSample* ice=nullptr)
{
#if defined(ZENO_WATER_ONLY)
    decoder::attributes(attrs, uv, variance, footprint, foamSlope, crestLight, ice);
#else
    decoder::attributes(attrs, uv);
#endif
    // Character shadows use mesh winding. Water uses the wave normal to
    // identify the incident medium for both shadow and radiance rays.
    if ((!shadow || water) && dot(attrs.wldNorm, static_cast<float3>(attrs.N)) < 0.f) {
        attrs.objNorm = -attrs.objNorm;
        attrs.wldNorm = -attrs.wldNorm;
    }
}

__forceinline__ __device__ void normals(const MatInput& attrs, float3& a, float3& b, float3& c)
{
    if constexpr (water) {
        a = waterGeometry::normal(attrs.vertices[0],nullptr,0);
        b = waterGeometry::normal(attrs.vertices[1],nullptr,1);
        c = waterGeometry::normal(attrs.vertices[2],nullptr,2);
    } else {
        megaSurfaceGeometry::normals(a, b, c);
    }
}
} // namespace structuredGeometry

#ifdef ZENO_MATERIAL_RESOLVE
using SurfaceInput = WrapperInput;
#else
using SurfaceInput = MatInput;
#endif

static __forceinline__ __device__ MatOutput surfaceMaterial(
    HitGroupData* data, SurfaceInput& attrs,
    float coneWidth, float coneSpread, bool* missing = nullptr)
{
#ifdef ZENO_MATERIAL_RESOLVE
    return resolveMaterial(data, attrs);
#else
#ifndef ZENO_GRAPH_MATERIALS_ONLY
    if (structuredHit && !structuredGeometry::water && megaSurfaceGeometry::sourceMaterial()) {
        return megaSurfaceGeometry::evaluate(attrs, coneWidth + optixGetRayTmax() * coneSpread, missing);
    }
#endif
    return optixDirectCall<MatOutput, cudaTextureObject_t[], MatInput&>(
        data->dc_index, data->textures, attrs);
#endif
}

static __forceinline__ __device__ bool indexedClusterHit()
{
#if defined(ZENO_CLAS_ONLY)
    return true;
#elif _P_TYPE_ != 0 || defined(ZENO_WATER_ONLY) || defined(ZENO_MEGA_SURFACE_ONLY) || defined(ZENO_GRAPH_MATERIALS_ONLY)
    return false;
#else
    return params.cluster_data && optixGetClusterId() != OPTIX_CLUSTER_ID_INVALID;
#endif
}

// Constant-fold both hit programs for additive mesh bindings. Other geometry
// types keep their existing runtime switch and the same material graph ABI.
static __forceinline__ __device__ bool additiveLayer(const HitGroupData* data)
{
#ifdef ZENO_ADDITIVE_ONLY
    return true;
#else
    return data->additiveEmission;
#endif
}

template<bool ClosestHit>
__forceinline__ __device__ void evaluateShadowCutout()
{
#if defined(ZENO_WATER_ONLY)
    // Traversal can visit a shadow candidate behind the eventual blocker.
    // Keep its waves current without requesting camera-space tessellation.
    waterGeometry::recordHit(false);
#endif
    auto rt_data = (HitGroupData*)optixGetSbtDataPointer();

    auto prd = getPRD<ShadowPRD>();
    prd->radiance = make_float3(0,0,0);
#if defined(ZENO_MEGA_SURFACE_ONLY)
    if (params.megaSurfaces.opaqueShadows) {
        prd->attanuation = {};
        stopShadowIntersection<ClosestHit>(prd);
        return;
    }
#endif
    if (indexedClusterHit()) {
        if(params.cluster_materials.materials) {
            const float footprint=prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread;
            const float coverage=clusterMaterial::shadowCoverage(footprint);
            if(coverage<=0.f||(coverage<1.f&&rnd(prd->seed)>=coverage)){ignoreShadowIntersection<ClosestHit>(prd);return;}
        }
        prd->attanuation={};stopShadowIntersection<ClosestHit>(prd);return;
    }
    if (additiveLayer(rt_data)) {
        ignoreShadowIntersection<ClosestHit>(prd);
        return;
    }
    bool opaque = rt_data->opacity == +1.0f;
    bool useomm = rt_data->opacity == -1.0f;

    auto skip = opaque;
    if (useomm) {
        skip |= prd->depth <= 1 && rt_data->binaryShadowTestDirectRay;
        skip |= prd->depth >= 2 && rt_data->binaryShadowTestIndirectRay;
    }
    if (skip) {
            prd->attanuation = {};
            stopShadowIntersection<ClosestHit>(prd);
            return;
    }

    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint               primIdx = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    SurfaceInput attrs {};
    zeno_water_device::IceSample ice{};
    float2 proceduralUVs[3];
    attrs.ptype = optixGetPrimitiveType();
    attrs.gas = gas;
    attrs.priIdx = primIdx;
    attrs.sbtIdx = sbtGASIndex;
    attrs.instId = dlssOriginalInstanceId(params.dlss.instances,params.dlss.enabled?params.dlss.instanceCount:0,gas,optixGetInstanceId());
    attrs.instIdx = optixGetInstanceIndex();
    attrs.rayLength = optixGetRayTmax();
    attrs.isBackFace = optixIsBackFaceHit();
    attrs.seed = prd->seed;
    attrs.V=-ray_dir;attrs.ray=ray_dir;attrs.depth=prd->depth;

    float3& objPos = attrs.objPos;
    float3& objNorm = attrs.objNorm;
    float3& wldPos = attrs.wldPos;
    float3& wldNorm = attrs.wldNorm;

    float3 shadingNorm;

    optixGetObjectToWorldTransformMatrix((float*)attrs.objectToWorld);
    optixGetWorldToObjectTransformMatrix((float*)attrs.worldToObject);

#if (_P_TYPE_==2)

#elif (_P_TYPE_==1)
    float4 q;
    optixGetSphereData(&q);
    wldPos = P;
    objPos = transformPoint(wldPos,attrs.worldToObject);

    float3& _center_object_ = *(float3*)&q;

    objNorm  = ( objPos - _center_object_ ) / q.w;
    wldNorm  = normalize(transformNormal(objNorm,attrs.worldToObject));

    wldNorm = faceforward( wldNorm, -ray_dir, wldNorm );
#else

    float3 _vertices_[3];
    attrs.vertices = _vertices_;
    const float3& v0 = _vertices_[0];
    const float3& v1 = _vertices_[1];
    const float3& v2 = _vertices_[2];
    if (structuredHit) optixGetTriangleVertexData(_vertices_);
    else optixGetTriangleVertexData( gas, primIdx, sbtGASIndex, 0, _vertices_);

    float2 barys = optixGetTriangleBarycentrics();
    objPos = interp(barys, v0, v1, v2);
    objNorm = normalize(cross(v1-v0, v2-v0));

    wldPos = transformPoint(objPos,attrs.objectToWorld);
    wldNorm = transformNormal(objNorm,attrs.worldToObject);
    wldNorm = normalize(wldNorm);

    attrs.barys2 = barys;
    if constexpr (structuredHit) {
        structuredGeometry::attributes(attrs, proceduralUVs, true, nullptr, 0.f, nullptr, nullptr, &ice);
    } else {
        let gas_ptr = (void**)optixGetGASPointerFromHandle(gas);
        let idx_ptr = reinterpret_cast<uint3*>(  *(gas_ptr-1) );
        attrs.vertex_idx = idx_ptr[primIdx];
        attrs.N = reinterpret_cast<TriangleInput&>(attrs).interpNorm();
        attrs.T = reinterpret_cast<TriangleInput&>(attrs).interpTang();
    }
#endif

    attrs.isShadowRay = true;
    MatOutput mats = surfaceMaterial(rt_data, attrs, prd->textureConeWidth, prd->textureConeSpread);
    waterGeometry::iceMaterial<true>(mats,ice,attrs,prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread);
    shadingNorm = mats.nrm;
    shadingNorm = faceforward( shadingNorm, -ray_dir, shadingNorm );

    if(mats.shadowReceiver) {
        ignoreShadowIntersection<ClosestHit>(prd);
        return;
    }

    // Structured surface shadows use the bound material's transmission.
    // Refraction is handled by radiance rays.
    const float transmission=fminf(fmaxf(mats.specTrans,0.f),1.f)*(1.f-fminf(fmaxf(mats.metallic,0.f),1.f));
    if(structuredHit && transmission>0.f) {
        const float ior=fmaxf(mats.ior,1.e-4f);
        const float directionNormal=dot(normalize(ray_dir),attrs.wldNorm);
        const auto incident=prd->waterLeg && structuredGeometry::water?prd->airDirection:normalize(ray_dir);
        const float cosine=fminf(1.f,fabsf(dot(incident,static_cast<float3>(mats.nrm))));
        // Sky visibility uses the external light direction, even when traced
        // from the seafloor. Treating it as an internal ray falsely applies
        // total internal reflection to sunlight on the front of each breaker.
        const bool skyThroughWater=structuredGeometry::water && prd->maxDistance==FLT_MAX;
        const float eta=directionNormal>0.f && !skyThroughWater?ior:1.f/ior;
        const float f0=pbrt::Sqr((ior-1.f)/(ior+1.f));
        const float fresnel=f0+(1.f-f0)*powf(1.f-cosine,5.f);
        float interfaceTransmission=eta*eta*(1.f-cosine*cosine)>1.f?0.f:transmission*(1.f-fresnel);
        const float alpha=fminf(fmaxf(mats.opacity,0.f),1.f);
#ifdef ZENO_WATER_CAUSTICS
        // Only the transmitted part of the sun sample can be focused.
        // Preserve true blockers, alpha holes and the existing Fresnel term.
        if (prd->sunCandidate && rt_data->waterOptics.strength>0.f &&
            directionNormal>0.f && !mats.thin && interfaceTransmission>0.f && alpha<1.f) {
            const float c=waterCaustics::sunlight(rt_data->waterOptics,attrs,*prd,ior,mats.roughness);
            interfaceTransmission*=c;
            if(c!=1.f || prd->waterLeg)prd->sunCandidate=false;
        }
#endif
        const vec3 through=vec3(alpha)+(1.f-alpha)*interfaceTransmission*clamp(mats.transColor,vec3(0.f),vec3(1.f));
        prd->attanuation*=through;
        if(fmaxf(through.x,fmaxf(through.y,through.z))<=0.f)stopShadowIntersection<ClosestHit>(prd);
        else ignoreShadowIntersection<ClosestHit>(prd);
        return;
    }

    //end of material computation
    //mats.metallic = clamp(mats.metallic,0.01, 0.99);
    //mats.roughness = clamp(mats.roughness, 0.01f,0.99f);

    auto opacity = mats.opacity;

    //opacity = clamp(opacity, 0.0f, 0.99f);
    // Stochastic alpha test to get an alpha blend effect.
    if (opacity >0.99f) // No need to calculate an expensive random number if the test is going to fail anyway.
    {
        ignoreShadowIntersection<ClosestHit>(prd);
        return;
    }
    else
    {
        //roll a dice
        float p = rnd(prd->seed);

        float skip = opacity;
        #if (_P_TYPE_==1)
            if (optixIsFrontFaceHit()) {
                skip *= opacity;
            }
        #endif

        if (p < skip){
            ignoreShadowIntersection<ClosestHit>(prd);
            return;
        }else{
          if(mats.isHair)
          {
             vec3 extinction = exp( - DisneyBSDF::CalculateExtinction(mats.sssParam,1.0f) );
             if(p<min(min(extinction.x, extinction.y), extinction.z))
             {
               ignoreShadowIntersection<ClosestHit>(prd);
               return;
             }
          }
        }

        prd->attanuation = vec3(0);
        stopShadowIntersection<ClosestHit>(prd);
        return;
    }
}

extern "C" __global__ void __anyhit__shadow_cutout(){evaluateShadowCutout<false>();}
#if _P_TYPE_ == 1
// Keep the constant-alpha program free of material calls and transform-list
// queries. A branch in the general any-hit still permits speculative loads.
extern "C" __global__ void __anyhit__sphere_alpha()
{
    auto* prd = getPRD<ShadowPRD>();
    prd->radiance = make_float3(0.f);
    const float alpha = reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer())->shadowTransparency;
    if (alpha > 0.f && (alpha > .99f || rnd(prd->seed) < (optixIsFrontFaceHit() ? alpha * alpha : alpha))) {
        optixIgnoreIntersection();
        return;
    }
    prd->attanuation = {};
    optixTerminateRay();
}
#endif
#if defined(ZENO_MEGA_SURFACE_ONLY) || defined(ZENO_WATER_CAUSTICS)
extern "C" __global__ void __closesthit__shadow_material(){evaluateShadowCutout<true>();}
#endif

static __inline__ __device__
vec3 projectedBarycentricCoord(vec3 p, vec3 q, vec3 u, vec3 v)
{
    vec3 n = cross(u,v);
    float a = 1.0f / dot(n,n);
    vec3 w = p - q;
    vec3 o;
    o.z = dot(cross(u,w),n) * a;
    o.y = dot(cross(w,v),n) * a;
    o.x = 1.0 - o.y - o.z;
    return o;
}

static __inline__ __device__
vec3 bezierOffset(vec3 P, vec3 A, vec3 B, vec3 C, vec3 nA, vec3 nB, vec3 nC, vec3 uvw)
{
    vec3 tmpu = P - A, tmpv = P - B, tmpw = P - C;
    float dotu = min(0.0, dot(tmpu, nA));
    float dotv = min(0.0, dot(tmpv, nB));
    float dotw = min(0.0, dot(tmpw, nC));
    tmpu = tmpu - dotu*nA;
    tmpv = tmpv - dotv*nB;
    tmpw = tmpw - dotw*nC;
    return uvw.x*tmpu + uvw.y*tmpv + uvw.z*tmpw;
}

static __forceinline__ __device__
vec3 FMA(vec3 a, vec3 b, vec3 c) {
    return {
        fmaf(a.x, b.x, c.x),
        fmaf(a.y, b.y, c.y),
        fmaf(a.z, b.z, c.z)
    };
    //return a * b + c;
};

#if defined(ZENO_MESH_WEATHER)
namespace weather {
// The scalar lerp overload available in some NVRTC variants takes integer
// endpoints. Keep coverage, roughness and noise in floating point.
static __forceinline__ __device__ float blend(float a,float b,float t) {
    return fmaf(t,b-a,a);
}
// A particle needs a single landing height. Shading instead filters the
// visibility of the receiver plane, so a step does not leave a square
// dry patch on the higher tread or project a hard grid onto the ground.
static __forceinline__ __device__ float exposure(const zeno_water_device::WeatherMap& map,
                                                 float3 point,float3 normal) {
    using Map=zeno_water_device::WeatherMap;
    const float x=(point.x-map.left)*Map::scale,z=(point.z-map.back)*Map::scale;
    if(!(x>=0.f && z>=0.f && x<Map::side-1 && z<Map::side-1))return 0.f;
    const int i=int(x),j=int(z);
    const auto* h=map.heights+i+j*Map::side;
    const float u=x-i,v=z-j;
    const float dx=normal.x/Map::scale,dz=normal.z/Map::scale;
    const float origin=point.y*normal.y+u*dx+v*dz;
    auto visible=[&](float height,float plane) {
        if(height==Map::empty)return 0.f;
        // Allow for the footprint straddling a crease. A sub-cell bias
        // makes adjoining terrain triangles shadow each other in a grid.
        const float separation=(height*normal.y-plane)*Map::scale;
        return zeno_water_device::rain::fade(2.4f-separation);
    };
    return blend(blend(visible(h[0],origin),visible(h[1],origin-dx),u),
                 blend(visible(h[Map::side],origin-dz),visible(h[Map::side+1],origin-dx-dz),u),v);
}
// Radially weighted simplex gradients. A separable value interpolant has
// zero derivative along every cell boundary, visible in smooth reflections.
static __forceinline__ __device__ float3 relief(float x,float z,float c,float s) {
    const float u=c*x+s*z,v=c*z-s*x;
    constexpr float skew=.366025404f,unskew=.211324865f;
    const float p=u+(u+v)*skew,q=v+(u+v)*skew;
    const int i=__float2int_rd(p),j=__float2int_rd(q);
    const float f=p-i,g=q-j;
    const float a=f-unskew*(f+g),b=g-unskew*(f+g);
    const unsigned h=unsigned(i)*0x85ebca6bu+unsigned(j)*0xc2b2ae35u;
    auto sample=[](unsigned key,float dx,float dz) {
        const float weight=fmaxf(.5f-dx*dx-dz*dz,0.f);
        const float w3=weight*weight*weight;
        float sn,cs;
        __sincosf(zeno_water_device::rain::hash(key)*(6.28318531f/4294967296.f),&sn,&cs);
        const float proj=cs*dx+sn*dz;
        return w3*make_float3(weight*proj,weight*cs-8.f*proj*dx,weight*sn-8.f*proj*dz);
    };
    const float3 sum=sample(h,a,b)+sample(h+(a>b?0x85ebca6bu:0xc2b2ae35u),
        a+unskew-float(a>b),b+unskew-float(a<=b))+
        sample(h+0x85ebca6bu+0xc2b2ae35u,a+2.f*unskew-1.f,b+2.f*unskew-1.f);
    const float scale=12.f*rsqrtf(c*c+s*s);
    return make_float3(.5f+39.f*sum.x,(c*sum.y-s*sum.z)*scale,(s*sum.y+c*sum.z)*scale);
}

// Fit a local surface from a continuous radial footprint. Low steps
// round the edge, but a roof several metres above must never pull up the
// snow beneath it. The weight and its derivative both vanish at the rim.
static __forceinline__ __device__ float3 drape(const zeno_water_device::WeatherMap& map,
                                              float3 point,float3 normal) {
    using Map=zeno_water_device::WeatherMap;
    const float x=(point.x-map.left)*Map::scale,z=(point.z-map.back)*Map::scale;
    const int i=__float2int_rn(x),j=__float2int_rn(z);
    if(i<2 || j<2 || i>=Map::side-2 || j>=Map::side-2)return normal;
    float2 slope={};
    float xx=0.f,xz=0.f,zz=0.f;
    // Fit departures from the triangle plane. A straight incline can span
    // several cells in height and must not be clamped like a vertical drop.
    const float2 plane=make_float2(normal.x,normal.z)/fmaxf(.22f,normal.y);
    #pragma unroll 1
    for(int row=-2;row<=2;++row) {
        const auto* h=map.heights+i+(j+row)*Map::side;
        #pragma unroll
        for(int col=-2;col<=2;++col) {
            const float dx=i+col-x,dz=j+row-z;
            const float a=fmaxf(0.f,1.f-.16f*(dx*dx+dz*dz));
            const float expected=-plane.x*dx-plane.y*dz;
            const float delta=(h[col]-point.y)*Map::scale-expected;
            const float rim=zeno_water_device::rain::fade((2.7f-fabsf(delta))*.58f);
            const float dh=expected+blend(-1.25f,fminf(1.35f,fmaxf(-1.35f,delta)),rim);
            const float w=a*a*a;
            slope.x+=dx*dh*w;
            slope.y+=dz*dh*w;
            xx+=dx*dx*w;
            xz+=dx*dz*w;
            zz+=dz*dz*w;
        }
    }
    // Solve both components of the fitted plane. A single normalization
    // made the normal oscillate at the grid pitch even on a flat incline.
    return normalize(make_float3(xz*slope.y-zz*slope.x,xx*zz-xz*xz,xz*slope.x-xx*slope.y));
}

// Only the youngest, smallest rings survive on a thin film. A 10 cm radius
// fits in the four closest cells. Use the same space and clock as meshImpact.
static __forceinline__ __device__ float2 rings(const zeno_water_device::Rain& events,float x,float z) {
    using namespace zeno_water_device;
    const float gx=x/Rain::cell,gz=z/Rain::cell;
    const int ix=__float2int_rd(gx-.5f),iz=__float2int_rd(gz-.5f);
    float2 slope={};
    #pragma unroll 1
    for(int k=0;k<4;++k) {
        const int i=ix+(k&1),j=iz+(k>>1);
        #pragma unroll 1
        for(unsigned lane=0;lane<events.density;++lane) {
            rain::Event e;
            if(!rain::event<false>(events,i,j,lane,e))continue;
            const float age=e.age*events.cycleSeconds;
            if(age>=.32f)continue;
            const auto impact=rain::impact<false>((gx-i-e.x)*Rain::cell,
                                                  (gz-j-e.z)*Rain::cell,age,e.diameter);
            const float strength=e.weight*rain::fade((.32f-age)*8.f);
            slope.x+=strength*impact.y;
            slope.y+=strength*impact.z;
        }
    }
    return slope;
}

// The deposited field belongs to the receiver, not to the camera-visible
// cut. Transform both the support test and the fitted normal for instances.
static __forceinline__ __device__ bool deposit(float3 world,bool raised,float3& base,
                                               float& depth,float& below,float& shelter,float& cut,float& rise) {
    const auto& scene=params.megaSurfaces;
    float best=0.f;
    for(unsigned i=0;i<scene.snowCount;++i) {
        const auto& placement=scene.snow[i];
        const auto* m=placement.worldToField;
        auto coord=[&](int k) {
            return m[k]*world.x+m[k+1]*world.y+m[k+2]*world.z+m[k+3];
        };
        const float y=coord(4);
        const auto s=zeno_water_device::accumulation::surfaceSample(
            placement.field,coord(0),y,coord(8),raised);
        shelter=fmaxf(shelter,s.shelter);
        if(s.weight<=best)continue;
        best=s.weight;
        below=s.height-y;
        depth=s.depth;
        cut=s.cut;
        rise=s.rise;
        base=normalize(make_float3(m[4]-s.dx*m[0]-s.dz*m[8],
                                   m[5]-s.dx*m[1]-s.dz*m[9],
                                   m[6]-s.dx*m[2]-s.dz*m[10]));
        if(best>=.9999f)break;
    }
    return best>0.f;
}

#ifdef ZENO_MESH_SNOW
// Both the raised sheet and its feathered receiver use the same optical
// depth, contact field and crystal coordinates. No camera-relative noise.
static __forceinline__ __device__ void snowFinish(MatOutput& mat,DisneyBSDF::SnowResponse& response,
        float3 p,float3 base,float depth,float rise,float cut,float cover,float footprint,
        float3 clumps,float3 fine,const SurfaceInput& attrs,bool moving) {
    using zeno_water_device::rain::fade;
    if(cover<=0.f)return;
    // Rise is the remaining physical thickness. The feathered fringe has
    // no raised geometry and uses the underlying deposit for its optics.
    const float thickness=fmaxf(depth,rise);
    const float strain=fmaxf(0.f,cut)/fmaxf(.008f,rise+cut);
    const float packed=fade(1.5f*strain);
    const float ice=fade(3.6f*(strain-.64f));
    const float loose=fade(-cut*180.f);
    response.scatter=cover*fade(thickness*24.f)*(.64f-.30f*packed-.25f*ice);
    if(cut>0.f) {
        // Compaction closes air gaps. Only the most compressed contact
        // patches approach a polished crust, never the entire footprint.
        const float a=cover*packed,b=cover*ice;
        mat.roughness=blend(mat.roughness,.53f+.10f*(clumps.x-.5f),a);
        mat.roughness=blend(mat.roughness,.27f+.08f*(clumps.x-.5f),b);
        mat.specular=blend(mat.specular,.94f,a);
        mat.sheen=blend(mat.sheen,.025f,a);
        mat.basecolor=vec3(mat.basecolor)*(vec3(1.f)-vec3(.075f,.055f,.028f)*a-vec3(.15f,.11f,.058f)*b);
    }
    const float grazing=fabsf(dot(base,optixGetWorldRayDirection()));
    const float width=footprint*rsqrtf(fmaxf(.10f,grazing));
    const float resolve=fade(1.55f-475.f*width);
    if(resolve<=0.f)return;
    // Break the shoulders into crumbs while keeping the tread floor smooth.
    // Modulate a finer band by the larger clumps to interrupt the fissures.
    const float rim=(loose+4.f*packed*(1.f-packed))*fade(2.8f*clumps.x-.35f);
    const float3 grit=relief(p.x+.0014f*fine.x,p.z-.0011f*clumps.x,-298.f,167.f);
    const float split=fade(1.f-6.f*fabsf(fine.x-.5f))*(.5f+clumps.x);
    const float grain=cover*resolve;
    const float3 bump=grit*(.096f*(1.f-.78f*packed)+rim*(.21f+.21f*split))
                     +fine*(rim*split*(fine.x-.5f)*4.f);
    float3 slope=make_float3(bump.y,0.f,bump.z);
    if(moving)slope=transformNormal(slope,attrs.worldToObject);
    const float3 n=mat.nrm;
    mat.nrm=vec3(normalize(n+grain*(slope-n*dot(slope,n))));
    mat.basecolor=vec3(mat.basecolor)*(1.f+grain*((.036f+.17f*rim)*(grit.x-.5f)-.16f*rim*split));

    // Sub-millimetre facets inside jittered 4 mm cells. Widen their support
    // by the projected pixel footprint and conserve the integrated glint.
    // The support never reaches a cell edge, so a single hash suffices.
    const float u=219.f*p.x+105.f*p.z,v=219.f*p.z-105.f*p.x;
    const int i=__float2int_rd(u),j=__float2int_rd(v);
    const unsigned key=zeno_water_device::rain::hash(unsigned(i)*0x85ebca6bu+unsigned(j)*0xc2b2ae35u);
    const float dx=u-i-.29f-float(key & 255u)*(.42f/255.f);
    const float dz=v-j-.29f-float((key>>8)&255u)*(.42f/255.f);
    const float core=.008f+.012f*__saturatef(fine.x);
    const float support=fminf(.082f,core+width*width*15000.f);
    const float area=fade(1.f-(dx*dx+dz*dz)/support);
    if(area>0.f) {
        float3 tilt=make_float3(float((key>>16)&255u)-127.5f,0.f,float(key>>24)-127.5f)*.0075f;
        if(moving)tilt=transformNormal(tilt,attrs.worldToObject);
        response.facet=normalize(base+(tilt-base*dot(tilt,base)));
        response.sparkle=1.45f*grain*area*(core/support)*(1.f-.8f*packed+.24f*loose);
    }
}
#endif

static __forceinline__ __device__ bool coat(MatOutput& mat,float3 point,float3 normal,
                                           float3 smoothNormal,float offset,float footprint,bool snowLayer,
                                           const SurfaceInput& attrs,unsigned movingSnow,DisneyBSDF::SnowResponse& response) {
    using zeno_water_device::rain::fade;
    const auto& field=params.meshWeather;
#ifdef ZENO_MESH_RAIN
    const bool rain=field.map.heights && field.wetness>0.f;
#else
    constexpr bool rain=false;
#endif
#ifdef ZENO_MESH_SNOW
    const bool snow=field.snowCover>0.f && movingSnow!=1u;
#else
    constexpr bool snow=false;
#endif
    if((!rain && !snow) ||
       normal.y<(snow && movingSnow ? -.65f : -.05f) || mat.specTrans>0.f || mat.opacity>0.f ||
       mat.shadowReceiver || mat.isHair || mat.emissionOnly)return false;
    const auto w=point+params.cam.eye;
    float3 base=dot(normal,smoothNormal)>.5f?smoothNormal:normal;
    float depth=0.f,below=0.f,shelter=0.f,cut=0.f,rise=0.f;
    const bool wall=normal.y<=.08f;
    const bool mapped=snow && !movingSnow && deposit(w-(wall?.02f:0.f)*normal,snowLayer,base,depth,below,shelter,cut,rise);
    const bool ledge=wall && mapped && below>=-.006f && below<.10f;
    if(wall && !ledge && !movingSnow)return false;
    // Only rain contact and falling particles use the moving map. The dry
    // receiver and its raised snow read the same immutable deposition.
    const float d2=dot(point,point);
    const float local=rain?fade((256.f-point.x*point.x-point.z*point.z)/112.f)*
                      fade((255.f-fabsf(point.y))*.1f):0.f;
    float exposed=local>0.f?exposure(field.map,point,normal):0.f;
    float distant=1.f;
    const bool analytic=snow && !movingSnow && !mapped && !snowLayer && normal.y>.22f && shelter<.9999f;
    if(analytic || (rain && local<1.f)) {
        // Ordinary receivers without a deposit still need a stable sky test.
        const auto origin=point+normal*fmaxf(offset,.0005f);
        optixTraverse(params.handle,origin,make_float3(0.f,1.f,0.f),1.e-4f,1.e16f,0.f,
                      DefaultMatMask,OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                      RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION);
        distant=optixHitObjectIsHit()?0.f:1.f;
        exposed=blend(distant,exposed,local);
    }
    if(analytic)
        depth=zeno_water_device::accumulation::depth(field,w.x,w.z,base.x,base.y,base.z,
                                                    {distant*(1.f-shelter),0.f});
    float3 powderPoint=w;
    float fracture=0.f,attached=1.f;
    float3 lip=make_float3(0.f);
#ifdef ZENO_MESH_SNOW
    if(snow && movingSnow) {
        // Attached powder follows the rigid mesh, even under a moving parent.
        // Re-testing the sky here would repaint a wheel after every turn.
        powderPoint=attrs.objPos;
        const float3 localNormal=normalize(transformNormal(base,attrs.objectToWorld));
        float remaining,facing;
        if(movingSnow & snow_breakup::Marker) {
            if(localNormal.y<-.35f)return false;
            const float phase=float(movingSnow&32767u)*(1.f/32767.f);
            const float2 f=normalize(make_float2(float((movingSnow>>15)&255u)-128.f,
                                                 float((movingSnow>>23)&255u)-128.f));
            const float inv=1.f/(1.f+localNormal.y);
            const float x=(localNormal.x*f.y-localNormal.z*f.x)*inv;
            const float z=(localNormal.x*f.x+localNormal.z*f.y)*inv-snow_breakup::slide(phase);
            const float r2=x*x+z*z;
            facing=(1.f-r2)/(1.f+r2);
            float gradient[2];
            remaining=snow_breakup::remaining(x,z,phase,gradient);
            attached=remaining;
            fracture=4.f*remaining*(1.f-remaining);
            // Pull the thickness gradient back to the sphere tangent plane.
            const auto g=inv*make_float3(f.y*gradient[0]+f.x*gradient[1],
                -x*gradient[0]-(z+snow_breakup::slide(phase))*gradient[1],
                f.y*gradient[1]-f.x*gradient[0]);
            lip=.042f*(localNormal*dot(localNormal,g)-g);
            // Follow the sliding crust. A stationary detail texture under a
            // receding mask otherwise looks like paint rubbed off the sphere.
            powderPoint=make_float3(x,0.f,z)*.30f;
        } else {
            const float3 axis=normalize(make_float3(float(movingSnow&255u)-128.f,
                float((movingSnow>>8)&255u)-128.f,float((movingSnow>>16)&255u)-128.f));
            remaining=float(movingSnow>>24)*(1.f/127.f);
            facing=dot(axis,localNormal)-.38f*(1.f-remaining);
        }
        depth=remaining*fade((base.y+.58f)*2.5f)*zeno_water_device::accumulation::depth(
            field,powderPoint.x,powderPoint.z,localNormal.x,facing,localNormal.z,{1.f,0.f});
    }
#endif
    if(!snowLayer && depth<=0.f && (!rain || exposed==0.f))return false;
    const auto broad=relief(powderPoint.x,powderPoint.z,1.28f,.57f);
    const auto folds=relief(powderPoint.x+.087f*broad.x,powderPoint.z-.09f*broad.x,-2.4f,4.14f);
    const auto clumps=relief(powderPoint.x,powderPoint.z,19.f,14.f);
    const auto fine=relief(powderPoint.x,powderPoint.z,113.f,-89.f);
    const float variation=.45f*broad.x+.30f*folds.x+.17f*clumps.x+.08f*fine.x;
    const float detail=fade((49.f-d2)/45.f);
    float3 n=mat.nrm;
    const float3 bumps=broad*.20f+folds*.118f+clumps*.054f+fine*(.061f*detail);
    const float frost=.80f+.145f*fine.x+.075f*clumps.x;
    const float roughnessDetail=.14f*(clumps.x-.5f);
    if(snowLayer) {
        // Keep authored normal detail relative to the interpolated normal.
        if(mapped && dot(n,smoothNormal)>.5f)
            n=normalize(n+(base-smoothNormal));
        // The signed displacement is also a persistent material mask.
        // Compressed snow is smoother. The shoulders expose loose grains.
        const float pressed=fade(cut*35.f);
        const float crust=fade(-cut*125.f);
        const float micro=crust*detail*fade(1.5f-175.f*footprint);
        const auto slope=bumps*(1.f-.57f*pressed)+micro*(.32f*clumps+.28f*fine);
        mat.nrm=vec3(normalize(n+make_float3(slope.y,0.f,slope.z)));
        mat.basecolor=vec3(mat.basecolor)*(frost/.91f)*(1.f-.13f*pressed+.12f*micro*(fine.x-.5f));
        mat.roughness=mat.roughness+roughnessDetail;
        if(cut!=0.f)mat.roughness=fminf(1.f,fmaxf(.06f,mat.roughness-.16f*pressed+.04f*crust));
#ifdef ZENO_MESH_SNOW
        snowFinish(mat,response,powderPoint,base,depth,rise,cut,1.f,footprint,clumps,fine,attrs,false);
#endif
        return true;
    }
    bool changed=false;
    if(rain && exposed>0.f) {
        // Damp pores darken first. Only a continuous film flattens the
        // surface, sharpens reflections and carries expanding impact rings.
        const float wet=field.wetness*exposed*fade((normal.y-.08f)*2.f);
        float3 wetBase=dot(normal,smoothNormal)>.5f?smoothNormal:normal;
        if(local>0.f)
            wetBase=normalize(wetBase*(1.f-local)+drape(field.map,point,make_float3(0.f,1.f,0.f))*local);
        const float level=fade((wetBase.y-.80f)*5.5f);
        const float pool=level*fade(wet*3.5f)*fade(4.5f*(.32f+.52f*wet-variation));
        const float film=blend(.54f*wet,1.f,pool);
        mat.basecolor=vec3(mat.basecolor)*(1.f-(.51f*wet+.39f*film)*(1.f-mat.metallic));
        mat.roughness=blend(mat.roughness,fminf(mat.roughness,.053f),fade(film*1.16f));
        mat.specular=blend(mat.specular,1.f,film);
        const float2 ripple=pool*detail>0.f ? rings(field.filmRain,w.x,w.z) : make_float2(0.f);
        const float3 filmNormal=make_float3(-.036f*clumps.y-detail*ripple.x,1.f,
                                           -.036f*clumps.z-detail*ripple.y);
        const float smooth=wet*fade((normal.y-.55f)*3.f)*.84f;
        n=normalize((n*(1.f-smooth)+wetBase*smooth)*(1.f-.84f*pool)+filmNormal*(.84f*pool));
        changed=wet>0.f;
    }
    mat.nrm=vec3(n);
#ifdef ZENO_MESH_SNOW
    if(snow) {
        const float retention=ledge ? fade((depth-below)*72.f) : 1.f;
        // Resolve the feathered edge in world space, independently of the
        // triangles used for relief. Filter clumps smaller than a ray cone
        // by widening the transition instead of reducing distant coverage.
        const float cluster=fade(1.4f-32.f*footprint);
        const float grain=fade(1.35f-175.f*footprint);
        if(fracture>0.f) {
            // The tongue first thins into porous powder at its margin.
            const float torn=.55f*cluster*(clumps.x-.5f)+grain*(fine.x-.5f);
            attached=fade(.08f+.98f*attached+.68f*fracture*torn);
            depth*=fmaxf(0.f,1.f+fracture*(.62f*torn-.22f));
        }
        const float roughEdge=.005f*(clumps.x-.5f)*cluster+.0035f*(fine.x-.5f)*grain;
        const float width=.009f-.002f*cluster-.001f*grain;
        const float cover=attached*retention*fade(.5f+(depth-.0045f+roughEdge)/width)*fade(depth/.0025f);
        if(cover<=0.f && !changed)return false;
        const float edge=cover*fade((.013f-depth)/.009f);
        const float3 skin=ledge?normalize(normal+make_float3(0.f,.92f*retention,0.f)):base;
        float3 bump=make_float3(bumps.y,0.f,bumps.z);
        if(movingSnow)bump=transformNormal(bump+lip,attrs.worldToObject);
        const float3 powder=normalize(skin+bump*(1.f+1.5f*edge+1.7f*fracture));
        n=normalize(n*(1.f-cover)+powder*cover);
        const float tint=ledge?.79f:1.f;
        mat.basecolor=vec3(mat.basecolor)*(1.f-cover)+vec3(.68f*tint,.749f*tint,.839f)*(cover*(frost-.13f*edge)/.91f);
        mat.roughness=blend(mat.roughness,.805f+roughnessDetail,cover);
        mat.specular=blend(mat.specular,.75f,cover);
        mat.sheen=blend(mat.sheen,.22f,cover);
        mat.metallic=mat.metallic*(1.f-cover);
        mat.clearcoat=mat.clearcoat*(1.f-cover);
        mat.anisotropic=mat.anisotropic*(1.f-cover);
        changed|=cover>0.f;
        mat.nrm=vec3(n);
        snowFinish(mat,response,powderPoint,skin,depth,rise,cut,cover,footprint,clumps,fine,attrs,movingSnow!=0);
    }
#endif
    return changed;
}
}
#endif

extern "C" __global__ void __closesthit__radiance()
{
    float3 waterVariance{};
    zeno_water_device::IceSample ice{};
    float crestLight=0.f;
    float2 foamSlope{};
    const bool clusterHit = indexedClusterHit();
    RadiancePRD* prd = getPRD();
#if defined(ZENO_WATER_ONLY)
    // A mirror or clear transmission can preserve the camera footprint.
    // Allow one pixel of additional angular spread along the specular path.
    if(!prd->test_distance)
        waterGeometry::recordHit(prd->depth==0 ||
            (prd->diffDepth==0 && prd->textureConeSpread<=2.f*prd->pixel_area));
#endif
    if constexpr (structuredHit) {
        if (params.cluster_debug_view && !prd->test_distance) {
            const auto c = structuredGeometry::debug(params.cluster_debug_view);
            prd->radiance=c;prd->denoiser_albedo=denoiserPack3(c);prd->hit_type=DIFFUSE_HIT;prd->done=true;return;
        }
    }
    float clusterNormalOrientation=1.f;
    const auto feedback=params.cluster_feedback;
    if(clusterHit && prd->depth==0 && !prd->test_distance && feedback.requested) {
        const auto pixel=optixGetLaunchIndex();
        // Rotate one sample per 4x4 block over 16 frames. A page covers
        // many triangles; this keeps feedback cheap even at large sizes.
        if((pixel.x&3u)==(feedback.epoch&3u) &&
           (pixel.y&3u)==((feedback.epoch>>2)&3u)) {
            const int child=feedback.refinement[optixGetClusterId()];
            if(child>=0)atomicMax(feedback.requested+child,feedback.epoch);
        }
    }
    if(clusterHit && params.cluster_debug_view && !prd->test_distance) {
        const auto cluster=params.cluster_data[optixGetClusterId()];
        float3 color=make_float3(0.5f);
        if(params.cluster_debug_view==zeno_cluster_device::Lod) {
            // Actual selected group depth: 0 finest (blue), 5 cyan, 10 green,
            // 15 yellow, 20 and above red. One fixed scale across the scene.
            const float level=fminf(float(cluster.lod),20.f)/5.f;
            if(level<1.f)color=make_float3(0.f,level,1.f);
            else if(level<2.f)color=make_float3(0.f,1.f,2.f-level);
            else if(level<3.f)color=make_float3(level-2.f,1.f,0.f);
            else color=make_float3(1.f,4.f-level,0.f);
        } else if(params.cluster_debug_view==zeno_cluster_device::Clusters) {
            unsigned int hash=optixGetClusterId()*747796405u+2891336453u;
            hash=((hash>>((hash>>28u)+4u))^hash)*277803737u;hash=(hash>>22u)^hash;
            color=make_float3(.15f+.85f*(hash&255u)/255.f,.15f+.85f*((hash>>8)&255u)/255.f,.15f+.85f*((hash>>16)&255u)/255.f);
        } else if(params.cluster_debug_view==zeno_cluster_device::FlatGray) {
            color=make_float3(1.f);
        } else {
#if (_P_TYPE_==0)
            // Inspect the actual intersected triangle and the same imported
            // vertex normals used by gray shading. Preserve their signs:
            // faceforward would conceal flipped normals and back-facing hits.
            float3 vertices[3];optixGetTriangleVertexData(vertices);
            const float3 ng=optixTransformNormalFromObjectToWorldSpace(cross(vertices[1]-vertices[0],vertices[2]-vertices[0]));
            const auto* indices=cluster.indices+optixGetPrimitiveIndex()*3;
            const auto a=zeno_cluster_device::readNormal(cluster,indices[0]);
            const auto b=zeno_cluster_device::readNormal(cluster,indices[1]);
            const auto c=zeno_cluster_device::readNormal(cluster,indices[2]);
            const float3 ns=optixTransformNormalFromObjectToWorldSpace(interp(optixGetTriangleBarycentrics(),
                make_float3(a.x,a.y,a.z),make_float3(b.x,b.y,b.z),
                make_float3(c.x,c.y,c.z)));
            const bool validG=!isBadVector(ng),validS=!isBadVector(ns);
            color=make_float3(1.f,1.f,0.f); // Invalid or zero normal.
            if(params.cluster_debug_view==zeno_cluster_device::GeometricNormal && validG)
                color=.5f+.5f*normalize(ng);
            else if(params.cluster_debug_view==zeno_cluster_device::ShadingNormal && validS)
                color=.5f+.5f*normalize(ns);
            else if(params.cluster_debug_view==zeno_cluster_device::GeometricFacing && validG)
                color=dot(ng,optixGetWorldRayDirection())<0.f?make_float3(.05f,1.f,.05f):make_float3(1.f,.05f,.05f);
            else if(params.cluster_debug_view==zeno_cluster_device::NormalAgreement && validG && validS) {
                const float agreement=clamp(dot(normalize(ng),normalize(ns)),-1.f,1.f);
                color=agreement>=0?make_float3(1.f-agreement,1.f,0.f):make_float3(1.f,1.f+agreement,0.f);
            }
#endif
        }
        prd->radiance=color;prd->denoiser_albedo=denoiserPack3(color);prd->hit_type=DIFFUSE_HIT;prd->done=true;return;
    }
    prd->radiance = make_float3(0,0,0);
    const auto attenuation = prd->attenuation;
    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint               primIdx = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    let rt_data = (HitGroupData*)optixGetSbtDataPointer();

    SurfaceInput attrs {};
    attrs.ptype = optixGetPrimitiveType();
    attrs.gas = gas;
    attrs.priIdx = primIdx;
    attrs.sbtIdx = sbtGASIndex;
    attrs.instId = dlssOriginalInstanceId(params.dlss.instances,params.dlss.enabled?params.dlss.instanceCount:0,gas,optixGetInstanceId());
    attrs.instIdx = optixGetInstanceIndex();
    attrs.rayLength = optixGetRayTmax();
    attrs.isBackFace = optixIsBackFaceHit();
    attrs.seed = prd->seed;

    float3 bezierOff {};
    auto dc_index = rt_data->dc_index;

    float3& objPos = attrs.objPos;
    float3& objNorm = attrs.objNorm;
    float3& wldPos = attrs.wldPos;
    float3& wldNorm = attrs.wldNorm;

    float objOffset; float wldOffset;
    float3 shadingNorm;

    optixGetObjectToWorldTransformMatrix((float*)attrs.objectToWorld);
    optixGetWorldToObjectTransformMatrix((float*)attrs.worldToObject);

    const float c0 = 5.9604644775390625E-8f;
    const float c1 = 1.788139769587360206060111522674560546875E-7f;
    const float c2 = 1.19209317972490680404007434844970703125E-7f;

#if (_P_TYPE_==2)

    objPos = optixTransformPointFromWorldToObjectSpace(P);
    auto curveAttr = CurveAttributes( objPos, optixGetPrimitiveType(), primIdx );
    objNorm = curveAttr.normal;

    // bound object space error due to reconstruction and intersection
    vec3 objErr = FMA( vec3( c0 ), abs( curveAttr.center ), vec3( c1 * curveAttr.radius ) );
    objOffset = dot( objErr, abs( objNorm ) );
    SelfIntersectionAvoidance::transformSafeSpawnOffset( wldPos, wldNorm, wldOffset, objPos, objNorm, objOffset );

    // wldPos = P;
    // wldOffset = 0.0f;

    if (isBadVector(objNorm)) {
        prd->done = true;
        return;
    }

    attrs.N = wldNorm;
    shadingNorm = wldNorm;
    attrs.T = normalize( optixTransformVectorFromObjectToWorldSpace(curveAttr.tangent) );
    assert( dot(attrs.N, attrs.T) );
    attrs.B = cross(attrs.T, attrs.N);

    auto gas_ptr = (char*)optixGetGASPointerFromHandle(gas);
    auto& aux = *(CurveGroupAux*)(gas_ptr-sizeof(CurveGroupAux));

    uint strandIndex = aux.strand_i[primIdx].x;

    float segmentU;
    if (optixGetPrimitiveType() == OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE) {
        segmentU = curveAttr.uv.x;
    } else {
        segmentU = optixGetCurveParameter();
    }
    float2 strand_u = aux.strand_u[primIdx];
    float u = strand_u.x + segmentU * strand_u.y;
    curveAttr.uv.x = u;

    if (optixGetPrimitiveType() != OPTIX_PRIMITIVE_TYPE_FLAT_QUADRATIC_BSPLINE) {

        auto btang = cross(curveAttr.tangent, curveAttr.normal);
        auto dir = optixTransformVectorFromWorldToObjectSpace(ray_dir);
        dir = normalize(-dir);

        auto dotN = dot(dir, curveAttr.normal);
        auto dotB = dot(dir, btang);

        auto sinGamma = sqrtf(1.0f - pbrt::Sqr(dotN));
        auto h = copysignf(sinGamma, -dotB);
        curveAttr.uv.y = h; //[-1 ~ +1]
    }
    attrs.barys2 = curveAttr.uv;
    //attrs.barys2 = {u, (float)strandIndex/ aux.strand_info.count};

#elif (_P_TYPE_==1)

    float4 q;
    // sphere center (q.x, q.y, q.z), sphere radius q.w
    optixGetSphereData(&q);
    float3& sphere_center = *(float3*)&q;
    // Closest hit only exposes the world ray. Preserve its t under nonuniform scale.
    const float3 localOrigin = optixTransformPointFromWorldToObjectSpace(ray_orig) - sphere_center;
    const float3 localDirection = optixTransformVectorFromWorldToObjectSpace(ray_dir);
    float3 localPos = make_float3(__fmaf_rn(attrs.rayLength, localDirection.x, localOrigin.x),
                                 __fmaf_rn(attrs.rayLength, localDirection.y, localOrigin.y),
                                 __fmaf_rn(attrs.rayLength, localDirection.z, localOrigin.z));
    const float length2 = __fmaf_rn(localPos.x, localPos.x,
                                  __fmaf_rn(localPos.y, localPos.y, __fmul_rn(localPos.z, localPos.z)));
    if (!(length2 > 0) || !isfinite(length2)) { prd->done = true; return; }

    // Sphere reprojection: precise operations keep its radial error below gamma(5).
    const float scale = __fdiv_rn(q.w, __fsqrt_rn(length2));
    localPos = make_float3(__fmul_rn(localPos.x, scale), __fmul_rn(localPos.y, scale), __fmul_rn(localPos.z, scale));
    objNorm = normalize(localPos);
    objPos = make_float3(__fadd_rn(sphere_center.x, localPos.x), __fadd_rn(sphere_center.y, localPos.y), __fadd_rn(sphere_center.z, localPos.z));
    const float u = 5.9604644775390625e-8f;
    const float gamma1 = __fdiv_ru(u, 1 - u), gamma6 = __fdiv_ru(6 * u, 1 - 6 * u);
    // gamma(6) expresses the reprojection bound using the rounded localPos.
    const float3 objErr = make_float3(
        __fmaf_ru(gamma6, fabsf(localPos.x), __fmul_ru(gamma1, fabsf(objPos.x))),
        __fmaf_ru(gamma6, fabsf(localPos.y), __fmul_ru(gamma1, fabsf(objPos.y))),
        __fmaf_ru(gamma6, fabsf(localPos.z), __fmul_ru(gamma1, fabsf(objPos.z))));
    objOffset = __fmaf_ru(objErr.x, fabsf(objNorm.x),
                         __fmaf_ru(objErr.y, fabsf(objNorm.y), __fmul_ru(objErr.z, fabsf(objNorm.z))));

    SelfIntersectionAvoidance::transformSafeSpawnOffset( wldPos, wldNorm, wldOffset, objPos, objNorm, objOffset );
    attrs.N = wldNorm;
#else

    float3 _vertices_[3];
    float2 proceduralUVs[3];
    attrs.vertices = _vertices_;
    const float3& v0 = _vertices_[0];
    const float3& v1 = _vertices_[1];
    const float3& v2 = _vertices_[2];
    if(clusterHit || structuredHit) optixGetTriangleVertexData(_vertices_);
    else optixGetTriangleVertexData(gas, primIdx, sbtGASIndex, 0, _vertices_);

    const float2 barys = optixGetTriangleBarycentrics();
    SelfIntersectionAvoidance::getSafeTriangleSpawnOffset( objPos, objNorm, objOffset, v0, v1, v2, barys );
    SelfIntersectionAvoidance::transformSafeSpawnOffset( wldPos, wldNorm, wldOffset, objPos, objNorm, objOffset );

    if (isBadVector(wldNorm))
    {
        prd->done = true;
        return;
    }

    attrs.barys2 = barys;
    if(clusterHit) {
        const auto cluster=params.cluster_data[optixGetClusterId()];
        const auto* indices=cluster.indices+primIdx*3;
        attrs.vertex_idx=make_uint3(indices[0],indices[1],indices[2]);
        const auto a=zeno_cluster_device::readNormal(cluster,indices[0]);
        const auto b=zeno_cluster_device::readNormal(cluster,indices[1]);
        const auto c=zeno_cluster_device::readNormal(cluster,indices[2]);
        const float3 n0=make_float3(a.x,a.y,a.z);
        const float3 n1=make_float3(b.x,b.y,b.z);
        const float3 n2=make_float3(c.x,c.y,c.z);
        const auto n=interp(barys,n0,n1,n2);
        // Simplifying a thin shell can join corners from opposite sides of
        // the surface. Interpolating their normals produces false creases
        // even on a planar triangle. For those coarse triangles, use the
        // actual surface normal. Finest authored normals remain untouched.
        const bool coarseNormalConflict = cluster.lod > 0 &&
            (dot(n0,objNorm)<-1.e-4f || dot(n1,objNorm)<-1.e-4f || dot(n2,objNorm)<-1.e-4f);
        attrs.N=!coarseNormalConflict && length(n)>0?
            normalize(transformNormal(n,attrs.worldToObject)):wldNorm;
        // The gray CLAS material is two-sided. Match RTXMG's orientation of
        // interpolated normals; coarse LODs can retain normals facing away
        // from the incoming ray even where the triangle itself faces it.
        if (dot(attrs.N, vec3(ray_dir)) > 0.f) {
            clusterNormalOrientation=-1.f;
            attrs.N = -attrs.N;
        }
        attrs.T={};
    } else if (structuredHit) {
        structuredGeometry::attributes(attrs, proceduralUVs, false, &waterVariance,
            prd->textureConeWidth + optixGetRayTmax()*prd->textureConeSpread, &foamSlope, &crestLight, &ice);
    } else {
        let gas_ptr = (void**)optixGetGASPointerFromHandle(gas);
        let idx_ptr = reinterpret_cast<uint3*>(  *(gas_ptr-1) );
        attrs.vertex_idx = idx_ptr[primIdx];
        uint16_t* mat_ptr = reinterpret_cast<uint16_t*>(*(gas_ptr-6) );
        if ((uint64_t)mat_ptr != 0) dc_index = mat_ptr[primIdx];
        attrs.N = reinterpret_cast<const TriangleInput&>(attrs).interpNorm();
        attrs.T = reinterpret_cast<const TriangleInput&>(attrs).interpTang();
    }

#endif

    float3 CUR_TOTAL_TRANS = make_float3(1,1,1);
    if(float3{} == attrs.T) {
        Onb a(attrs.N);
        attrs.T = a.m_tangent;
        attrs.B = a.m_binormal;
    } else {
        attrs.B = cross(attrs.T, attrs.N);
    }

    attrs.V = -(ray_dir);
    attrs.isShadowRay = false;
    MatOutput mats{};
    if(clusterHit) {
        // Keep the integrator's default transparency from MatOutput{}.
        mats.basecolor=vec3(0.5f);mats.roughness=0.7f;
        mats.ior=1.5f;mats.F0=0.04f;mats.doubleSide=true;mats.smoothness=1.f;
        mats.nrm=attrs.N;mats.transColor=vec3(1.f);mats.transTint=vec3(1.f);
        if(params.cluster_materials.materials && params.cluster_materials.diagnostics && prd->depth==0) {
            // Read-only probes along the image center line. These distinguish
            // absent source attributes and back faces from texture LOD loss.
            const auto pixel=optixGetLaunchIndex();
            if(pixel.x==params.width/2 && (pixel.y==params.height*9/10 || pixel.y==params.height*11/20 ||
                                         pixel.y==params.height/4 || pixel.y==params.height/8)) {
                clusterMaterial::Surface surface{};
                const float footprint=prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread;
                if(clusterMaterial::surface(surface,footprint)) {
                    const auto& texture=surface.material->textures[zeno_cluster_device::BaseColor];
                    const auto dx=clusterMaterial::uvTransform(texture,surface.dx,true),dy=clusterMaterial::uvTransform(texture,surface.dy,true);
                    const auto c=params.cluster_data[optixGetClusterId()];
                    printf("[CLAS surface probe] pixel=%u,%u placement=%u geometry=%u group=%u lod=%u material=%u backface=%d UV=%g,%g dx=%g,%g dy=%g,%g footprint=%g baseTexture=%d size=%u,%u desiredMip=%g hasUV=%d\n",
                        pixel.x,params.height-1-pixel.y,optixGetInstanceId(),c.geometry,c.group,c.lod,
                        unsigned(surface.material-params.cluster_materials.materials),int(optixIsBackFaceHit()),surface.uv.x,surface.uv.y,
                        dx.x,dx.y,dy.x,dy.y,footprint,texture.id,texture.width,texture.height,
                        getMipLevel(dx,dy,float(texture.width),float(texture.height),1.f/8.f),
                        int((clusterMaterial::cornerTangent(surface,0)&clusterMaterial::cornerTangent(surface,1)&clusterMaterial::cornerTangent(surface,2)&0x40000000u)!=0));
                }
            }
        }
        if(params.cluster_materials.materials)
            mats=clusterMaterial::evaluate(attrs,prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread,
                prd->depth==0?&prd->primaryTextureMissing:nullptr,clusterNormalOrientation);
    } else {
        mats = surfaceMaterial(rt_data, attrs, prd->textureConeWidth, prd->textureConeSpread,
                               prd->depth == 0 ? &prd->primaryTextureMissing : nullptr);
        if (additiveLayer(rt_data)) {
            // Integrate thin luminous layers in front of the next opaque hit.
            // Leave the first solid surface responsible for depth and RR guides.
            if (!prd->test_distance) prd->emission += static_cast<float3>(mats.emission);
            prd->_tmin_ = optixGetRayTmax();
            prd->alphaHit = true;
            return;
        }
    }

    // Scattering through a translucent crest changes the BSDF weights,
    // not the presence of the liquid interface or its refraction guide.
    bool clearWater=false, submergedBubbles=false;
#if defined(ZENO_WATER_ONLY)
    waterGeometry::iceMaterial<false>(mats,ice,attrs,prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread);
    if(mats.specTrans>0.f && mats.metallic<1.f) {
        // Redistribute transmitted energy through the material's diffuse
        // response, so visibility, exposure and indirect lighting still apply.
        float bubblePath=0.f;
        const float air=mats.specTrans*(1.f-ice.solid)*waterGeometry::aeration(attrs,ray_dir,mats.ior,bubblePath);
        submergedBubbles=air>0.f;
        clearWater=mats.specTrans==1.f && !submergedBubbles;
        const float crest=mats.thin?0.f:(mats.specTrans-air)*crestLight*(1.f-attrs.waterFoam);
        const float scattered=air+crest;
        if(scattered>0.f) {
            const float diffuse=1.f-mats.specTrans;
            vec3 water=clamp(vec3(mats.transColor),vec3(0.f),vec3(1.f));
            // Surface froth keeps the authored foam color. Submerged
            // bubbles return light through a column of the water itself.
            vec3 bubbles=.72f*water;
            if(mats.transTintDepth>0.f) {
                const auto tint=clamp(vec3(mats.transTint),vec3(.0001f),vec3(1.f));
                auto attenuation=[&](float length) {
                    const float d=length/mats.transTintDepth;
                    return vec3(powf(tint.x,d),powf(tint.y,d),powf(tint.z,d));
                };
#ifdef ZENO_WATER_CREST
                const auto* ocean=waterGeometry::surface();
                if(crest>0.f && ocean && ocean->crestDepth>0.f)water=water*attenuation(ocean->crestDepth);
#endif
                if(air>0.f)bubbles=bubbles*attenuation(bubblePath);
            }
            const vec3 tint=air*bubbles+crest*water;
            mats.basecolor=(diffuse*vec3(mats.basecolor)+tint)/(scattered+diffuse);
            mats.specTrans-=scattered;
        }
    }
#endif
    if(mats.shadowReceiver && 1<=prd->depth)
    {
        prd->origin = ray_orig;
        prd->direction = ray_dir;
        prd->alphaHit = true;
        prd->_tmin_ = optixGetRayTmax();
        return;
    }

    if (params.needAOV) {
        const auto rgb = rt_data->maskRGB;
        prd->mask_value = vec3(rgb.x, rgb.y, rgb.z) * (1.f / 255.f);
    }
    prd->geometryNormal = attrs.wldNorm;
    bool geoNormalFlipped = false;
    if(mats.doubleSide || mats.thin) {
        auto before = prd->geometryNormal;
        //mats.nrm = faceforward( mats.nrm, attrs.V, mats.nrm );
        prd->geometryNormal  = faceforward( prd->geometryNormal , -ray_dir, prd->geometryNormal  );
        //geoNormalFlipped = dot(before, prd->geometryNormal)<0;
    }
    prd->done = prd->alphaDepth>5?true:prd->done;
    if( mats.opacity > rnd(prd->seed)) { // it's actually transparency not opacity
        prd->alphaHit = true;
        float travel_dist = optixGetRayTmax() - prd->_tmin_;
        prd->_tmin_ = optixGetRayTmax();
        prd->alphaDepth += mats.emissionOnly;



        prd->origin = prd->origin;
        if (prd->test_distance) return;

        return;
    }
    prd->_tmax_ = optixGetRayTmax();
    const float cacheSegmentLength = fmaxf(optixGetRayTmax() - prd->_tmin_, 0.0f);
    const bool cacheIncomingVacuum = prd->medium == DisneyBSDF::PhaseFunctions::vacuum;

    if (prd->depth==0) {
        *reinterpret_cast<uint64_t*>(&prd->record.x) = gas;
        prd->record.z = dc_index;
        prd->record.w = primIdx;

        if (prd->test_distance) {
            prd->done = true;
            prd->maxDistance = optixGetRayTmax();
            return;
        }
    }
    DisneyBSDF::SnowResponse snowResponse{};
#if defined(ZENO_MESH_WEATHER)
    // The physical deposit already has a bound snow material. Projecting
    // another coat over it would feed its changing height back into shading.
    bool snowLayer=false;
    unsigned movingSnow=0;
#if defined(ZENO_MESH_SNOW) && !defined(ZENO_MEGA_SURFACE_ONLY) && (_P_TYPE_==0)
    if(!clusterHit && !structuredHit)
        movingSnow=unsigned(reinterpret_cast<const unsigned long long*>(optixGetGASPointerFromHandle(gas))[-9]);
#endif
#if defined(ZENO_MEGA_SURFACE_ONLY) && defined(ZENO_MESH_SNOW)
    const zeno_mega_surface::Object* surface;
    snowLayer=megaSurfaceGeometry::cluster(surface) &&
        (optixGetClusterId() & (zeno_mega_surface::ObjectSpan-1)) < surface->snowClusters;
#endif
    const bool coated=weather::coat(mats,wldPos,prd->geometryNormal,attrs.N,wldOffset,
        prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread,
        snowLayer && params.meshWeather.snowCover>0.f && params.meshWeather.wetness<=0.f,attrs,movingSnow,snowResponse);
#else
    constexpr bool coated=false;
#endif
    shadingNorm = geoNormalFlipped?-mats.nrm:mats.nrm;
#if defined(ZENO_WATER_ONLY) && _P_TYPE_ == 0
    shadingNorm=waterGeometry::foamNormal(attrs,foamSlope,shadingNorm,mats.specTrans);
#endif
#if (_P_TYPE_==0)
    if((clusterHit || coated) && mats.specTrans<=0.f) {
        // A normal map can face away from an exterior grazing view even when
        // the triangle is front-facing. Keep reflection on the triangle's
        // visible side instead of treating that view as transmission.
        shadingNorm=shadingNormal::validReflection(prd->geometryNormal,-ray_dir,shadingNorm);
    }
#endif

#if (_P_TYPE_!=0)
    mats.smoothness = 0;
#else
    if (!clusterHit && mats.smoothness > 0 && mats.shadowTerminatorOffset > 0) {

        auto barys3 = vec3(1-barys.x-barys.y, barys.x, barys.y);
        float c = geoNormalFlipped?-1.0f:1.0f;
        float3 n0,n1,n2;
        if constexpr (structuredHit) {
            structuredGeometry::normals(attrs, n0, n1, n2);
        } else {
            let gas_ptr = (void**)optixGetGASPointerFromHandle(gas);
            let nrm_ptr = reinterpret_cast<ushort3*>(*(gas_ptr-4) );
            n0=normalize(decodeHalf(nrm_ptr[attrs.vertex_idx.x]));
            n1=normalize(decodeHalf(nrm_ptr[attrs.vertex_idx.y]));
            n2=normalize(decodeHalf(nrm_ptr[attrs.vertex_idx.z]));
        }

        const auto localpos = (1-barys.x-barys.y)*v0 + barys.x * v1 + barys.y * v2;
        const auto offset = bezierOffset(localpos, v0, v1, v2, n0, n1, n2, barys3);
        bezierOff = float3(offset);
        const auto local_len = length(bezierOff);

        if (local_len > 0) {

            auto tmp = optixTransformNormalFromObjectToWorldSpace(bezierOff);
            auto len = local_len/length(tmp); len = len * len;
            bezierOff = mats.shadowTerminatorOffset * len * tmp;
            if (!isfinite(bezierOff)) bezierOff = {};
        }
    }
#endif

    mats.roughness = clamp(mats.roughness, 0.00f,1.0f);

    bool oceanInterface = false;
    bool sphericalOcean = false;
    if constexpr (structuredGeometry::water) {
        // GGX has an unbounded slope variance. Match the 99th percentile
        // of squared slope instead to limit glints in the heavy tail.
        // Rayleigh r^2 = -variance*log(.01), GGX r^2 = 99*alpha^2.
        if (waterVariance.x > 0.f) {
            const float alpha=mats.roughness*mats.roughness;
            constexpr float slopeToAlpha2=4.60517019f/99.f;
            const float mean=alpha*alpha+slopeToAlpha2*waterVariance.x;
            mats.roughness=sqrtf(sqrtf(fminf(1.f,mean)));
            // Diagonalize in the original water tangent frame. Keep authored
            // anisotropy and clearcoat orientation intact. Both BSDF sampling
            // and evaluation consume the same rotated frame below.
            if(mats.anisotropic==0.f && mats.clearcoat==0.f && mats.roughness>=.02f && mean<1.f) {
                const float x=waterVariance.y,y=waterVariance.z;
                const float norm=sqrtf(x*x+y*y);
                const float contrast=fminf(.87f,slopeToAlpha2*norm/mean);
                if(contrast>.012f) {
                    const float c=fminf(1.f,fmaxf(-1.f,x/norm));
                    const float cs=sqrtf(.5f+.5f*c),sn=copysignf(sqrtf(.5f-.5f*c),y);
                    const float3 tangent=static_cast<float3>(attrs.T),bitangent=static_cast<float3>(attrs.B);
                    attrs.T=cs*tangent+sn*bitangent;
                    attrs.B=cs*bitangent-sn*tangent;
                    // Disney GGX uses alpha/aspect and alpha*aspect. Match
                    // both squared widths, retaining the isotropic trace.
                    mats.roughness=sqrtf(sqrtf(mean*sqrtf(1.f-contrast*contrast)));
                    mats.anisotropic=1.f-sqrtf((1.f-contrast)/(1.f+contrast));
                }
            }
        }
        // A refracted ray can reach bubbles outside the surface foam mask.
        // Keep ocean reflection sampling and shadow offsets across that boundary.
        const bool partialFoam=(attrs.waterFoam>0.f || attrs.waterBubbles>0.f || submergedBubbles)
                               && mats.specTrans>0.f;
        // A grazing reflection can cross several wave fronts on its way
        // to the sky. Apply the same compensated sampling to the next two
        // surface hits, but leave diffuse and underwater paths alone.
        const bool waveReflection = prd->depth <= 2 && cacheIncomingVacuum && !prd->diffDepth;
        if ((prd->depth == 0 || waveReflection) && (clearWater || partialFoam) && mats.metallic == 0.f &&
            !mats.thin && !mats.doubleSide && mats.subsurface == 0.f &&
            mats.clearcoat == 0.f && dot(ray_dir, prd->geometryNormal) < 0.f) {
            const auto* surface = waterGeometry::surface();
            oceanInterface = surface && surface->ocean.width > 0.f;
            sphericalOcean = surface && surface->ocean.radius > 0.f;
        }
    }

    float reflectionFloor = .75f;
    if (prd->denoise && prd->depth==0) {

        prd->denoiser_albedo = denoiserPack3(vec3(mats.basecolor));
        // Interpolated mesh normals need not be unit length; RR requires it.
        prd->denoiser_normal = denoiserPack3(normalize(shadingNorm));
        if (params.dlss.enabled) {
            const float3 guideNormal = normalize(shadingNorm);
            const float guideRoughness = mats.roughness;
            const auto pixel = optixGetLaunchIndex();
            const unsigned imageIndex = pixel.y * params.width + pixel.x;
            const unsigned guideIndex = (params.height - 1 - pixel.y) * params.width + pixel.x;
            if (params.dlss.historyValid) {
                const auto *motion = dlssFindInstance(params.dlss.instances,params.dlss.instanceCount,
                                                       gas,optixGetInstanceId());
                if(motion && (motion->flags&DlssMotionHistoryValid) && (clusterHit || structuredHit)) {
#if _P_TYPE_ == 0
                    if(params.dlss.surfaceHits && structuredHit) {
                        auto& hit=params.dlss.surfaceHits[guideIndex];
                        const unsigned transform=motion?unsigned(motion-params.dlss.instances):SurfaceMotionInvalid;
                        structuredGeometry::motionHit(hit, objPos, transform, proceduralUVs);
                        if constexpr (structuredGeometry::water) {
                            if (oceanInterface && clearWater)
                                hit.instance=zeno_water_device::OceanGlassHit;
                            const auto& tiles=params.dlss.refraction;
                            if (tiles.current && clearWater && !mats.thin && !mats.doubleSide &&
                                mats.metallic==0.f && mats.clearcoat==0.f && mats.roughness<.2f &&
                                mats.ior>1.f && dot(ray_dir,prd->geometryNormal)<0.f) {
                                hit.instance |= __float_as_uint(1.f/mats.ior) & ~zeno_water_device::OceanGlassHit;
                                if (oceanInterface)
                                    reflectionFloor-=.52f*tiles.transmissionBoost(tiles.index(pixel.x,pixel.y));
                            }
                        }
                    }
#endif
                    const auto previous=dlssPreviousPoint(*motion,objPos,params.dlss_previous_camera.eye);
                    params.dlss.motion[guideIndex]=make_float2(previous.x,previous.y);
                    params.dlss.depth[guideIndex]=previous.z;
                    if(params.dlss.reflectionMotion) {
                        params.dlss.diffuse[guideIndex].w=denoiserHalf(shadingNorm.x);
                        params.dlss.specular[guideIndex].w=denoiserHalf(shadingNorm.y);
                        params.dlss.specularHitDistance[guideIndex]=shadingNorm.z;
                    }
                } else if (motion && (motion->flags&DlssMotionHistoryValid)) {
                    float3 previous = objPos;
                    bool valid = false;
#if _P_TYPE_ == 0
                    const auto indices = attrs.vertex_idx;
                    const bool rigid = (motion->flags & DlssMotionPositionsUnchanged) != 0;
                    if (rigid) {
                        // Use the same barycentric evaluation as the deforming path.
                        // The spawn point uses a different rounding convention.
                        previous = interp(attrs.barys2, v0, v1, v2);
                        valid = true;
                    } else if (motion->vertices && indices.x < motion->vertexCount &&
                        indices.y < motion->vertexCount && indices.z < motion->vertexCount) {
                        previous = interp(attrs.barys2, motion->vertices[indices.x],
                                          motion->vertices[indices.y], motion->vertices[indices.z]);
                        valid = true;
                    }
#else
                    valid = true;
#endif
                    if (valid) {
                        // Reuse these pixel slots until raygen finalizes motion/depth.
                        // Storing the point also preserves the original projection rounding.
                        const float3 point = dlssPreviousPoint(*motion,previous,params.dlss_previous_camera.eye);
                        params.dlss.motion[guideIndex] = make_float2(point.x, point.y);
                        params.dlss.depth[guideIndex] = point.z;
                        if(params.dlss.reflectionMotion){
                            float3 previousNormal=dlssPreviousNormal((const float*)attrs.objectToWorld,motion->previous,shadingNorm);
#if _P_TYPE_ == 0
                            // Track the previous triangle frame for vertex deformation.
                            float3 t=normalize(v1-v0),n=normalize(cross(v1-v0,v2-v0)),b=cross(n,t);
                            const float* m=(const float*)attrs.objectToWorld;
                            float3 local=normalize(make_float3(m[0]*shadingNorm.x+m[4]*shadingNorm.y+m[8]*shadingNorm.z,
                                m[1]*shadingNorm.x+m[5]*shadingNorm.y+m[9]*shadingNorm.z,
                                m[2]*shadingNorm.x+m[6]*shadingNorm.y+m[10]*shadingNorm.z));
                            const auto q0=motion->vertices[indices.x],q1=motion->vertices[indices.y],q2=motion->vertices[indices.z];
                            float3 pt=normalize(q1-q0),pn=normalize(cross(q1-q0,q2-q0)),pb=cross(pn,pt);
                            const float3 previousLocal=pt*dot(local,t)+pb*dot(local,b)+pn*dot(local,n);
                            const float identity[12]={1,0,0,0,0,1,0,0,0,0,1,0};
                            previousNormal=dlssPreviousNormal(identity,motion->previous,previousLocal);
#endif
                            params.dlss.diffuse[guideIndex].w=denoiserHalf(previousNormal.x);
                            params.dlss.specular[guideIndex].w=denoiserHalf(previousNormal.y);
                            params.dlss.specularHitDistance[guideIndex]=previousNormal.z;
                        }
                    }
                }
            }
            // Match SampleDisney3, then integrate the GGX response for the
            // directional reflectance guide expected by Ray Reconstruction.
            const float metallic=clamp(mats.metallic,0.f,1.f);
            const float transmission=clamp(mats.specTrans,0.f,1.f);
            const vec3 base=clamp(mats.basecolor,0.f,1.f);
            const float3 f0=dlssDisneySpecularF0(base,metallic,mats.specular);
            const float nv=clamp(fabsf(dot(guideNormal,-ray_dir)),0.f,1.f);
            const float3 diffuse=clamp(mix(base,mats.sssColor,mats.subsurface)*
                ((1.f-metallic)*(1.f-transmission)),0.f,1.f);
            const float3 specular=dlssSpecularAlbedo(f0,guideRoughness,nv);
            const auto guide=params.dlss.materialGuides ? dlssMaterialGuide(diffuse,specular,guideRoughness) :
                DlssMaterialGuide{diffuse,specular,guideRoughness};
            if (params.dlss.reflectionMotion) {
                const auto previousNx = params.dlss.diffuse[guideIndex].w;
                const auto previousNy = params.dlss.specular[guideIndex].w;
                auto d = denoiserPack4(guide.diffuse, 1.f);
                auto s = denoiserPack4(guide.specular, 1.f);
                d.w = previousNx;
                s.w = previousNy;
                params.dlss.diffuse[guideIndex] = d;
                params.dlss.specular[guideIndex] = s;
                params.normal_buffer[imageIndex].w = denoiserHalf(guide.roughness);
            } else {
                const auto& dst = *params.dlss.guideSurfaces;
                const unsigned row = params.height - 1 - pixel.y;
                surf2Dwrite(denoiserPack4(guide.diffuse, 1.f), dst.diffuse, pixel.x * sizeof(ushort4), row);
                surf2Dwrite(denoiserPack4(guide.specular, 1.f), dst.specular, pixel.x * sizeof(ushort4), row);
                prd->rrMaterialRoughness = denoiserHalf(guide.roughness);
            }
        }
    }
#if !defined(ZENO_WATER_ONLY) && _P_TYPE_ != 2
    // Only the first opaque hit through a single clear surface is eligible.
    // Leave the primary depth, material and reflection guides on the water.
    // The SHARC update shares the hit programs, but has no camera guides.
    if (prd->depth==1 && !cacheIncomingVacuum && params.dlss.enabled && params.denoise &&
        params.dlss.historyValid && params.dlss.refraction.current && mats.specTrans==0.f &&
        mats.opacity==0.f && !mats.isHair) {
        const auto pixel=optixGetLaunchIndex();
        const unsigned guide=(params.height-1-pixel.y)*params.width+pixel.x;
        auto& h=params.dlss.surfaceHits[guide];
        if ((h.object^SurfaceMotionWater)<zeno_water_device::MaxSceneSurfaces &&
            h.instance>zeno_water_device::OceanGlassHit && h.transform!=SurfaceMotionInvalid) {
            const auto* m=dlssFindInstance(params.dlss.instances,params.dlss.instanceCount,gas,optixGetInstanceId());
            const float3 water=optixGetWorldRayOrigin();
            if (m && (m->flags&DlssMotionHistoryValid) && dot(water,water)>1.e-6f) {
                float3 previous=objPos;
                bool valid=true;
#if _P_TYPE_ == 0 && !defined(ZENO_CLAS_ONLY) && !defined(ZENO_MEGA_SURFACE_ONLY)
                if (!(m->flags&DlssMotionPositionsUnchanged)) {
                    const auto tri=attrs.vertex_idx;
                    valid=m->vertices && tri.x<m->vertexCount && tri.y<m->vertexCount && tri.z<m->vertexCount;
                    if (valid) previous=interp(attrs.barys2,m->vertices[tri.x],m->vertices[tri.y],m->vertices[tri.z]);
                }
#endif
                // Snell's law scales tangential travel by eta. The real
                // point and its virtual image differ along the local normal.
                const float eta=__uint_as_float(h.instance & ~zeno_water_device::OceanGlassHit);
                const float d=length(water);
                const float3 apparent=water*(1.f+optixGetRayTmax()*eta/d);
                const float3 prior=dlssPreviousPoint(*m,previous,params.cam.eye);
                const float3 delta=prior-wldPos;
                const float halfPixel=.5f*d*params.cam.width/(params.width*params.cam.focal_length);
                const bool moving=dot(delta,delta)>halfPixel*halfPixel;
                float3 priorApparent=apparent+delta+(params.cam.eye-params.dlss_previous_camera.eye);
                // Recover the interface normal from both rays. One iteration
                // on the tangent plane accounts for changes in angle and
                // submerged depth without tracing a second camera ray.
                const float3 incident=water/d;
                const float3 n=normalize(eta*incident-ray_dir);
                const float projected=fmaxf(0.f,-dot(n,normalize(priorApparent)));
                const float r=fmaxf(0.f,-dot(n,ray_dir));
                const float q=eta*projected*rsqrtf(1.f-eta*eta*(1.f-projected*projected));
                priorApparent+=n*((1.f-q)*(r*optixGetRayTmax()-dot(n,delta))-
                    (r+eta*dot(n,incident))*optixGetRayTmax());
                if (valid && dot(priorApparent,params.dlss_previous_camera.front)>1.e-6f) {
                    const unsigned key=unsigned(m-params.dlss.instances);
                    const unsigned waterTransform=h.transform;
                    const auto& tiles=params.dlss.refraction;
#if defined(ZENO_MEGA_SURFACE_ONLY)
                    SurfaceMotionHit next;
                    structuredGeometry::motionHit(next,priorApparent,key,proceduralUVs);
                    if (next.object!=SurfaceMotionInvalid) {
                        next.instance=waterTransform;
                        next.object|=SurfaceMotionRefracted;
                        h=next;
                    }
#else
                    const auto p=dlssProject(params.dlss_previous_camera,priorApparent,params.width,params.height);
                    const float2 mv={p.x-(pixel.x+.5f+params.dlss.jitter.x),(pixel.y+.5f+params.dlss.jitter.y)-p.y};
                    const float2 shift=mv-params.dlss.motion[guide];
                    if (moving || dot(shift,shift)>.25f) {
                        h.object=SurfaceMotionProjected;
                        h.instance=waterTransform;
                        h.transform=key;
                        params.dlss.motion[guide]=mv;
                    }
#endif
                    if (moving && (h.object&SurfaceMotionRefracted))
                        tiles.vote(tiles.index(pixel.x,pixel.y));
                }
            }
        }
    }
#endif
    if(params.dlss.enabled && params.dlss.reflectionMotion && prd->denoise && prd->depth==1){
        const auto pixel=optixGetLaunchIndex();const unsigned image=pixel.y*params.width+pixel.x;
        const unsigned guide=(params.height-1-pixel.y)*params.width+pixel.x;
        float3 previousPoint=wldPos;bool valid=false;
        if(const auto* motion=dlssFindInstance(params.dlss.instances,params.dlss.instanceCount,gas,optixGetInstanceId())){
            if(motion->flags&DlssMotionHistoryValid){
                float3 previous=objPos;valid=true;
#if _P_TYPE_ == 0
                if(!clusterHit && !structuredHit){
                    const auto indices=attrs.vertex_idx;
                    valid=motion->vertices && indices.x<motion->vertexCount && indices.y<motion->vertexCount && indices.z<motion->vertexCount;
                    if(valid)previous=interp(attrs.barys2,motion->vertices[indices.x],motion->vertices[indices.y],motion->vertices[indices.z]);
                }
#endif
                previousPoint=dlssPreviousPoint(*motion,previous,params.dlss_previous_camera.eye);
            }
        }
        dlssWriteReflection(params,guide,image,optixGetWorldRayOrigin(),wldPos,previousPoint,valid);
        prd->denoise=false;
    }
//    mats.subsurface = prd->depth>2?0:mats.subsurface;
    bool next_ray_is_going_inside = false;
    //mats.sssParam = mats.subsurface>0 ? mats.subsurface*mats.sssParam : mats.sssParam;
    //mats.subsurface = mats.subsurface>0 ? 1 : 0;

    /* MODME */
    if(prd->diffDepth>=2)
        mats.roughness = clamp(mats.roughness, 0.3f,0.99f);
    else if(prd->diffDepth>=1)
        mats.roughness = clamp(mats.roughness, 0.1f,0.99f);

    if(prd->isSS == true) {
        //mats.basecolor = vec3(1.0f);
        mats.roughness = max(mats.roughness , 0.1f);
        mats.anisotropic = 0.0f;
        mats.sheen = 0.0f;
        mats.clearcoat = 0.0f;
        mats.specTrans = 0.0f;
        mats.specular = 0.0f;
        //mats.ior = 1.0f;
        if(mats.subsurface==0.0f){
            prd->alphaHit = true;
            prd->_tmin_ = optixGetRayTmax();
            prd->origin = prd->origin;
            return;
        }
        if(mats.subsurface>0.0f && dot(normalize(ray_dir), shadingNorm)<0.0f){

            prd->attenuation = make_float3(0.0f,0.0f,0.0f);
            CUR_TOTAL_TRANS  = make_float3(0.0f,0.0f,0.0f);
            prd->radiance = make_float3(0.0f,0.0f,0.0f);
            prd->done = true;
            return;
        }
    }

    if (zenoSharcIsPass(params.sharc, SharcPass::Update)) {
        mats.roughness = fmaxf(mats.roughness, params.sharc.roughnessMin);
    }

    const float3 sharcMaterialDemodulation = zenoSharcMaterialDemodulation(mats, params.sharc);

    if(prd->depth==0&&mats.flatness)
    {
        prd->radiance = make_float3(0.0f);
        prd->done = true;
        return;
    }
    if(mats.emissionOnly){
        if (prd->curMatIdx > 0) {
          vec3 sigma_t, ss_alpha;
          //vec3 sigma_t, ss_alpha;
          prd->readMat(sigma_t, ss_alpha);
          if (ss_alpha.x < 0.0f) { // is inside Glass
            auto decay = DisneyBSDF::Transmission(sigma_t, optixGetRayTmax());
            prd->attenuation  *= decay;
            CUR_TOTAL_TRANS   *= decay;
          } else {
            auto decay = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, optixGetRayTmax(), true);
            prd->attenuation *= decay;
            CUR_TOTAL_TRANS  *= decay;
          }
        }
        prd->radiance += CUR_TOTAL_TRANS * mats.emission;
        prd->radianceCache.positionWorld = wldPos + params.cam.eye;
        prd->radianceCache.geometryNormalWorld = attrs.wldNorm;
        prd->radianceCache.throughput = make_float3(0.0f);
        prd->radianceCache.materialDemodulation = make_float3(1.0f);
        prd->radianceCache.radianceDirectionWorld = -normalize(ray_dir);
        prd->radianceCache.pathRoughness = 0.0f;
        prd->radianceCache.segmentLength = cacheSegmentLength;
        prd->radianceCache.radianceDirectionWeight = 0.0f;
        prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::Surface);
        prd->radianceCache.queryEligible = 0u;
        prd->done = true;
        return;
    }

    const bool sharcDebugMode = prd->sharcQuery && params.sharc.debugMode != 0u;
    const bool sharcQueryEligible =
        prd->sharcQuery && !prd->done &&
        (prd->depth > 0u || sharcDebugMode) && cacheIncomingVacuum &&
        !mats.flatness && !mats.isHair && mats.subsurface <= 0.0f;
    if (sharcQueryEligible && zenoSharcIsPass(params.sharc, SharcPass::Query)) {
        const SharcParameters sharcParameters = zenoSharcBuildParameters(params.sharc, params.cam.eye);
        const SharcHitData hit = zenoSharcHitData(wldPos + params.cam.eye, attrs.wldNorm, sharcMaterialDemodulation, -normalize(ray_dir), 0.0f);
        const uint gridLevel = HashGridGetLevel(hit.positionWorld, sharcParameters.hashGridParameters);
        const float voxelSize = HashGridGetVoxelSize(gridLevel, sharcParameters.hashGridParameters);
        const float clampedRoughness = fminf(fmaxf(prd->radianceCache.pathRoughness, 0.0f), 0.99f);
        const float alpha = clampedRoughness * clampedRoughness;
        const float alpha2 = alpha * alpha;
        const float footprint = cacheSegmentLength * sqrtf(0.5f * alpha2 / fmaxf(1.0f - alpha2, 1.0e-6f));

        float3 cachedRadiance = {};
        const bool cacheHit = SharcGetCachedRadiance(sharcParameters, hit, cachedRadiance, false);
        if (cacheHit) {
            cachedRadiance = zenoSharcSanitizeSignal(cachedRadiance);
        }
        if (sharcDebugMode) {
            prd->radiance = cacheHit ? cachedRadiance : make_float3(0.0f);
            prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::None);
            prd->hit_type = DIFFUSE_HIT;
            prd->done = true;
            prd->depth++;
            prd->volume_depth = 0;
            return;
        }
        if (cacheSegmentLength > voxelSize * 1.7320508075688772f &&
            footprint > voxelSize && cacheHit) {
            prd->radiance = cachedRadiance;
            prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::None);
            prd->hit_type = DIFFUSE_HIT;
            prd->done = true;
            prd->depth++;
            prd->volume_depth = 0;
            return;
        }
    }

    float is_refl;
    float3 inDir = ray_dir;
    vec3 wi = vec3(0.0f);
    float pdf = 0.0f;
    float rPdf = 0.0f;
    float fPdf = 0.0f;
    float rrPdf = 0.0f;

    float3 T = geoNormalFlipped?-attrs.T:attrs.T;
    float3 B = attrs.B;
    float3 N = shadingNorm;

    if(clusterHit || structuredHit || coated) {
        // Normal mapping and the grazing correction change N. Project the
        // authored tangent onto that final normal so world/local BSDF
        // transforms remain inverses, retaining mirrored UV handedness.
        const float handedness=dot(cross(static_cast<float3>(attrs.N),T),B)<0.f?-1.f:1.f;
        const float3 tangent=T-dot(T,N)*N;
        const float length2=dot(tangent,tangent);
        if(length2>1.e-12f) {
            T=tangent/sqrtf(length2);
            B=handedness*cross(N,T);
        } else {T={};B={};}
    }

    if (float3{}==T || float3{}==B)
    {
        Onb a(N);
        T = a.m_tangent;
        B = a.m_binormal;
    }

    DisneyBSDF::SurfaceEventFlags flag;
    DisneyBSDF::PhaseFunctions phaseFuncion;
    vec3 extinction;
    vec3 reflectance = vec3(0.0f);
    bool isDiff = false;
    bool isSS = false;
    bool isTrans = false;
    flag = DisneyBSDF::scatterEvent;

    if(prd->depth>1 && mats.roughness>0.4) mats.specular = 0.0f;

    if (prd->sssDepth > 0) mats.subsurface = 0.f;
    // Over deep water most transmitted paths go dark. At one sample per
    // pixel newly exposed ocean can otherwise go many frames without a sky
    // reflection. Keep at least a quarter of the draws for transmission when
    // raising the reflection probability (at most 4x transmission weight).
    float branchWeight = 1.f;
    while(DisneyBSDF::SampleDisney3(
                prd->seed,
                mats,
                T,
                B,
                N,
                prd->geometryNormal,
                -normalize(ray_dir),
                mats.thin,
                next_ray_is_going_inside,
                wi,
                reflectance,
                rPdf,
                fPdf,
                flag,
                prd->medium,
                extinction,
                isDiff,
                isSS,
                isTrans,
                prd->minSpecRough,
                oceanInterface ? reflectionFloor * fminf(mats.specTrans,1.f) : 0.f,
                branchWeight,snowResponse
                )  == false)
        {
            isSS = false;
            isDiff = false;
            prd->samplePdf = fPdf;
            reflectance = fPdf>0?(reflectance/fPdf):vec3(0.0f);
            prd->done = fPdf>0?true:prd->done;
            flag = DisneyBSDF::scatterEvent;
        }

    if (isBadVector(wi)) {
        prd->done = true;
        prd->depth += 1;
        return;
    }

    if constexpr (structuredGeometry::water)
        prd->oceanReflection = oceanInterface && prd->hit_type == SPECULAR_HIT && !isTrans;
    prd->samplePdf = fPdf;
    reflectance = fPdf>0?(reflectance/fPdf):vec3(0.0f);
    reflectance = clamp(reflectance, vec3(0),vec3(1));
    reflectance *= branchWeight;
    prd->done = fPdf>0?prd->done:true;
    prd->isSS = isSS;
    pdf = 1.0;
    if(isDiff || prd->diffDepth>0){
        prd->diffDepth++;
    }

    bool coming_out_from_sss = false;
    bool going_in_to_sss = false;

    bool inToOut = false;
    bool outToIn = false;

    bool istransmission = dot(vec3(prd->geometryNormal), vec3(wi)) * dot(vec3(prd->geometryNormal), vec3(-normalize(ray_dir)))<0;
    if(istransmission || flag == DisneyBSDF::diracEvent) {
    //if(flag == DisneyBSDF::transmissionEvent || flag == DisneyBSDF::diracEvent) {
        next_ray_is_going_inside = dot(vec3(prd->geometryNormal),vec3(wi))<=0;
    }
    coming_out_from_sss = !mats.thin && mats.subsurface > 0.f && !isSS && istransmission;
    prd->sssDepth+=coming_out_from_sss?1:0;

    if(mats.thin || mats.doubleSide)
    {
        if (prd->curMatIdx > 0) {
            vec3 sigma_t, ss_alpha;
            prd->readMat(sigma_t, ss_alpha);

            vec3 trans;
            if (ss_alpha.x<0.0f) { // is inside Glass
                trans = DisneyBSDF::Transmission(sigma_t, optixGetRayTmax());
            } else {
                trans = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, optixGetRayTmax(), true);
            }
            prd->attenuation *= trans;
            CUR_TOTAL_TRANS  *= trans;
        }

        next_ray_is_going_inside = false;

    }else{

        //if(flag == DisneyBSDF::transmissionEvent || flag == DisneyBSDF::diracEvent) {
        if(istransmission || flag == DisneyBSDF::diracEvent) {
            if(next_ray_is_going_inside){

                    outToIn = true;
                    inToOut = false;

                    prd->medium = DisneyBSDF::PhaseFunctions::isotropic;

                    if (prd->curMatIdx > 0) {
                        vec3 sigma_t, ss_alpha;
                        //vec3 sigma_t, ss_alpha;0
                        prd->readMat(sigma_t, ss_alpha);
                        if (ss_alpha.x < 0.0f) { // is inside Glass
                            auto decay = DisneyBSDF::Transmission(sigma_t, optixGetRayTmax());
                            prd->attenuation  *= decay;
                            CUR_TOTAL_TRANS   *= decay;
                        } else {
                            auto decay = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, optixGetRayTmax(), true);
                            prd->attenuation  *= decay;
                            CUR_TOTAL_TRANS   *= decay;
                        }
                    }
                    prd->channelPDF = vec3(1.0f/3.0f);
                    if (isTrans) {
                        vec3 channelPDF = vec3(1.0f/3.0f);
                        prd->pushMat(extinction);
                        prd->isSS = false;
                        prd->scatterDistance = mats.scatterDistance;
                        prd->maxDistance = mats.scatterStep ? DisneyBSDF::SampleDistance(prd->seed, prd->scatterDistance) : 1e16f;
                        // A closed ocean has a second surface thousands of kilometres
                        // away. For pure absorption exp(-104) rounds to zero even
                        // with float subnormals. Keep the full range for clear channels.
                        if (sphericalOcean && !mats.scatterStep) {
                            const float least = fminf(extinction.x, fminf(extinction.y, extinction.z));
                            if (least > 0.f)
                                prd->maxDistance = fminf(prd->maxDistance, 105.f / least);
                        }
                    } else {
                        prd->sssAttenBegin = prd->attenuation;
                        prd->sssDirBegin = -ray_dir;

                        prd->attenuation *= vec3(1.0f);

                        //prd->maxDistance = DisneyBSDF::SampleDistance2(prd->seed, vec3(prd->attenuation/prd->sssAttenBegin) * prd->ss_alpha, prd->sigma_t, prd->channelPDF);
                        prd->maxDistance = DisneyBSDF::sample_scatter_distance(prd->attenuation,prd->sigma_t*prd->ss_alpha, prd->sigma_t,prd->seed,prd->channelPDF);

                        going_in_to_sss = true;
                        //here is the place caused inf ray:fixed
//                        auto min_sg = fmax(fmin(fmin(prd->sigma_t.x, prd->sigma_t.y), prd->sigma_t.z), 1e-8f);
//
//                        //what should be the right value???
//                        prd->maxDistance = max(prd->maxDistance, 10/min_sg);
                        //printf("maxdist:%f\n",prd->maxDistance);
                        // already calculated in BxDF
                        prd->pushMat(prd->sigma_t, prd->ss_alpha);
                        prd->isSS = true;
                        prd->scatterDistance = mats.scatterDistance;
                    }
            }
            else{

                outToIn = false;
                inToOut = true;
                float3 trans = make_float3(1,1,1);
                vec3 sigma_t, ss_alpha;
                prd->readMat(sigma_t, ss_alpha);

                if(prd->curMatIdx==0)
                {
                    trans = vec3(1.0f);
                }
                else if (ss_alpha.x<0.0f) { // Glass
                    trans = DisneyBSDF::Transmission(sigma_t, optixGetRayTmax());
                } else {
                    trans = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, optixGetRayTmax(), true);

                }

                prd->attenuation *= trans;
                CUR_TOTAL_TRANS  *= trans;



                if(prd->curMatIdx>0)
                {
                    prd->popMat(sigma_t, ss_alpha);

                    prd->medium = (prd->curMatIdx == 0) ? DisneyBSDF::PhaseFunctions::vacuum
                                                        : DisneyBSDF::PhaseFunctions::isotropic;
                    if(prd->curMatIdx==0)
                    {
                        prd->isSS = false;
                        prd->maxDistance = 1e16;
                    }
                    else if (ss_alpha.x < 0.0f) {
                        prd->isSS = false;
                        prd->maxDistance = 1e16;
                    } else //next ray in 3s object
                    {
                        prd->isSS = true;
                        //prd->maxDistance = DisneyBSDF::SampleDistance2(prd->seed, vec3(prd->attenuation/prd->sssAttenBegin) * ss_alpha,
                                                                       //sigma_t, prd->channelPDF);
                        prd->maxDistance = DisneyBSDF::sample_scatter_distance(prd->attenuation,
                                                                               sigma_t*ss_alpha, sigma_t,prd->seed,prd->channelPDF);
                    }
                }else
                {
                    prd->medium = DisneyBSDF::PhaseFunctions::vacuum;
                    prd->isSS = false;
                    prd->maxDistance = 1e16;
                }
            }
        }else{
            if(prd->medium == DisneyBSDF::PhaseFunctions::isotropic){
                    vec3 trans = vec3(1.0f);
                    vec3 sigma_t, ss_alpha;
                    prd->readMat(sigma_t, ss_alpha);
                    prd->isSS = false;
                    if(prd->curMatIdx==0)
                    {
                        prd->maxDistance = 1e16f;
                    }
                    else if (ss_alpha.x<0.0f) { // Glass
                        trans = DisneyBSDF::Transmission(sigma_t, optixGetRayTmax());
                        vec3 channelPDF = vec3(1.0f/3.0f);
                        prd->maxDistance = mats.scatterStep ? DisneyBSDF::SampleDistance2(prd->seed, sigma_t, sigma_t, channelPDF) : 1e16f;
                    } else { // SSS
                        trans = DisneyBSDF::Transmission2(sigma_t * ss_alpha, sigma_t, prd->channelPDF, optixGetRayTmax(), true);
                        //prd->maxDistance = DisneyBSDF::SampleDistance2(prd->seed, vec3(prd->attenuation/prd->sssAttenBegin) * ss_alpha, sigma_t, prd->channelPDF);
                        prd->maxDistance = DisneyBSDF::sample_scatter_distance(prd->attenuation,sigma_t*ss_alpha, sigma_t,prd->seed,prd->channelPDF);
                        prd->isSS = true;
                    }
                    prd->attenuation *= trans;
                    CUR_TOTAL_TRANS  *= trans;
            }
            else
            {
                prd->isSS = false;
                prd->medium = DisneyBSDF::PhaseFunctions::vacuum;
                prd->channelPDF = vec3(1.0f/3.0f);
                prd->maxDistance = 1e16f;
            }
        }
    }

    prd->medium = next_ray_is_going_inside?DisneyBSDF::PhaseFunctions::isotropic : (prd->curMatIdx==0?DisneyBSDF::PhaseFunctions::vacuum : DisneyBSDF::PhaseFunctions::isotropic);
    prd->attenuation *= reflectance;
    if(mats.subsurface>0 && (mats.thin || mats.doubleSide) && istransmission){
        CUR_TOTAL_TRANS *= reflectance;
    }

    prd->attenuation *= coming_out_from_sss?reflectance:vec3(1.0f);
    CUR_TOTAL_TRANS  *= coming_out_from_sss?reflectance:vec3(1.0f);
//    if(prd->depth_diff>=3)
//        mats.roughness = clamp(mats.roughness, 0.5f,0.99f);

    auto evalBxDF = [&](const float3& _wi_, const float3& _wo_, float& thisPDF) -> float3 {

        const auto& L = _wi_; // pre-normalized
        const vec3& V = _wo_; // pre-normalized
        auto& rd = reinterpret_cast<vec3&>(prd->aov[0]);
        auto& rs = reinterpret_cast<vec3&>(prd->aov[1]);
        auto& rt = reinterpret_cast<vec3&>(prd->aov[2]);
        float3 lbrdf = DisneyBSDF::EvaluateDisney3(vec3(1.0f), mats, L, V, T, B, N,prd->geometryNormal,
            mats.thin, flag == DisneyBSDF::transmissionEvent ? inToOut : next_ray_is_going_inside, thisPDF, rrPdf,
            dot(N, L), rd, rs, rt,snowResponse);

        return lbrdf;
    };

    vec3 auxRadiance = {};
    auto taskAux = [&](const vec3& radiance) {
        auxRadiance = auxRadiance + radiance;
    };

    ShadowPRD shadowPRD {};
    shadowPRD.samplerPixel=prd->samplerPixel;shadowPRD.samplerOffset=prd->samplerOffset;
    shadowPRD.samplerDimension=zeno_path_sampling::ShadowBase+unsigned(prd->depth)*zeno_path_sampling::ShadowStride;
    shadowPRD.seed = prd->seed;
    rnd(shadowPRD.seed);rnd(shadowPRD.seed);rnd(shadowPRD.seed);rnd(shadowPRD.seed);
    shadowPRD.depth = prd->depth;
    shadowPRD.textureConeWidth=prd->textureConeWidth+optixGetRayTmax()*prd->textureConeSpread;
    shadowPRD.textureConeSpread=prd->textureConeSpread;
    shadowPRD.attanuation = make_float3(1.0f, 1.0f, 1.0f);

    float3 frontPos, backPos;
    float3 sfrontPos, sbackPos;
    if (wldOffset > 0) {
        SelfIntersectionAvoidance::offsetSpawnPoint( frontPos, backPos, wldPos, prd->geometryNormal, wldOffset);
    } else {
        frontPos = wldPos;
        backPos = wldPos;
    }

    shadowPRD.origin = dot(wi, vec3(prd->geometryNormal)) > 0 ? frontPos : backPos;
    shadowPRD.origin = (isSS&&istransmission&&!mats.thin&&mats.subsurface>0)?frontPos : shadowPRD.origin;
#if _P_TYPE_==2
    shadowPRD.origin = mats.isHair ? backPos : shadowPRD.origin;
#endif
    shadowPRD.origin = shadowPRD.origin + float3(bezierOff);
    auto shadingP = frontPos + params.cam.eye; // world space
    if(mats.subsurface>0 && (mats.thin || mats.doubleSide) && istransmission){
        shadingP = backPos + params.cam.eye;
    }

    prd->radiance = {};
    prd->direction = normalize(wi);
    prd->origin = dot(prd->direction, prd->geometryNormal) > 0 ? frontPos : backPos;

    prd->_tmin_ = 0.0f;

    shadowPRD.ShadowNormal = dot(wi, vec3(prd->geometryNormal)) > 0 ? prd->geometryNormal:-prd->geometryNormal;

    // Select the side for a direct light independently of the continuation
    // ray. Starting sky visibility below the water tints the sun a second time.
    float3 backShadowOrigin;
    if (oceanInterface) {
        shadowPRD.ShadowNormal = prd->geometryNormal;
        shadowPRD.origin = frontPos + float3(bezierOff);
        backShadowOrigin = backPos + float3(bezierOff);
    }
    const auto* oppositeOrigin = oceanInterface ? &backShadowOrigin : nullptr;

    {
        if (coming_out_from_sss) {
            mats.subsurface = 0.f;
            mats.specular = 0.f;
            mats.basecolor = vec3(1.f);
        }
        auto vdir = dot(prd->sssDirBegin,prd->geometryNormal)>0?prd->sssDirBegin:prd->direction;
        const float3 directRayDir = coming_out_from_sss ? -vdir : ray_dir;
#if !defined(ZENO_SHADER_MNEE) || ZENO_SHADER_MNEE
        if (rt_data->causticReceiver) {
            auto taskMnee = [&](const LightSampleRecord& lightSample,
                                const float3& lightEmission,
                                bool lightFixedDirection,
                                bool lightDoubleSided,
                                float3& mneeRadiance,
                                float3& mneeIllumination) {
                float3 receiverDirection = {};
                const bool handled = Mnee::kernel_path_mnee_sample(shadingP - params.cam.eye,
                                                  lightSample,
                                                  lightEmission,
                                                  lightFixedDirection,
                                                  lightDoubleSided,
                                                  shadowPRD.seed,
                                                  shadowPRD,
                                                  receiverDirection,
                                                  mneeIllumination);
                if (!handled) {
                    return false;
                }

                float receiverPdf = 0.0f;
                const float3 receiverBsdf = evalBxDF(receiverDirection, normalize(-directRayDir), receiverPdf);
                mneeRadiance = mneeIllumination * receiverBsdf;
                return true;
            };
            DirectLighting<true>(shadowPRD, shadingP, directRayDir, evalBxDF, &taskAux, oppositeOrigin, &taskMnee);
        }
        else
#endif
        {
            // Reject zero-contribution sky samples before tracing through waves.
            // Only the reduced water layout rules out both shadow receivers
            // (which need visibility) and hair (which consumes path RNG).
#ifdef ZENO_WATER_EARLY_BSDF
            constexpr bool evaluateFirst = true;
#else
            constexpr bool evaluateFirst = false;
#endif
            DirectLighting<true, evaluateFirst>(shadowPRD, shadingP, directRayDir, evalBxDF, &taskAux, oppositeOrigin);
        }

#if defined(ZENO_WATER_REFLECTION) && _P_TYPE_ != 2
        if(params.water.reflectionMask && prd->depth==0 && !mats.shadowReceiver && !mats.isHair &&
           !mats.emissionOnly && !coming_out_from_sss && mats.specTrans<1.f) {
            // The bounce is independent of direct sun visibility. In
            // particular, a wall facing away from the sun can still receive it.
            const float3 direct=shadowPRD.radiance;
            float3 focused=make_float3(0.f);
            auto remaining=params.water.reflectionMask;
            while(remaining) {
                const unsigned slot=__ffsll(remaining)-1;
                remaining&=remaining-1;
                waterReflection::Beam beam;
                if(!waterReflection::sample(slot,frontPos,prd->geometryNormal,shadowPRD,beam))continue;
                float pdf=0.f,reverse=0.f;
                vec3 diffuse{},specular{},transmission{};
                const auto bsdf=DisneyBSDF::EvaluateDisney3(vec3(1.f),mats,beam.wi,-ray_dir,T,B,N,
                    prd->geometryNormal,mats.thin,false,pdf,reverse,dot(N,beam.wi),diffuse,specular,transmission,snowResponse);
                focused+=beam.energy*bsdf;
            }
            shadowPRD.radiance=direct+focused;
            // The caustic moves independently of the receiver's motion guide.
            // Keep a small fraction in RR for edge stability. Preserve the full
            // radiance above for path accumulation, captures and RR fallback.
            if(params.water.reflectionLayer && !going_in_to_sss && prd->volume_depth==0 &&
               prd->samplerPixel<params.width*params.height &&
               params.sharc.pass!=static_cast<unsigned>(SharcPass::Update) && lengthSquared(focused)>0.f)
                params.water.reflectionLayer[prd->samplerPixel]=
                    zeno_water_device::packReflection(.86f*focused*CUR_TOTAL_TRANS);
        }
#endif
        if(mats.shadowReceiver && 0==prd->depth)
        {
            prd->origin = ray_orig;
            prd->direction = ray_dir;

            prd->attenuation = attenuation * shadowPRD.attanuation;

            prd->alphaHit = true;
            prd->_tmin_ = optixGetRayTmax();
            return;
        }

        float3 weight = CUR_TOTAL_TRANS * (going_in_to_sss?0:1);
        prd->radiance = shadowPRD.radiance * weight;
        if (prd->__aov__) {
            prd->aov[0] *= auxRadiance * vec3(weight);
            prd->aov[1] *= auxRadiance * vec3(weight);
            prd->aov[2] *= auxRadiance * vec3(weight);
        }
    }

    if (prd->medium != DisneyBSDF::vacuum) {
        prd->_mask_ = (uint8_t)(EverythingMask ^ VolumeMatMask);
    } else {
        prd->_mask_ = EverythingMask;
    }

    prd->radiance += CUR_TOTAL_TRANS  * mats.emission;
    prd->textureConeWidth+=optixGetRayTmax()*prd->textureConeSpread;
    prd->textureConeSpread=fminf(prd->textureConeSpread+(isDiff?1.f:.5f*mats.roughness*mats.roughness),1.f);
    // The disabled pass is an OptiX bound value. Avoid carrying cache-only
    // inputs across the shadow trace when no radiance cache consumes them.
    if (params.sharc.pass != static_cast<uint32_t>(SharcPass::Disabled)) {
        prd->radianceCache.positionWorld = wldPos + params.cam.eye;
        prd->radianceCache.geometryNormalWorld = attrs.wldNorm;
        prd->radianceCache.throughput = reflectance;
        prd->radianceCache.materialDemodulation = sharcMaterialDemodulation;
        prd->radianceCache.radianceDirectionWorld = -normalize(ray_dir);
        prd->radianceCache.pathRoughness += isDiff ? 1.0f : mats.roughness;
        prd->radianceCache.segmentLength = cacheSegmentLength;
        prd->radianceCache.radianceDirectionWeight = (params.sharc.shEncoding != 0u && !isDiff)
                ? 1.0f - fminf(fmaxf(mats.roughness, 0.0f), 1.0f) : 0.0f;
        prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::Surface);
        prd->radianceCache.queryEligible =
            cacheIncomingVacuum && !mats.emissionOnly &&
            !mats.flatness && !mats.isHair && mats.subsurface <= 0.0f;
    }
    prd->depth++;

    prd->volume_depth = 0;
}
