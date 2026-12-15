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
#include "Mnee.h"
#include "SharcDevice.h"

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

extern "C" __global__ void __anyhit__shadow_cutout()
{
    auto rt_data = (HitGroupData*)optixGetSbtDataPointer();
    auto dc_index = rt_data->dc_index;

    auto prd = getPRD<ShadowPRD>();
    prd->radiance = make_float3(0,0,0);
    bool opaque = rt_data->opacity == +1.0f;
    bool useomm = rt_data->opacity == -1.0f;
    
    auto skip = opaque;
    if (useomm) {
        skip |= prd->depth <= 1 && rt_data->binaryShadowTestDirectRay;
        skip |= prd->depth >= 2 && rt_data->binaryShadowTestIndirectRay;
    }
    if (skip) {
            prd->attanuation = {};
            optixTerminateRay();
            return;
    }

    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint               primIdx = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    MatInput attrs {};
    attrs.ptype = optixGetPrimitiveType();
    attrs.gas = gas;
    attrs.priIdx = primIdx;
    attrs.sbtIdx = sbtGASIndex;
    attrs.instId = optixGetInstanceId();
    attrs.instIdx = optixGetInstanceIndex();
    attrs.rayLength = optixGetRayTmax();
    attrs.isBackFace = optixIsBackFaceHit();
    attrs.seed = prd->seed;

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
    // sphere center (q.x, q.y, q.z), sphere radius q.w
    optixGetSphereData( gas, primIdx, sbtGASIndex, 0.f, &q );

    wldPos = P;
    objPos = optixTransformPointFromWorldToObjectSpace( wldPos );

    float3& _center_object_ = *(float3*)&q; 

    objNorm  = ( objPos - _center_object_ ) / q.w;
    wldNorm  = normalize( optixTransformNormalFromObjectToWorldSpace( objNorm ) );

    auto _origin_object_ = optixGetObjectRayOrigin();
    bool sphere_external_ray = length(_origin_object_ - _center_object_) > q.w;

    wldNorm = faceforward( wldNorm, -ray_dir, wldNorm );
#else

    float3 _vertices_[3];
    attrs.vertices = _vertices_;
    const float3& v0 = _vertices_[0];
    const float3& v1 = _vertices_[1];
    const float3& v2 = _vertices_[2];
    optixGetTriangleVertexData( gas, primIdx, sbtGASIndex, 0, _vertices_);

    float2 barys = optixGetTriangleBarycentrics();
    objPos = interp(barys, v0, v1, v2);
    objNorm = normalize(cross(v1-v0, v2-v0));

    wldPos = optixTransformPointFromObjectToWorldSpace(objPos);
    wldNorm = optixTransformNormalFromObjectToWorldSpace(objNorm);
    wldNorm = normalize(wldNorm);

    let gas_ptr = (void**)optixGetGASPointerFromHandle(gas);
    let idx_ptr = reinterpret_cast<uint3*>(  *(gas_ptr-1) );
    attrs.vertex_idx = idx_ptr[primIdx];

    attrs.barys2 = barys;
    attrs.N = reinterpret_cast<TriangleInput&>(attrs).interpNorm();
    attrs.T = reinterpret_cast<TriangleInput&>(attrs).interpTang();
#endif

    attrs.isShadowRay = true;
    MatOutput mats = optixDirectCall<MatOutput, cudaTextureObject_t[], MatInput&>( dc_index, rt_data->textures, attrs );
    shadingNorm = mats.nrm;
    shadingNorm = faceforward( shadingNorm, -ray_dir, shadingNorm );

    if(mats.shadowReceiver > 0.0f) {
        optixIgnoreIntersection();
        return;
    }
    
    //end of material computation
    //mats.metallic = clamp(mats.metallic,0.01, 0.99);
    //mats.roughness = clamp(mats.roughness, 0.01f,0.99f);

    auto opacity = mats.opacity;
    auto specTrans = mats.specTrans;
    auto ior = mats.ior;
    auto thin = mats.thin;

    //opacity = clamp(opacity, 0.0f, 0.99f);
    // Stochastic alpha test to get an alpha blend effect.
    if (opacity >0.99f) // No need to calculate an expensive random number if the test is going to fail anyway.
    {
        optixIgnoreIntersection();
        return;
    }
    else
    {
        //roll a dice
        float p = rnd(prd->seed);

        float skip = opacity;
        #if (_P_TYPE_==1)
            if (sphere_external_ray) {
                skip *= opacity;
            }
        #endif

        if (p < skip){
            optixIgnoreIntersection();
            return;
        }else{
          if(mats.isHair>0.5f)
          {
             vec3 extinction = exp( - DisneyBSDF::CalculateExtinction(mats.sssParam,1.0f) );
             if(p<min(min(extinction.x, extinction.y), extinction.z))
             {
               optixIgnoreIntersection();
               return;
             }
          }
        }

        prd->attanuation = vec3(0);
        optixTerminateRay();
        return;
    }
}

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

extern "C" __global__ void __closesthit__radiance()
{
    RadiancePRD* prd = getPRD();
    prd->radiance = make_float3(0,0,0);
    const auto attenuation = prd->attenuation;
    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint               primIdx = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    let rt_data = (HitGroupData*)optixGetSbtDataPointer();

    MatInput attrs {};
    attrs.ptype = optixGetPrimitiveType();
    attrs.gas = gas;
    attrs.priIdx = primIdx;
    attrs.sbtIdx = sbtGASIndex;
    attrs.instId = optixGetInstanceId();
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
    optixGetSphereData( gas, primIdx, sbtGASIndex, 0.0f, &q );
    float3& sphere_center = *(float3*)&q;
    const float3 localOrigin = optixGetObjectRayOrigin() - sphere_center;
    const float3 localDirection = optixGetObjectRayDirection();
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
    attrs.vertices = _vertices_;
    const float3& v0 = _vertices_[0];
    const float3& v1 = _vertices_[1];
    const float3& v2 = _vertices_[2];
    optixGetTriangleVertexData(gas, primIdx, sbtGASIndex, 0, _vertices_);

    const float2 barys = optixGetTriangleBarycentrics();
    SelfIntersectionAvoidance::getSafeTriangleSpawnOffset( objPos, objNorm, objOffset, v0, v1, v2, barys );
    SelfIntersectionAvoidance::transformSafeSpawnOffset( wldPos, wldNorm, wldOffset, objPos, objNorm, objOffset );
    
    if (isBadVector(wldNorm)) 
    {  
        prd->done = true;
        return;
    }

    let gas_ptr = (void**)optixGetGASPointerFromHandle(gas);
    let idx_ptr = reinterpret_cast<uint3*>(  *(gas_ptr-1) );
    attrs.vertex_idx = idx_ptr[primIdx];

    uint16_t* mat_ptr = reinterpret_cast<uint16_t*>(*(gas_ptr-6) );
    if ((uint64_t)mat_ptr != 0) {
        dc_index = mat_ptr[primIdx];
    }

    attrs.barys2 = barys;
    attrs.N = reinterpret_cast<const TriangleInput&>(attrs).interpNorm();
    attrs.T = reinterpret_cast<const TriangleInput&>(attrs).interpTang();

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
    MatOutput mats = optixDirectCall<MatOutput, cudaTextureObject_t[], MatInput&>(rt_data->dc_index , rt_data->textures, attrs );

    if(mats.shadowReceiver>0.0f && 1<=prd->depth)
    {   
        prd->origin = ray_orig;
        prd->direction = ray_dir;
        prd->alphaHit = true;
        prd->_tmin_ = optixGetRayTmax();
        return;
    }

    prd->mask_value = mats.mask_value;
    prd->geometryNormal = attrs.wldNorm;
    bool geoNormalFlipped = false;
    if(mats.doubleSide>0.5f || mats.thin>0.5f) {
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
        prd->alphaDepth += mats.emissionOnly>0.5?1:0;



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
    shadingNorm = geoNormalFlipped?-mats.nrm:mats.nrm;

#if (_P_TYPE_!=0)
    mats.smoothness = 0;
#else
    if (mats.smoothness > 0 && mats.shadowTerminatorOffset > 0) {

        auto barys3 = vec3(1-barys.x-barys.y, barys.x, barys.y);
        let nrm_ptr = reinterpret_cast<ushort3*>(*(gas_ptr-4) );
        float c = geoNormalFlipped?-1.0f:1.0f;
        float3 n0 = normalize( decodeHalf(nrm_ptr[ attrs.vertex_idx.x ]) );
        float3 n1 = normalize( decodeHalf(nrm_ptr[ attrs.vertex_idx.y ]) );
        float3 n2 = normalize( decodeHalf(nrm_ptr[ attrs.vertex_idx.z ]) );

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

    if (prd->denoise && prd->depth==0) {

        prd->denoiser_albedo = denoiserPack3(mats.basecolor);
        prd->denoiser_normal = denoiserPack3(shadingNorm);
        if (params.dlss.enabled) {
            const auto pixel = optixGetLaunchIndex();
            const unsigned imageIndex = pixel.y * params.width + pixel.x;
            const unsigned guideIndex = (params.height - 1 - pixel.y) * params.width + pixel.x;
            if (params.dlss.historyValid) {
                const auto *motion = dlssFindInstance(params.dlss.instances, params.dlss.instanceCount,
                                                       gas, (const float *)attrs.objectToWorld);
                if (motion) {
                    float3 previous = objPos;
                    bool valid = false;
#if _P_TYPE_ == 0
                    const auto indices = attrs.vertex_idx;
                    if (motion->vertices && indices.x < motion->vertexCount &&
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
                        const float3 point = dlssTransformPoint(motion->previous, previous);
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
            const float nv=clamp(fabsf(dot(normalize(shadingNorm),-ray_dir)),0.f,1.f);
            const float3 diffuse=clamp(mix(base,mats.sssColor,mats.subsurface)*
                ((1.f-metallic)*(1.f-transmission)),0.f,1.f);
            const float3 specular=dlssSpecularAlbedo(f0,mats.roughness,nv);
            const auto guide=params.dlss.materialGuides ? dlssMaterialGuide(diffuse,specular,mats.roughness) :
                DlssMaterialGuide{diffuse,specular,mats.roughness};
            const auto previousNx=params.dlss.diffuse[guideIndex].w,previousNy=params.dlss.specular[guideIndex].w;
            params.dlss.diffuse[guideIndex] = denoiserPack4(guide.diffuse, 1.f);
            params.dlss.specular[guideIndex] = denoiserPack4(guide.specular, 1.f);
            if(params.dlss.reflectionMotion){params.dlss.diffuse[guideIndex].w=previousNx;params.dlss.specular[guideIndex].w=previousNy;}
            params.normal_buffer[imageIndex].w = denoiserHalf(guide.roughness);
        }
    }
    if(params.dlss.enabled && params.dlss.reflectionMotion && prd->denoise && prd->depth==1){
        const auto pixel=optixGetLaunchIndex();const unsigned image=pixel.y*params.width+pixel.x;
        const unsigned guide=(params.height-1-pixel.y)*params.width+pixel.x;
        float3 previousPoint=wldPos;bool valid=false;
        if(const auto* motion=dlssFindInstance(params.dlss.instances,params.dlss.instanceCount,gas,(const float*)attrs.objectToWorld)){
            float3 previous=objPos;
#if _P_TYPE_ == 0
            const auto indices=attrs.vertex_idx;
            valid=motion->vertices && indices.x<motion->vertexCount && indices.y<motion->vertexCount && indices.z<motion->vertexCount;
            if(valid)previous=interp(attrs.barys2,motion->vertices[indices.x],motion->vertices[indices.y],motion->vertices[indices.z]);
#else
            valid=true;
#endif
            previousPoint=dlssTransformPoint(motion->previous,previous);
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

    if(prd->depth==0&&mats.flatness>0.5)
    {
        prd->radiance = make_float3(0.0f);
        prd->done = true;
        return;
    }
    if(mats.emissionOnly > 0.5f){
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
        mats.flatness <= 0.5f && mats.isHair <= 0.5f && mats.subsurface <= 0.0f;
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

    mats.subsurface = prd->sssDepth>0?0:mats.subsurface;
    while(DisneyBSDF::SampleDisney3(
                prd->seed,
                mats,
                T,
                B,
                N,
                prd->geometryNormal,
                -normalize(ray_dir),
                mats.thin>0.5f,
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
                prd->minSpecRough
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
        
    prd->samplePdf = fPdf;
    reflectance = fPdf>0?(reflectance/fPdf):vec3(0.0f);
    reflectance = clamp(reflectance, vec3(0),vec3(1));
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
    //istransmission = (istransmission && thin<0.5 && mats.doubleSide==false);
    if(istransmission || flag == DisneyBSDF::diracEvent) {
    //if(flag == DisneyBSDF::transmissionEvent || flag == DisneyBSDF::diracEvent) {
        next_ray_is_going_inside = dot(vec3(prd->geometryNormal),vec3(wi))<=0;
    }
    coming_out_from_sss =  ((mats.thin<0.5f) && mats.subsurface>0 && isSS==false && istransmission);
    prd->sssDepth+=coming_out_from_sss?1:0;

    if(mats.thin>0.5f || mats.doubleSide>0.5f)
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
                        prd->maxDistance = mats.scatterStep>0.5f? DisneyBSDF::SampleDistance(prd->seed, prd->scatterDistance) : 1e16f;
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


                    prd->scatterStep = mats.scatterStep;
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
                        prd->maxDistance = mats.scatterStep>0.5f? DisneyBSDF::SampleDistance2(prd->seed, sigma_t, sigma_t, channelPDF) : 1e16f;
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
    if(mats.subsurface>0 && (mats.thin>0.5 || mats.doubleSide>0.5) && istransmission){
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
        mats.subsurface = coming_out_from_sss?0:mats.subsurface;
        mats.specular = coming_out_from_sss?0:mats.specular;
        mats.basecolor = coming_out_from_sss?vec3(1.0):mats.basecolor;
        float3 lbrdf = DisneyBSDF::EvaluateDisney3(vec3(1.0f), mats, L, V, T, B, N,prd->geometryNormal,
            mats.thin > 0.5f, flag == DisneyBSDF::transmissionEvent ? inToOut : next_ray_is_going_inside, thisPDF, rrPdf,
            dot(N, L), rd, rs, rt);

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
    shadowPRD.attanuation = make_float3(1.0f, 1.0f, 1.0f);
    shadowPRD.nonThinTransHit = (mats.thin < 0.5f && mats.specTrans > 0) ? 1 : 0;

    float3 frontPos, backPos;
    float3 sfrontPos, sbackPos;
    if (wldOffset > 0) {
        SelfIntersectionAvoidance::offsetSpawnPoint( frontPos, backPos, wldPos, prd->geometryNormal, wldOffset);
    } else {
        frontPos = wldPos;
        backPos = wldPos;
    }

    shadowPRD.origin = dot(wi, vec3(prd->geometryNormal)) > 0 ? frontPos : backPos;
    shadowPRD.origin = (isSS&&istransmission&&mats.thin<0.5&&mats.subsurface>0)?frontPos : shadowPRD.origin;
#if _P_TYPE_==2
    shadowPRD.origin = (mats.isHair>0.5)?backPos : shadowPRD.origin;
#endif
    shadowPRD.origin = shadowPRD.origin + float3(bezierOff);
    auto shadingP = frontPos + params.cam.eye; // world space
    if(mats.subsurface>0 && (mats.thin>0.5 || mats.doubleSide>0.5) && istransmission){
        shadingP = backPos + params.cam.eye;
    }

    prd->radiance = {};
    prd->direction = normalize(wi);
    prd->origin = dot(prd->direction, prd->geometryNormal) > 0 ? frontPos : backPos;

    prd->_tmin_ = 0.0f;

    shadowPRD.ShadowNormal = dot(wi, vec3(prd->geometryNormal)) > 0 ? prd->geometryNormal:-prd->geometryNormal;

    {
        //shadowPRD.radiance += (coming_out_from_sss==true && mats.thin<0.5)? float3(mats.basecolor * mats.subsurface) * 0.05f:make_float3(0,0,0);
        mats.subsurface = coming_out_from_sss?0:mats.subsurface;
        mats.specular = coming_out_from_sss?0:mats.specular;
        auto vdir = dot(prd->sssDirBegin,prd->geometryNormal)>0?prd->sssDirBegin:prd->direction;
        const float3 directRayDir = coming_out_from_sss ? -vdir : ray_dir;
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
            DirectLighting<true>(shadowPRD, shadingP, directRayDir, evalBxDF, &taskAux, &taskMnee);
        }
        else {
            DirectLighting<true>(shadowPRD, shadingP, directRayDir, evalBxDF, &taskAux);
        }

        if(mats.shadowReceiver>0.0f && 0==prd->depth)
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
        cacheIncomingVacuum && mats.emissionOnly <= 0.5f &&
        mats.flatness <= 0.5f && mats.isHair <= 0.5f && mats.subsurface <= 0.0f;
    prd->depth++;
    
    prd->volume_depth = 0;
}
