#pragma once
#include "optixPathTracer.h"
#include "DenoiserGuides.h"

#ifdef __CUDACC__
// During the first secondary trace, motion/depth retain the previous primary
// point. Guide alpha channels and the reflection slot retain its previous normal.
// Raygen restores the final primary guides and alpha after that trace.
__device__ inline void dlssWriteReflection(const Params& p,unsigned guide,unsigned image,
    float3 origin,float3 point,float3 previousPoint,bool valid)
{
    float2 flow={0.f,0.f};
    if(p.dlss.historyValid){
        const float2 xy=p.dlss.motion[guide];
        const float3 previousOrigin={xy.x,xy.y,p.dlss.depth[guide]};
        const float3 previousNormal={denoiserFloat(p.dlss.diffuse[guide].w),
            denoiserFloat(p.dlss.specular[guide].w),p.dlss.specularHitDistance[guide]};
        const float4 n=denoiserUnpack4(p.normal_buffer[image]);
        if(valid && isfinite(previousNormal.x) && isfinite(previousNormal.y) && isfinite(previousNormal.z) &&
           isfinite(previousOrigin.z) && dot(previousNormal,previousNormal)>.5f)
            flow=dlssReflectionMotion(p.cam,p.dlss_previous_camera,point,previousPoint,
                origin,previousOrigin,normalize(make_float3(n.x,n.y,n.z)),normalize(previousNormal),p.width,p.height);
        else flow={65504.f,65504.f};
    }
    reinterpret_cast<ushort2*>(p.dlss.specularHitDistance)[guide]=denoiserPackMotion(flow);
}

__device__ inline float3 dlssPreviousNormal(const float* current,const float* previous,float3 n)
{
    // World -> current local normal -> previous world, including nonuniform scale.
    float3 local={current[0]*n.x+current[4]*n.y+current[8]*n.z,
                  current[1]*n.x+current[5]*n.y+current[9]*n.z,
                  current[2]*n.x+current[6]*n.y+current[10]*n.z};
    const float3 a={previous[0],previous[4],previous[8]};
    const float3 b={previous[1],previous[5],previous[9]};
    const float3 c={previous[2],previous[6],previous[10]};
    const float det=dot(a,cross(b,c));
    const float3 result=(cross(b,c)*local.x+cross(c,a)*local.y+cross(a,b)*local.z)/det;
    return normalize(result);
}
#endif
