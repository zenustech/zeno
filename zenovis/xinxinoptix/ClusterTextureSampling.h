#pragma once
#include "ClusterMaterialDevice.h"

namespace clusterMaterial {
using namespace zeno_cluster_device;
struct Surface {
    const Material* material;
    float2 uv,dx,dy;
#if defined(ZENO_CLAS_TEXTURE_LOOKAHEAD)
    float2 aheadUv,aheadDx,aheadDy;
    bool ahead=false;
#endif
    float3 p[3];
    const void* attributes;
    const void* a[3];
    const void* vertices[3];
    unsigned int info;
    const PlacementMaterials* placement;
    bool* textureMissing=nullptr;
};
__forceinline__ __device__ float2 uvTransform(const TextureBinding& b,float2 uv,bool vector=false) {
    return make_float2(b.transform[0]*uv.x+b.transform[1]*uv.y+(vector?0.f:b.transform[2]),
                      b.transform[3]*uv.x+b.transform[4]*uv.y+(vector?0.f:b.transform[5]));
}
#if defined(ZENO_CLUSTER_TEXTURE_LIBRARY)
extern "C" __device__ float4 __optix_enabled__clusterTextureSample(
    const Surface& surface, const TextureBinding& binding, TextureSlot slot);
__forceinline__ __device__ float4 sample(const Surface& surface,const TextureBinding& binding,TextureSlot slot) {
    if(binding.id<0)return make_float4(1.f);
    return __optix_enabled__clusterTextureSample(surface,binding,slot);
}
#endif
}

#if !defined(ZENO_CLUSTER_TEXTURE_LIBRARY)
#include "ClusterTextureSamplingImpl.h"
#endif
