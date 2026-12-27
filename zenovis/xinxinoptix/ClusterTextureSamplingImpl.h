#pragma once
#include <OptiXToolkit/ShaderUtil/TextureUtil.h>
#include <OptiXToolkit/DemandLoading/Texture2D.h>
#include "ClusterTextureSampling.h"
#include "ClusterTextureFallback.h"
#include "TextureResidency.h"

namespace clusterMaterial {
using namespace zeno_cluster_device;
static __noinline__ __device__ float4 sampleAuthoredFilter(const demandLoading::TextureSampler& sampler,
        const demandLoading::DeviceContext& context,float2 uv,float2 dx,float2 dy,unsigned int sampling,bool& resident) {
    const float desired=getMipLevel(dx,dy,float(sampler.width),float(sampler.height),1.f);
    const auto levels=textureSampleLevels(sampling,desired,sampler.desc.numMipLevels-1u);
    resident=true;
    auto fetch=[&](unsigned int level) {
        const auto width=max(sampler.width>>level,1u),height=max(sampler.height>>level,1u);
        const float u=textureSampleCoordinate(uv.x,width,levels.point),v=textureSampleCoordinate(uv.y,height,levels.point);
        const bool published=!sampler.desc.isSparseTexture||visitTextureRect(sampler,u,v,levels.point?0.f:.5f/float(width),levels.point?0.f:.5f/float(height),level,true,
            [&](unsigned int page){return demandLoading::requestAndCheckResidency(context.referenceBits,context.residenceBits,page);});
        bool mapped=false;const auto value=::tex2DLod<float4>(sampler.texture,u,v,float(level),&mapped);
        resident=resident&&published&&mapped;return value;
    };
    auto value=fetch(levels.first);
    if(levels.blend>0.f)value=(1.f-levels.blend)*value+levels.blend*fetch(levels.second);
    return value;
}
__forceinline__ __device__ void recordTextureImportance(unsigned int page,unsigned int weight,bool parent) {
    auto* table=params.cluster_materials.demandImportance;
    if(!table || page==InvalidTexturePage || page>=params.cluster_materials.textures.maxNumPages ||
       page<params.cluster_materials.textures.pageTable.capacity)return;
    unsigned int slot=(page*2654435761u)&(TextureDemandSlots-1);
    for(unsigned int probe=0;probe<8;++probe,slot=(slot+1)&(TextureDemandSlots-1)) {
        const auto old=atomicCAS(&table[slot].page,0u,page+1);
        if(!old || old==page+1){atomicAdd(parent?&table[slot].parent:&table[slot].fine,weight);return;}
    }
}

// A trilinear sample may require both levels. Only promote an adjacent
// page already requested by primary shading and still missing. Reading
// the live reference word atomically preserves every concurrent request.
__forceinline__ __device__ void recordRequestedCompanion(const demandLoading::TextureSampler& sampler,
    float2 uv,unsigned int level,unsigned int weight) {
    auto* primary=params.cluster_materials.primaryReferences;
    if(!primary || !sampler.desc.isSparseTexture || level>=sampler.mipTailFirstLevel ||
       level+1>=sampler.desc.numMipLevels)return;
    const auto page=textureCenterPage(sampler,uv.x,uv.y,level+1);
    const auto& ctx=params.cluster_materials.textures;
    if(page>=ctx.maxNumPages || demandLoading::checkBitSet(page,ctx.residenceBits))return;
    if(atomicOr(primary+(page>>5),0u)&(1u<<(page&31u)))
        recordTextureImportance(page,weight,false);
}

#if defined(ZENO_CLUSTER_TEXTURE_LIBRARY)
extern "C" __device__ float4 __optix_enabled__clusterTextureSample(const Surface& s,const TextureBinding& b,TextureSlot slot)
#else
__forceinline__ __device__ float4 sample(const Surface& s,const TextureBinding& b,TextureSlot slot)
#endif
 {
    if(b.id<0)return make_float4(1.f);
    if(s.textureMissing && params.cluster_materials.primaryCoverage) {
        const auto pixel=optixGetLaunchIndex();
        params.cluster_materials.primaryCoverage[pixel.x+pixel.y*params.width]=2u;
    }
    auto uv=uvTransform(b,s.uv),dx=uvTransform(b,s.dx,true),dy=uvTransform(b,s.dy,true);
    if(b.flip&1){uv.x=1-uv.x;dx.x=-dx.x;dy.x=-dy.x;}
    if(b.flip&2){uv.y=1-uv.y;dx.y=-dx.y;dy.y=-dy.y;}
    float4 value;
    bool permanent=false;
    // Wide secondary/shadow footprints often need only original mip levels
    // already resident in the dense arrays. Skip sparse paging for those
    // exact same levels. Primary requests keep their existing priority path.
    if(!b.sampling && !s.textureMissing && params.cluster_materials.denseCoarseSampling && params.cluster_materials.coarseTextures) {
        const auto coarse=params.cluster_materials.coarseTextures[b.id];
        const auto scale=1u<<(coarse.firstLevel&31u);
        // Cropping odd dimensions or clamping a thin axis changes gradient
        // scale. Keep those textures on the normal sparse sampler.
        if(!(coarse.firstLevel&GeneratedCoarse) && b.width>=scale && b.height>=scale && b.width%scale==0 && b.height%scale==0) {
            const float level=getMipLevel(dx,dy,b.width,b.height,1.f/8.f);
            // Leave one full mip of margin for the hardware LOD estimate and
            // trilinear neighbors; this never forces a coarser requested mip.
            if(level>=float(coarse.firstLevel)+1.f)
                permanent=coarseFallback(params.cluster_materials,unsigned(b.id),uv,dx,dy,value,b.sampling,b.width,b.height);
        }
    }
    if(!permanent) {
    bool resident=false;
    auto context=params.cluster_materials.textures;
    if(s.textureMissing && params.cluster_materials.primaryReferences)
        context.referenceBits=params.cluster_materials.primaryReferences;
    const demandLoading::TextureSampler* sampler=nullptr;
#if defined(ZENO_OTK_RESOLVED_GRADIENT_SAMPLER)
    if(!b.sampling)value=demandLoading::tex2DGrad<float4>(context,unsigned(b.id),uv.x,uv.y,dx,dy,&resident,make_float2(0.f),&sampler);
#else
    if(!b.sampling)value=demandLoading::tex2DGrad<float4>(context,unsigned(b.id),uv.x,uv.y,dx,dy,&resident);
#endif
    // A non-null OTK sampler implies a published page-table entry. Custom
    // filters, missing samplers and early base-color returns still map here.
    bool samplerResident=sampler!=nullptr;
    if(!sampler)sampler=reinterpret_cast<const demandLoading::TextureSampler*>(demandLoading::pagingMapOrRequest(context,unsigned(b.id),&samplerResident));
    if(b.sampling&&samplerResident&&sampler)value=sampleAuthoredFilter(*sampler,context,uv,dx,dy,b.sampling,resident);
#if defined(ZENO_CLAS_TEXTURE_LOOKAHEAD)
    if(s.ahead&&samplerResident&&sampler&&sampler->desc.isSparseTexture) {
        auto step=uvTransform(b,s.aheadUv,true),fx=uvTransform(b,s.aheadDx,true),fy=uvTransform(b,s.aheadDy,true);
        if(b.flip&1){step.x=-step.x;fx.x=-fx.x;fy.x=-fy.x;}
        if(b.flip&2){step.y=-step.y;fx.y=-fx.y;fy.y=-fy.y;}
        const float level=getMipLevel(fx,fy,float(b.width),float(b.height),1.f/float(sampler->desc.maxAnisotropy));
        if(isfinite(level)&&isfinite(step.x)&&isfinite(step.y)) {
            const auto mip=unsigned(fminf(fmaxf(floorf(level),0.f),float(sampler->desc.numMipLevels-1)));
            const float x=float(1u<<sampler->desc.logTileWidth)/float(max(b.width>>mip,1u));
            const float y=float(1u<<sampler->desc.logTileHeight)/float(max(b.height>>mip,1u));
            step.x=fminf(fmaxf(step.x,-x),x);step.y=fminf(fmaxf(step.y,-y),y);
            demandLoading::requestTexFootprint2DGrad(*sampler,params.cluster_materials.lookAheadReferences,context.residenceBits,
                uv.x+step.x,uv.y+step.y,fx.x,fx.y,fy.x,fy.y,0.f,0.f);
        }
    }
#endif
    // Keep a coarse representation referenced while this texture is used,
    // including frames whose desired fine footprint is already resident.
    if(samplerResident && sampler && sampler->desc.isSparseTexture)
        demandLoading::pagingRequest(context.referenceBits,sampler->startPage);
    if(!resident) {
        if(s.textureMissing && samplerResident && sampler && params.cluster_materials.demandImportance) {
            const auto pixel=optixGetLaunchIndex();
            if(((pixel.x+pixel.y*17u+params.cluster_materials.residencyEpoch)&15u)==0) {
                const float desired=getMipLevel(dx,dy,float(b.width),float(b.height),1.f/float(sampler->desc.maxAnisotropy));
                if(isfinite(desired)) {
                    const unsigned int level=b.sampling?textureSampleLevels(b.sampling,desired,sampler->desc.numMipLevels-1u).first:
                        unsigned(fminf(fmaxf(floorf(desired),0.f),float(sampler->desc.numMipLevels-1)));
                    const unsigned int set=params.cluster_materials.materialSets && s.material && unsigned(slot)<3?s.material->feedbackSet[slot]:0u;
                    const unsigned int weight=set?4u:slot==BaseColor?4u:slot==Normal||slot==MetallicRoughness?2u:1u;
                    recordTextureImportance(textureCenterPage(*sampler,uv.x,uv.y,level),weight,false);
                    if(!b.sampling || textureSampleLevels(b.sampling,desired,sampler->desc.numMipLevels-1u).blend>0.f)
                        recordRequestedCompanion(*sampler,uv,level,weight);
                    if(level+2<sampler->mipTailFirstLevel)
                        recordTextureImportance(textureCenterPage(*sampler,uv.x,uv.y,level+2),weight,true);
                    // Share coverage priority only across imported, proven
                    // compatible UV footprints. This requests the original
                    // mip for each map; it does not lower shading quality.
                    for(unsigned member=0;member<3 && set;++member) {
                        if(member==unsigned(slot) || !(set&(1u<<member)))continue;
                        const auto id=unsigned(s.material->textures[member].id);bool ready=false;
                        const auto* other=reinterpret_cast<const demandLoading::TextureSampler*>(demandLoading::pagingMapOrRequest(context,id,&ready));
                        if(!ready || !other || !other->desc.isSparseTexture)continue;
                        if(b.sampling){bool ready;sampleAuthoredFilter(*other,context,uv,dx,dy,b.sampling,ready);}
                        else demandLoading::requestTexFootprint2DGrad(*other,context.referenceBits,context.residenceBits,uv.x,uv.y,dx.x,dx.y,dy.x,dy.y,0.f,0.f);
                        recordTextureImportance(textureCenterPage(*other,uv.x,uv.y,level),weight,false);
                        if(!b.sampling || textureSampleLevels(b.sampling,desired,other->desc.numMipLevels-1u).blend>0.f)
                            recordRequestedCompanion(*other,uv,level,weight);
                        if(level+2<other->mipTailFirstLevel)
                            recordTextureImportance(textureCenterPage(*other,uv.x,uv.y,level+2),weight,true);
                    }
                }
            }
        }
        if(s.textureMissing)*s.textureMissing=true;
        // Bucket fallback flags to avoid contending on one device-wide word.
        // Reduce after rays, preserving the same miss and binding-error bits.
        const auto pixel=optixGetLaunchIndex();
        const auto bucket=(pixel.x+pixel.y*params.width)&params.cluster_materials.missingMask;
        atomicOr(params.cluster_materials.missing+bucket,1u);
        // Use the nearest resident coarser level rather than jumping to 4x4.
        // Probe without requesting every intermediate mip: the original fine
        // footprint and the tail above are the only missing pages we request.
        bool coarse=false;
        if(!b.sampling && samplerResident && sampler) {
            const float desired=getMipLevel(dx,dy,float(b.width),float(b.height),1.f/float(sampler->desc.maxAnisotropy));
            const int last=int(sampler->desc.numMipLevels)-1;
            int first=isfinite(desired)?int(fminf(fmaxf(ceilf(desired),0.f),float(last))):last;
            if(params.cluster_materials.minMip)
                first=int(residentMipLowerBound(*sampler,context.residenceBits,uv.x,uv.y,unsigned(first),unsigned(last)));
            for(int level=first;level<=last;++level) {
                // Physical residency can precede the copy completing. Probe
                // the published table without admitting intermediate requests.
                if(sampler->desc.isSparseTexture && !demandLoading::requestTexFootprint2DLod(*sampler,nullptr,context.residenceBits,uv.x,uv.y,float(level)))continue;
                value=::tex2DLod<float4>(sampler->texture,uv.x,uv.y,float(level),&coarse);
                if(coarse) {
                    demandLoading::requestTexFootprint2DLod(*sampler,context.referenceBits,context.residenceBits,uv.x,uv.y,float(level));
                    break;
                }
            }
        }
        if(!coarse)coarse=coarseFallback(params.cluster_materials,unsigned(b.id),uv,dx,dy,value,b.sampling,b.width,b.height);
        // An unseen emissive map must not invent a white light while cold.
        if(!coarse)return slot==Normal?make_float4(.5f,.5f,1.f,1.f):slot==Emissive?make_float4(0.f):make_float4(1.f);
    }
    }
    if(b.swizzle==0x03020100u)return value;
    const float components[6]={value.x,value.y,value.z,value.w,0.f,1.f};
    return make_float4(components[b.swizzle&255],components[(b.swizzle>>8)&255],components[(b.swizzle>>16)&255],components[b.swizzle>>24]);
}
}
