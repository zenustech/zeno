#pragma once
#include "ClusterCache.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace zeno::cluster {
// Runtime-only layout. Positions stay in build staging; no disk cache or
// per-placement material assignment is changed by this packing.
struct ResidentShadingLayout {
    struct Entry {uint64_t attributes=0,materials=0;uint32_t info=0,stride=0;};
    std::array<Entry,256> clusters{};
    uint64_t normalBytes=0,indexOffset=0,bytes=0;
    explicit ResidentShadingLayout(const Page& page,bool materials) {
        using namespace zeno_cluster_device;
        if(page.clusters.size()>clusters.size() || page.normalEncoding>RtxmgOct11 ||
           page.packedNormals.size()!=(page.normalEncoding==FloatNormal?0:page.vertices.size()))
            throw std::runtime_error("Invalid resident shading normal payload");
        normalBytes=uint64_t(page.vertices.size())*normalStride(page.normalEncoding);
        indexOffset=normalBytes;bytes=indexOffset+page.indices.size();
        if(materials && (page.attributes.size()!=page.vertices.size() || page.materials.size()*3!=page.indices.size()))
            throw std::runtime_error("Incomplete cluster shading attributes");
        const bool native=!page.nativeAttributes.empty();
        if(native && (page.nativeAttributes.size()!=page.clusters.size() || page.packedUVs.size()!=page.vertices.size()))
            throw std::runtime_error("Incomplete native shading attributes");
        if(materials)bytes=(bytes+3)&~uint64_t(3);
        for(size_t c=0;c<page.clusters.size();++c) {
            const auto& source=page.clusters[c];auto& entry=clusters[c];
            if(!source.vertexCount || !source.triangleCount || source.triangleCount>TriangleMask ||
               uint64_t(source.vertexOffset)+source.vertexCount>page.vertices.size() ||
               uint64_t(source.indexOffset)+uint64_t(source.triangleCount)*3>page.indices.size())
                throw std::runtime_error("Invalid resident shading cluster range");
            entry.info=source.triangleCount|(uint32_t(page.normalEncoding)<<NormalShift);
            if(!materials)continue;
            if(native) {
                // Native tags are uniform per cluster. Use the original UV words
                // only where the shared 16-byte decode transform saves space.
                entry.info|=page.nativeAttributes[c].flags;
                if(source.vertexCount<=4)entry.info&=~NativeUV;
                if(entry.info&NativeUV) {
                    // Fast-math device code can flush subnormals to zero.
                    // A float of magnitude >= 2^-103 has spacing >= 2^-126,
                    // so even cancellation after the multiply stays normal
                    // or exactly zero. Keep decoded UVs for smaller inputs.
                    for(float value:page.nativeAttributes[c].uvOriginScale) {
                        uint32_t bits;
                        std::memcpy(&bits,&value,sizeof(bits));
                        const auto magnitude=bits&0x7fffffffu;
                        if(magnitude && magnitude<((127u-103u)<<23))entry.info&=~NativeUV;
                    }
                }
                if((entry.info&HasTangent) && page.normalEncoding==RtxmgOct11)entry.info|=NativeTangent;
                entry.stride=attributeStride(entry.info);entry.attributes=bytes;
                bytes+=(entry.info&NativeUV?16u:0u)+uint64_t(source.vertexCount)*entry.stride;
                continue;
            }
            bool uv=false,tangent=false,anyUV=false,allUV=true;
            for(uint32_t v=0;v<source.vertexCount;++v) {
                const auto& a=page.attributes[source.vertexOffset+v];
                uv|=a.uv[0]!=0.f || a.uv[1]!=0.f || (a.tangent&0x40000000u)!=0;
                anyUV|=(a.tangent&0x40000000u)!=0;allUV&=(a.tangent&0x40000000u)!=0;
                tangent|=(a.tangent&~0x40000000u)!=0;
                if(uv && tangent)break; // Full records already preserve all corner tags.
            }
            // Nonuniform channel tags are retained verbatim, even when a
            // malformed/legacy source supplies UV flags on only some corners.
            tangent|=anyUV!=allUV;
            entry.info|=(uv?HasUV:0u)|(tangent?HasTangent:0u)|(allUV&&!tangent?AuthoredUV:0u);
            entry.stride=(uv?8u:0u)+(tangent?4u:0u);entry.attributes=bytes;
            bytes+=uint64_t(source.vertexCount)*entry.stride;
        }
        if(materials)for(size_t c=0;c<page.clusters.size();++c) {
            const auto& source=page.clusters[c];auto& entry=clusters[c];const auto first=source.indexOffset/3;
            const auto slot=page.materials[first];bool uniform=true;
            for(uint32_t t=1;t<source.triangleCount;++t)uniform&=page.materials[first+t]==slot;
            entry.materials=bytes;entry.info|=uniform?UniformMaterial:0u;
            bytes+=uint64_t(uniform?1:source.triangleCount)*sizeof(uint16_t);
        }
    }
    void pack(const Page& page,bool materials,std::vector<uint8_t>& output) const {
        using namespace zeno_cluster_device;
        output.resize(size_t(bytes));std::fill(output.begin(),output.end(),uint8_t(0));
        if(page.normalEncoding==FloatNormal)for(size_t v=0;v<page.vertices.size();++v)
            std::memcpy(output.data()+v*12,page.vertices[v].normal,12);
        else if(normalBytes)std::memcpy(output.data(),page.packedNormals.data(),size_t(normalBytes));
        if(!page.indices.empty())std::memcpy(output.data()+indexOffset,page.indices.data(),page.indices.size());
        if(!materials)return;
        for(size_t c=0;c<page.clusters.size();++c) {
            const auto& source=page.clusters[c];const auto& entry=clusters[c];
            auto* records=output.data()+entry.attributes;
            if(entry.info&NativeUV) {
                std::memcpy(records,page.nativeAttributes[c].uvOriginScale,16);records+=16;
            }
            if((entry.info&NativeUV) && entry.stride==4)
                std::memcpy(records,page.packedUVs.data()+source.vertexOffset,size_t(source.vertexCount)*4);
            else if(entry.stride==sizeof(ShadingVertex))
                std::memcpy(records,page.attributes.data()+source.vertexOffset,size_t(source.vertexCount)*sizeof(ShadingVertex));
            else if(entry.stride)for(uint32_t v=0;v<source.vertexCount;++v) {
                const auto& a=page.attributes[source.vertexOffset+v];auto* dest=records+size_t(v)*entry.stride;
                if(entry.info&NativeUV){std::memcpy(dest,&page.packedUVs[source.vertexOffset+v],4);dest+=4;}
                else if(entry.info&HasUV){std::memcpy(dest,a.uv,8);dest+=8;}
                if((entry.info&HasTangent)&&!(entry.info&NativeTangent))std::memcpy(dest,&a.tangent,4);
            }
            const auto count=entry.info&UniformMaterial?1:source.triangleCount;
            std::memcpy(output.data()+entry.materials,page.materials.data()+source.indexOffset/3,count*sizeof(uint16_t));
        }
    }
};
} // namespace zeno::cluster
