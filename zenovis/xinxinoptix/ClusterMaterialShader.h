#pragma once
#include <OptiXToolkit/ShaderUtil/TextureUtil.h>
#include "ClusterTextureSampling.h"

namespace clusterMaterial {
using namespace zeno_cluster_device;
__forceinline__ __device__ bool doubleSided(const Material& m) {
    // Preserve authored alpha cutouts, blending and transmission. The opaque
    // override is a render policy; imported materials and caches stay intact.
    return (m.flags&DoubleSided) || (params.cluster_materials.twoSidedOpaque &&
        !(m.flags&(AlphaMask|AlphaBlend)) && m.transmission<=0.f);
}

__forceinline__ __device__ float cornerUV(const Surface& s,int corner,int axis) {
    return s.info&HasUV?static_cast<const float*>(s.a[corner])[axis]:0.f;
}
__forceinline__ __device__ unsigned int cornerTangent(const Surface& s,int corner) {
    if(!(s.info&HasTangent))return s.info&AuthoredUV?0x40000000u:0u;
    const auto* data=static_cast<const unsigned char*>(s.a[corner]);
    return *reinterpret_cast<const unsigned int*>(data+(s.info&HasUV?8:0));
}
__forceinline__ __device__ const Material* resolve(const Cluster& c,const PlacementMaterials*& placement) {
    const auto& launch=params.cluster_materials;
    const unsigned int p=dlssOriginalInstanceId(params.dlss.instances,params.dlss.enabled?params.dlss.instanceCount:0,optixGetGASTraversableHandle(),optixGetInstanceId()),triangle=optixGetPrimitiveIndex();
    if(p>=launch.placementCount||triangle>=triangleCount(c)||!c.materials){atomicOr(launch.missing,2u);return nullptr;}
    placement=launch.placements+p;const unsigned int slot=materialSlot(c,triangle);
    if(slot>=placement->count){atomicOr(launch.missing,2u);return nullptr;}
    const auto id=launch.materialIds[placement->offset+slot];
    if(id>=launch.materialCount){atomicOr(launch.missing,2u);return nullptr;}
    return launch.materials+id;
}
__forceinline__ __device__ float3 transform(const PlacementMaterials& p,float3 v,bool point) {
    const auto* m=p.transform;
    return make_float3(m[0]*v.x+m[1]*v.y+m[2]*v.z+(point?m[3]:0.f),
                      m[4]*v.x+m[5]*v.y+m[6]*v.z+(point?m[7]:0.f),
                      m[8]*v.x+m[9]*v.y+m[10]*v.z+(point?m[11]:0.f));
}
__forceinline__ __device__ bool surface(Surface& s,float footprint,const float3* hitVertices=nullptr) {
    const auto& launch=params.cluster_materials;
    if(!launch.materials)return false;
    const auto c=params.cluster_data[optixGetClusterId()];
    const unsigned int triangle=optixGetPrimitiveIndex();
    s.material=resolve(c,s.placement);if(!s.material)return false;
    const auto index=c.indices+triangle*3;
    float3 fetchedPositions[3];
    if(!hitVertices){optixGetTriangleVertexData(fetchedPositions);hitVertices=fetchedPositions;}
    s.info=c.info;
    const auto stride=attributeStride(c);
    for(int i=0;i<3;++i) {
        s.a[i]=c.attributes?static_cast<const unsigned char*>(c.attributes)+index[i]*stride:nullptr;
        s.vertices[i]=normalVertex(c,index[i]);
        s.p[i]=transform(*s.placement,hitVertices[i],true);
    }
    const auto bary=optixGetTriangleBarycentrics();
    s.uv=make_float2(0.f);s.dx=s.dy=make_float2(0.f);
    for(int i=0;i<3;++i) {
        const float weight=i==0?1-bary.x-bary.y:i==1?bary.x:bary.y;
        s.uv.x+=weight*cornerUV(s,i,0);s.uv.y+=weight*cornerUV(s,i,1);
    }
    const auto e1=s.p[1]-s.p[0],e2=s.p[2]-s.p[0];auto n=cross(e1,e2);const float area=length(n);
    if(area>1.e-15f) {
        n=n/area;
        const auto direction=optixGetWorldRayDirection();
        Onb basis(direction);const float d=dot(direction,n);
        const float inverse=1.f/copysignf(fmaxf(fabsf(d),1.e-5f),d);
        float3 axisX=static_cast<float3>(basis.m_tangent),axisY=static_cast<float3>(basis.m_binormal);
        float footprintX=footprint,footprintY=footprint;
        if(s.textureMissing&&params.physical_camera_panorama_camera) {
            const auto up=normalize(params.cam.up);const auto horizontal=cross(up,direction);
            const float sine=length(horizontal);
            axisX=sine>1.e-7f?horizontal/sine:normalize(params.cam.right);
            axisY=normalize(cross(direction,axisX));
            const float sx=2.f*M_PIf*sine/float(params.width),sy=M_PIf/float(params.height);
            const float spread=fmaxf(sx,sy);
            footprintX*=sx/spread;footprintY*=sy/spread;
        }
        const auto dx=footprintX*(axisX-dot(axisX,n)*inverse*direction);
        const auto dy=footprintY*(axisY-dot(axisY,n)*inverse*direction);
        const auto a=cross(e2,n)/area,b=cross(n,e1)/area;
#if defined(ZENO_CLAS_TEXTURE_LOOKAHEAD)
        float3 aheadDelta{},aheadDx{},aheadDy{};
        const auto pixel=optixGetLaunchIndex();
        if(s.textureMissing&&launch.lookAheadReferences&&((pixel.x+pixel.y*params.width)&15u)==launch.lookAheadPhase) {
            const auto futureDirection=normalize(direction+dot(direction,params.cam.right)*launch.lookAheadRight+
                dot(direction,params.cam.up)*launch.lookAheadUp+dot(direction,params.cam.front)*launch.lookAheadFront);
            const auto futureEye=params.cam.eye+launch.lookAheadEye;
            const auto point=s.p[0]*(1-bary.x-bary.y)+s.p[1]*bary.x+s.p[2]*bary.y;
            const float divisor=dot(futureDirection,n);
            const float distance=dot(point-futureEye,n)/copysignf(fmaxf(fabsf(divisor),1.e-5f),divisor);
            if(fabsf(divisor)>.05f&&distance>0.f&&isfinite(distance)) {
                aheadDelta=futureEye+distance*futureDirection-point;
                const float ratio=distance/fmaxf(length(point-params.cam.eye),1.e-5f);
                const float futureFootprint=footprint*fminf(fmaxf(ratio,.5f),2.f)*launch.lookAheadSpread;
                Onb futureBasis(futureDirection);
                const float3 x=static_cast<float3>(futureBasis.m_tangent),y=static_cast<float3>(futureBasis.m_binormal);
                aheadDx=futureFootprint*(x-dot(x,n)/divisor*futureDirection);
                aheadDy=futureFootprint*(y-dot(y,n)/divisor*futureDirection);
                s.ahead=true;
            }
        }
#endif
        for(int k=0;k<2;++k) {
            const auto gradient=(cornerUV(s,1,k)-cornerUV(s,0,k))*a+(cornerUV(s,2,k)-cornerUV(s,0,k))*b;
            if(k==0){s.dx.x=dot(gradient,dx);s.dy.x=dot(gradient,dy);}
            else{s.dx.y=dot(gradient,dx);s.dy.y=dot(gradient,dy);}
#if defined(ZENO_CLAS_TEXTURE_LOOKAHEAD)
            if(s.ahead) {
                if(k==0){s.aheadUv.x=dot(gradient,aheadDelta);s.aheadDx.x=dot(gradient,aheadDx);s.aheadDy.x=dot(gradient,aheadDy);}
                else{s.aheadUv.y=dot(gradient,aheadDelta);s.aheadDx.y=dot(gradient,aheadDx);s.aheadDy.y=dot(gradient,aheadDy);}
            }
#endif
        }
    }
    return true;
}


__forceinline__ __device__ float4 sample(const Surface& s,TextureSlot slot) {
    return sample(s,s.material->textures[slot],slot);
}
__forceinline__ __device__ float alpha(const Surface& s,float4 base) {
    const auto& m=*s.material;
    if(!doubleSided(m)&&optixIsBackFaceHit())return 0.f;
    const float a=fminf(fmaxf(base.w*m.baseColor[3],0.f),1.f);
    if(m.flags&AlphaMask)return a>=m.alphaCutoff?1.f:0.f;
    return m.flags&AlphaBlend?a:1.f;
}
__forceinline__ __device__ float shadowCoverage(float footprint) {
    const auto c=params.cluster_data[optixGetClusterId()];const PlacementMaterials* placement=nullptr;
    const auto* material=resolve(c,placement);if(!material)return 1.f;
    if(!doubleSided(*material)&&optixIsBackFaceHit())return 0.f;
    if(!(material->flags&(AlphaMask|AlphaBlend)))return 1.f;
    Surface s{};return surface(s,footprint)?alpha(s,sample(s,BaseColor)):1.f;
}
__forceinline__ __device__ float3 tangent(const void* vertex,VertexNormalEncoding encoding,unsigned int packed) {
    const auto v=readNormal(vertex,encoding);const auto n=make_float3(v.x,v.y,v.z);float3 t,b;
    if(n.z<-.99998796f){t=make_float3(0,-1,0);b=make_float3(-1,0,0);}
    else {const float a=1.f/(1.f+n.z),q=-n.x*n.y*a;t=make_float3(1-n.x*n.x*a,q,-n.x);b=make_float3(q,1-n.y*n.y*a,-n.y);}
    const float angle=(float((packed>>1)&511)/511.f*2.f-1.f)*M_PIf;
    return cosf(angle)*b+sinf(angle)*t;
}
__forceinline__ __device__ MatOutput evaluate(MatInput& attrs,float footprint,bool* textureMissing=nullptr,float normalOrientation=1.f) {
    MatOutput out{};
    out.basecolor=vec3(.5f);out.roughness=.7f;out.ior=1.5f;out.F0=.04f;out.doubleSide=1;out.smoothness=1;
    out.nrm=attrs.N;out.metalColor=vec3(1.f);out.transColor=vec3(1.f);out.transTint=vec3(1.f);out.reflectance=attrs.reflectance;
    Surface s{};s.textureMissing=textureMissing;
    if(!surface(s,footprint,params.cluster_materials.reuseTriangleVertices?attrs.vertices:nullptr))return out;
    const auto& m=*s.material;
    if(!doubleSided(m)&&optixIsBackFaceHit()){out.opacity=1.f;return out;}
    const auto base=sample(s,BaseColor);
    out.basecolor=vec3(base.x,base.y,base.z)*vec3(m.baseColor[0],m.baseColor[1],m.baseColor[2]);
    out.opacity=1-alpha(s,base);out.doubleSide=doubleSided(m)?1.f:0.f;
    if(out.opacity>=1.f)return out;
    const auto mr=sample(s,MetallicRoughness),spec=sample(s,Specular);
    out.metallic=fminf(fmaxf(m.metallic*mr.z,0.f),1.f);out.roughness=fminf(fmaxf(m.roughness*mr.y,0.f),1.f);
    out.specular=m.specular*spec.w;
    const auto specColor=sample(s,SpecularColor);
    out.specularColor=vec3(m.specularColor[0]*specColor.x,m.specularColor[1]*specColor.y,m.specularColor[2]*specColor.z);
    out.importedFresnel=true;
    out.ior=m.ior;out.F0=pbrt::Sqr((m.ior-1.f)/(m.ior+1.f));
    out.specTrans=m.transmission*sample(s,Transmission).x;out.thin=out.specTrans>0?1.f:0.f;
    out.transColor=out.basecolor;out.transTint=out.basecolor;
    const auto emission=sample(s,Emissive);
    out.emission=vec3(emission.x,emission.y,emission.z)*vec3(m.emission[0],m.emission[1],m.emission[2]);
    if(m.flags&Unlit){out.emission+=out.basecolor;out.emissionOnly=1.f;}
    if(m.textures[Normal].id>=0) {
        const auto& binding=m.textures[Normal];
        const auto uv0=uvTransform(binding,make_float2(cornerUV(s,0,0),cornerUV(s,0,1)));
        const auto uv1=uvTransform(binding,make_float2(cornerUV(s,1,0),cornerUV(s,1,1)));
        const auto uv2=uvTransform(binding,make_float2(cornerUV(s,2,0),cornerUV(s,2,1)));
        // Build both authored and UV-derived frames on the same unflipped
        // shading normal, then orient the complete mapped frame exactly once.
        auto n=normalOrientation*static_cast<float3>(attrs.N),t=make_float3(0.f),b=make_float3(0.f);
        const auto tangent0=cornerTangent(s,0),tangent1=cornerTangent(s,1),tangent2=cornerTangent(s,2);
        const bool authored=(tangent0&tangent1&tangent2&0x80000000u)&&
            binding.transform[0]==1&&binding.transform[1]==0&&binding.transform[3]==0&&binding.transform[4]==1;
        if(authored) {
            const auto bary=optixGetTriangleBarycentrics();
            const auto format=VertexNormalEncoding((s.info&NormalMask)>>NormalShift);
            t=interp(bary,tangent(s.vertices[0],format,tangent0),tangent(s.vertices[1],format,tangent1),tangent(s.vertices[2],format,tangent2));
            t=transform(*s.placement,t,false);t=t-dot(t,n)*n;
            const auto c0=transform(*s.placement,make_float3(1,0,0),false),c1=transform(*s.placement,make_float3(0,1,0),false),c2=transform(*s.placement,make_float3(0,0,1),false);
            const float sign=(tangent0&1)?1.f:-1.f;
            b=cross(n,t)*sign*copysignf(1.f,dot(cross(c0,c1),c2));
        } else {
            const auto d1=uv1-uv0,d2=uv2-uv0;const float determinant=d1.x*d2.y-d1.y*d2.x;
            if(fabsf(determinant)>1.e-15f){t=((s.p[1]-s.p[0])*d2.y-(s.p[2]-s.p[0])*d1.y)/determinant;b=((s.p[2]-s.p[0])*d1.x-(s.p[1]-s.p[0])*d2.x)/determinant;}
        }
        if(length(t)>1.e-10f&&length(b)>1.e-10f) {
            t=normalize(t-dot(t,n)*n);const float sign=dot(cross(n,t),b)<0?-1.f:1.f;b=sign*cross(n,t);
            const auto tex=sample(s,Normal);const float rawX=tex.x*2-1,rawY=tex.y*2-1;
            const float x=rawX*m.normalScale,y=rawY*m.normalScale;
            const float z=binding.normalEncoding==NormalXY?sqrtf(fmaxf(0.f,1.f-rawX*rawX-rawY*rawY)):tex.z*2.f-1.f;
            const auto mapped=normalOrientation*(x*t+y*b+z*n);
            if(length(mapped)>1.e-10f)out.nrm=normalize(mapped);
            attrs.T=normalOrientation*t;attrs.B=normalOrientation*b;
        }
    }
    return out;
}
}
