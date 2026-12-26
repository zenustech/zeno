#pragma once
#include "WaterSampling.h"
#include "StructuredTriangle.h"

// Geometry decoding for structured water clusters. Materials are evaluated by
// the same bound callable used by ordinary primitives.
namespace waterGeometry {
// A mixed scene still needs the per-surface test. For height-only scenes
// omit the extra triangle decoding and Jacobian from the hit program.
__forceinline__ __device__ bool horizontal(const zeno_water_device::Surface& s) {
#ifdef ZENO_WATER_HEIGHT_ONLY
    return false;
#else
    return s.choppiness>0.f;
#endif
}
__forceinline__ __device__ void recordHit(bool needsDetail) {
    if(!params.water.hits)return;
    const unsigned slot=optixGetClusterId()>>zeno_water_device::ObjectClusterBits;
    if(slot>=params.water.objectCount)return;
    const auto pixel=optixGetLaunchIndex();
    const auto stripe=(pixel.x+37u*pixel.y)%zeno_water_device::HitMaskStripes;
    auto* words=needsDetail?params.water.hits->detail:params.water.hits->waves;
    atomicOr(&words[stripe],1ull<<slot);
}
__forceinline__ __device__ const zeno_water_device::Launch* object(unsigned& id) {
    const auto slot=id>>zeno_water_device::ObjectClusterBits;
    id&=zeno_water_device::ObjectClusterSpan-1;
    return params.water.objects && slot<params.water.objectCount?params.water.objects+slot:nullptr;
}
__forceinline__ __device__ const zeno_water_device::Surface* surface() {
    auto id=optixGetClusterId();const auto* o=object(id);
    if(!o || !o->surfaces || id>=o->patchCount)return nullptr;
    const auto index=o->patches[id].surface;
    return index<o->surfaceCount?o->surfaces+index:nullptr;
}
// Rebuild the rest triangle from the same lattice and stitching rules as
// the CLAS fill kernel. Interpolate only displacement, so the distant ocean
// retains the ray-based phase precision of the height-only path.
__forceinline__ __device__ float2 restOffset(const zeno_water_device::Surface& s,
                                              const float3* vertices,int vertex=-1,float2* rest=nullptr) {
    using namespace zeno_water_device;
    auto id=optixGetClusterId();const auto* o=object(id);
    if(!o || id>=o->patchCount)return make_float2(0.f);
    const auto p=o->patches[id];
    const auto tri=structuredGeometry::triangle(optixGetPrimitiveIndex(),GridSegments);
    const auto b=optixGetTriangleBarycentrics();
    float2 delta=make_float2(0.f);
    #pragma unroll
    for(int i=0;i<3;++i) {
        if(vertex>=0 && vertex!=i)continue;
        const unsigned v=i==0?tri.x:i==1?tri.y:tri.z;
        const auto r=restPosition(s,p,v%(GridSegments+1),v/(GridSegments+1));
        if(rest)rest[i]=r;
        const auto a=vertices[vertex<0?i:0];
        const auto q=s.transformed?zeno_water_device::transformPoint(s.geometryToObject,a):a;
        const float weight=vertex>=0?1.f:i==0?1.f-b.x-b.y:i==1?b.x:b.y;
        delta.x+=weight*(r.x-q.x);delta.y+=weight*(r.y-q.z);
    }
    return delta;
}
__forceinline__ __device__ zeno_water_device::Sample waves(const zeno_water_device::Surface& s,
                                                            float3 position,const float4* worldToObject,
                                                            float2 offset,zeno_water_device::Horizontal* d,
                                                            zeno_water_device::SlopeFilter* guide=nullptr,
                                                            float* foam=nullptr,float* bubbles=nullptr) {
    if(!worldToObject || !isOcean(s)) {
        const auto local=s.transformed?zeno_water_device::transformPoint(s.geometryToObject,position):position;
        const float x=local.x+offset.x,z=local.z+offset.y;
        float shore=1.f;
        auto wave=zeno_water_device::sample(s,x,z,d,&shore,guide?guide->pixelVariance:0.f,
                                            guide?&guide->variance:nullptr);
        if(foam && d) {
            const auto phase=make_float2((x-s.center[0])/s.period,(z-s.center[2])/s.period);
            *foam=zeno_water_device::foamMask(s,*d,phase,shore,wave);
        }
        zeno_water_device::addInteraction(s,x,z,wave,d,foam,nullptr,nullptr,bubbles);
        return wave;
    }
    // A horizon triangle can span billions of metres. Interpolating its
    // vertices loses different low bits on either side of an edge. Evaluate
    // ocean waves at the ray hit and keep the safe spawn point unchanged.
    auto origin=transformPoint(optixGetWorldRayOrigin(),worldToObject);
    auto dir=transformVector(optixGetWorldRayDirection(),worldToObject);
    if(s.transformed) {
        origin=zeno_water_device::transformPoint(s.geometryToObject,origin);
        dir=zeno_water_device::transformVector(s.geometryToObject,dir);
    }
    const float t=optixGetRayTmax();
    if(guide) {
        guide->pixelVariance*=dot(dir,dir);
#ifndef ZENO_WATER_NO_WAKE
        if(s.flow.cells)guide->rippleLoss=zeno_water_device::wakeRippleLoss(
            s.flow,fmaf(dir.x,t,origin.x),fmaf(dir.z,t,origin.z));
#endif
    }
    const auto phase=make_float2(
        zeno_water_device::wavePhase(origin.x,dir.x,t,s.center[0],s.period)+offset.x/s.period,
        zeno_water_device::wavePhase(origin.z,dir.z,t,s.center[2],s.period)+offset.y/s.period);
    auto wave=zeno_water_device::sampleWaves(s,phase.x,phase.y,guide,d);
#ifndef ZENO_WATER_NO_RAIN
    if(s.rain.density>0.f) {
        const auto r=zeno_water_device::sampleRain(s,fmaf(dir.x,t,origin.x)+offset.x,fmaf(dir.z,t,origin.z)+offset.y,
                                                    guide?guide->pixelVariance:0.f,guide?&guide->variance:nullptr);
        wave.height+=r.height;wave.dx+=r.dx;wave.dz+=r.dz;
        if(guide){guide->dx+=r.dx;guide->dz+=r.dz;}
    }
#endif
    if(foam && d)*foam=zeno_water_device::foamMask(s,*d,phase,1.f,wave,guide);
    if(s.wakeCount || hasShore(s) || (foam && *foam>0.f))
        zeno_water_device::addInteraction(s,fmaf(dir.x,t,origin.x)+offset.x,fmaf(dir.z,t,origin.z)+offset.y,wave,d,foam,guide,nullptr,bubbles);
    return wave;
}
__forceinline__ __device__ float3 normal(float3 position,const float4* worldToObject=nullptr,int vertex=-1) {
    const auto* s=surface();if(!s)return make_float3(0,1,0);
    float2 offset=make_float2(0.f);
    zeno_water_device::Horizontal d{};
    if(horizontal(*s)) {
        if(vertex>=0)offset=restOffset(*s,&position,vertex);
        else {
            float3 vertices[3];optixGetTriangleVertexData(vertices);
            offset=restOffset(*s,vertices);
        }
    }
    auto wave=waves(*s,position,worldToObject,offset,horizontal(*s)?&d:nullptr);
    if(horizontal(*s))d.slopes(wave.dx,wave.dz);
    auto n=make_float3(-wave.dx,1.f,-wave.dz);
    if(s->ocean.radius>0.f) {
        const auto q=s->transformed?zeno_water_device::transformPoint(s->geometryToObject,position):position;
        n=zeno_water_device::planetFrame(zeno_water_device::radial(*s,q),n);
    }
    return normalize(s->transformed?zeno_water_device::transformNormal(s->geometryToObject,n):n);
}
// Use the resolved slope field for crest scattering, independent of
// whitecap threshold and history. Brightest HDR direction follows live
// sky rotations. Only above-water, backlit faces scatter toward the eye.
__forceinline__ __device__ float backlight(const zeno_water_device::Surface& s,
    const MatInput& attrs,const zeno_water_device::Sample& wave,const zeno_water_device::Horizontal& d) {
    const auto key=params.waveLight;
    if(key.w<=0.f || !isOcean(s) || s.amplitude<=0.f || wave.height<=0.f)return 0.f;
    float3 light=make_float3(key.x,key.y,key.z);
    if(params.lightSelection.pmf(LightSelection::Group::Distant)==0.f) {
        const auto& rot=params.sky_onitator;
        light=optix_impl::optixTransformVector(rot[0],rot[1],rot[2],light);
    }
    const auto ray=optixGetWorldRayDirection();
    const float forward=dot(ray,light);
    if(forward<=0.f)return 0.f;
    const float3 y=s.ocean.radius>0.f ? zeno_water_device::radial(s,s.transformed?
        zeno_water_device::transformPoint(s.geometryToObject,attrs.objPos):float3(attrs.objPos)) : make_float3(0.f,1.f,0.f);
    const auto local=s.transformed?zeno_water_device::transformNormal(s.geometryToObject,y):y;
    const auto up=normalize(transformNormal(local,attrs.worldToObject));
    if(dot(ray,up)>=0.f || dot(light,up)<=0.f)return 0.f;
    const float height=fminf(1.f,wave.height/(1.65f*s.amplitude));
    const float squeeze=fminf(1.f,fmaxf(0.f,-(d.xx+d.zz)*4.f));
    const float visibility=fminf(1.f,-dot(ray,up)*18.f)*fminf(1.f,dot(light,up)*18.f);
#ifdef ZENO_WATER_CREST
    if(s.crestDepth>0.f) {
        // Limit the path length in a thin crest. At grazing incidence
        // the exit is through the opposite face rather than the base.
        const float elevation=fminf(-dot(ray,up),dot(light,up));
        const float path=s.crestDepth*height/(.35f+.65f*elevation+.36f*squeeze);
        const float scatter=1.f-expf(-path*(.24f+.9f*squeeze));
        return fminf(.46f,.61f*key.w*visibility*forward*forward*scatter);
    }
#endif
    return .16f*key.w*visibility*forward*forward*height*(.18f+.82f*squeeze);
}
// Specialize the wave lookup so height-only hits carry no lateral derivatives.
template<bool lateral>
__forceinline__ __device__ void waveAttributes(MatInput& attrs,float2* uv,float3* variance,float footprint,float2* foamSlope,float* crestLight) {
    const auto* s=surface();
    // U follows +X and V follows +Z on the undisplaced surface.
    zeno_water_device::SlopeFilter filtered{};
    if(variance && s && footprint>0.f && (isOcean(*s) || s->rain.density>0.f))
        filtered.pixelVariance=footprint*footprint/12.f;
    zeno_water_device::Horizontal d{};
    float2 rest[3];
    const auto offset=lateral?restOffset(*s,attrs.vertices,-1,rest):make_float2(0.f);
    auto wave=s?waves(*s,attrs.objPos,attrs.worldToObject,offset,lateral?&d:nullptr,
                       filtered.pixelVariance>0.f?&filtered:nullptr,&attrs.waterFoam,&attrs.waterBubbles):zeno_water_device::Sample{};
    if(filtered.pixelVariance>0.f) {
        if(isOcean(*s)) {
            wave.dx=filtered.dx;wave.dz=filtered.dz;
            if(lateral)d=filtered.horizontal;
        }
        *variance=make_float3(filtered.variance,filtered.direction.x,filtered.direction.y);
        if(foamSlope)*foamSlope=filtered.foamSlope;
    }
    if(lateral && crestLight && s)*crestLight=backlight(*s,attrs,wave,d);
    auto localTangent=make_float3(1.f,wave.dx,0.f);
    if(lateral) {
        localTangent=make_float3(1.f+d.xx,wave.dx,d.zx);
        d.slopes(wave.dx,wave.dz);
    }
    auto localNormal=make_float3(-wave.dx,1.f,-wave.dz);
    if(s && s->ocean.radius>0.f) {
        const auto q=s->transformed?zeno_water_device::transformPoint(s->geometryToObject,attrs.objPos):float3(attrs.objPos);
        const auto up=zeno_water_device::radial(*s,q);
        localNormal=zeno_water_device::planetFrame(up,localNormal);
        localTangent=zeno_water_device::planetFrame(up,localTangent);
    }
    const auto n=s && s->transformed?zeno_water_device::transformNormal(s->geometryToObject,localNormal):localNormal;
    attrs.N=normalize(transformNormal(n,attrs.worldToObject));
    const auto tangent=normalize(s && s->transformed?zeno_water_device::transformVector(s->objectToGeometry,localTangent):localTangent);
    attrs.T=normalize(transformVector(tangent,attrs.objectToWorld));
    attrs.B=cross(attrs.T,attrs.N);
    for(unsigned i=0;i<3;++i) {
        const auto p=s && s->transformed?zeno_water_device::transformPoint(s->geometryToObject,attrs.vertices[i]):attrs.vertices[i];
        const auto r=lateral?rest[i]:make_float2(p.x,p.z);
        uv[i]=s?make_float2((r.x-s->center[0])/s->size[0]+.5f,(r.y-s->center[2])/s->size[1]+.5f):make_float2(0.f);
    }
    attrs.proceduralTriangle=true;attrs.triangleUVs=uv;attrs.vertex_idx=make_uint3(0,1,2);
}
__forceinline__ __device__ void attributes(MatInput& attrs,float2* uv,float3* variance=nullptr,float footprint=0.f,float2* foamSlope=nullptr,float* crestLight=nullptr) {
    const auto* s=surface();
    if(s && horizontal(*s)) return waveAttributes<true>(attrs,uv,variance,footprint,foamSlope,crestLight);
    waveAttributes<false>(attrs,uv,variance,footprint,foamSlope,crestLight);
}
// Integrate one sample per submerged slab on the refracted view line.
// Decode before interpolation to keep optical depth linear at the edge.
__device__ __forceinline__ float extinction(unsigned word,int shift) {
    const float root=float((word>>shift)&255u)*(2.f/255.f);
    return root*root;
}
__device__ inline float aeration(const MatInput& attrs,float3 ray,float ior,float& bubblePath) {
    const auto* s=surface();
    if(!s || !s->flow.bubbleLayers || attrs.waterFoam>=.98f)return 0.f;
    const auto& f=s->flow;
    const auto local=s->transformed?zeno_water_device::transformPoint(s->geometryToObject,attrs.objPos):attrs.objPos;
    const float3 n=attrs.N;
    const float cosine=-dot(n,ray);
    const float eta=1.f/fmaxf(1.f,ior);
    const float ct=sqrtf(fmaxf(0.f,1.f-eta*eta*(1.f-cosine*cosine)));
    const float3 dir=cosine>0.f?eta*ray+(eta*cosine-ct)*n:-ray;
    const auto object=transformVector(dir,attrs.worldToObject);
    const auto v=normalize(s->transformed?zeno_water_device::transformVector(s->geometryToObject,object):object);
    constexpr int stride=zeno_water_device::FlowSize;
    constexpr int count=zeno_water_device::BubbleLayers;
    const float step=zeno_water_device::BubbleStep/fmaxf(.18f,-v.y);
    const float reach=count*step;
    const float u=(local.x-f.x)*f.scale,w=(local.z-f.z)*f.scale;
    if(u< -reach*f.scale || w< -reach*f.scale || u>stride+reach*f.scale || w>stride+reach*f.scale)return 0.f;
    float optical=0.f,weightedPath=0.f;
    #pragma unroll 1
    for(int k=0;k<count;++k) {
        const float t=(k+.5f)*step;
        const float a=u+v.x*t*f.scale,b=w+v.z*t*f.scale;
        if(!(a>=0.f && b>=0.f && a<stride-1 && b<stride-1))continue;
        const auto* q=f.bubbleLayers+(k>>2)*stride*stride+int(b)*stride+int(a);
        const int shift=8*(k&3);
        const float x=a-int(a),z=b-int(b);
        const float density=(1.f-z)*((1.f-x)*extinction(q[0],shift)+x*extinction(q[1],shift))+
                       z*((1.f-x)*extinction(q[stride],shift)+x*extinction(q[stride+1],shift));
        optical+=density;
        weightedPath+=t*density;
    }
    // Reuse the eight extinction samples. Approximate incoming light
    // by a vertical path to the layer and use the refracted exit length.
    if(optical>0.f)bubblePath=weightedPath*(1.f+fmaxf(0.f,-v.y))/optical;
    // Convert the integrated void fraction to a bounded scattered
    // fraction. The artist's strength multiplies optical depth.
    constexpr float extinctionPerMetre=5.5f;
    return 1.f-expf(-extinctionPerMetre*f.scattering*optical*step);
}
// The BSDF sees the relief of the foam fraction only. Keep the actual
// wave normal for shadow rays, medium transitions and displacement.
__forceinline__ __device__ float3 foamNormal(const MatInput& attrs,float2 slope,float3 normal,float transmission) {
    if(!(attrs.waterFoam>0.f) || transmission>=1.f || (slope.x==0.f && slope.y==0.f))return normal;
    const float weight=fminf(1.f,(1.f-transmission)/attrs.waterFoam);
    const float scale=weight*rsqrtf(1.f+4.f*dot(slope,slope));
    return normalize(normal-scale*(slope.x*static_cast<float3>(attrs.T)+slope.y*static_cast<float3>(attrs.B)));
}
__device__ inline void motionHit(SurfaceMotionHit& hit,float3 point,unsigned transform,const float2* uv) {
    auto id=optixGetClusterId();const unsigned slot=id>>zeno_water_device::ObjectClusterBits;
    const auto* o=object(id);
    if(!o || id>=o->patchCount){hit.object=SurfaceMotionInvalid;return;}
    hit.face=o->patches[id].surface;
    if(hit.face>=o->surfaceCount){hit.object=SurfaceMotionInvalid;return;}
    const auto& s=o->surfaces[hit.face];
    const auto local=s.transformed?zeno_water_device::transformPoint(s.geometryToObject,point):point;
    hit.object=SurfaceMotionWater|slot;hit.point=point;hit.transform=transform;hit.instance=0;
    if(horizontal(s)) {
        const auto b=optixGetTriangleBarycentrics();
        hit.uv=uv[0]*(1.f-b.x-b.y)+uv[1]*b.x+uv[2]*b.y-make_float2(.5f);
        return;
    }
    hit.uv=make_float2((local.x-s.center[0])/s.size[0],(local.z-s.center[2])/s.size[1]);
}
__forceinline__ __device__ float3 debug(unsigned int mode) {
    auto id=optixGetClusterId();const auto* o=object(id);
    if(!o || id>=o->patchCount)return make_float3(1,0,1);
    const auto patch=o->patches[id];
    if(mode==zeno_cluster_device::Clusters) {
        unsigned int h=id*747796405u+2891336453u;h=((h>>((h>>28u)+4u))^h)*277803737u;h=(h>>22u)^h;
        return make_float3(.15f+.85f*(h&255u)/255.f,.15f+.85f*((h>>8)&255u)/255.f,.15f+.85f*((h>>16)&255u)/255.f);
    }
    if(mode==zeno_cluster_device::Lod) {
        const auto& ocean=o->surfaces[patch.surface].ocean;
        const auto depth=ocean.radius>0.f?zeno_water_device::PlanetMaxDepth:
            ocean.width>0.f?zeno_water_device::OceanMaxDepth:zeno_water_device::MaxDepth;
        const float t=fminf(float(depth-patch.depth)/5.f,4.f);
        return t<1?make_float3(0,t,1):t<2?make_float3(0,1,2-t):t<3?make_float3(t-2,1,0):make_float3(1,4-t,0);
    }
    float3 vertices[3];optixGetTriangleVertexData(vertices);
    const auto ng=normalize(optixTransformNormalFromObjectToWorldSpace(cross(vertices[1]-vertices[0],vertices[2]-vertices[0])));
    float4 worldToObject[3];
    optixGetWorldToObjectTransformMatrix(reinterpret_cast<float*>(worldToObject));
    const auto p=transformPoint(optixGetWorldRayOrigin()+optixGetRayTmax()*optixGetWorldRayDirection(),worldToObject);
    const auto ns=normalize(optixTransformNormalFromObjectToWorldSpace(normal(p,worldToObject)));
    if(mode==zeno_cluster_device::GeometricNormal)return .5f+.5f*ng;
    if(mode==zeno_cluster_device::ShadingNormal)return .5f+.5f*ns;
    if(mode==zeno_cluster_device::GeometricFacing)return dot(ng,optixGetWorldRayDirection())<0?make_float3(.05f,1,.05f):make_float3(1,.05f,.05f);
    if(mode==zeno_cluster_device::NormalAgreement){const float d=dot(ng,ns);return d>=0?make_float3(1-d,1,0):make_float3(1,1+d,0);}
    return make_float3(1.f);
}
}
