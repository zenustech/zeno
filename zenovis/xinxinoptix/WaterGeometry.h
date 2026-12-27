#pragma once
#include "WaterSampling.h"
#ifdef ZENO_WATER_ICE
#include "WaterIceOptics.h"
#endif
#include "StructuredTriangle.h"

// Geometry decoding for structured water clusters. Materials are evaluated by
// the same bound callable used by ordinary primitives.
namespace waterGeometry {
using zeno_water_device::IceSample;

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

template<bool shadow>
__forceinline__ __device__ void iceMaterial(MatOutput& m,const IceSample& ice,const MatInput& attrs,float pixel) {
#ifdef ZENO_WATER_ICE
    const float cover=ice.solid+(1.f-ice.solid)*ice.slush;
    if(cover<=0.f)return;
    const auto* s=surface();
    if(!s)return;
    const float3 n=attrs.N;
    const float3 t=normalize(float3(attrs.T)-dot(float3(attrs.T),n)*n);
    const float3 b=cross(t,n);
    const auto ray=optixGetWorldRayDirection();
    const float3 dir=make_float3(dot(ray,t),dot(ray,n),dot(ray,b));
    const auto layer=zeno_water_device::iceOptics<shadow>(s->ice,ice,dir,pixel/fmaxf(.2f,fabsf(dir.y)));
    if(!shadow) {
        // Exchange only transmitted energy for ice scattering. The
        // material's original diffuse contribution stays intact.
        const float diffuse=(1.f-m.specTrans)*(1.f-layer.powder);
        const float added=m.specTrans*(layer.scatter-layer.powder);
        const float depth=1.f-expf(-2.1f*layer.absorption);
        const vec3 white=vec3(.34f,.395f,.41f)+layer.scatter*vec3(.47f,.45f,.445f)
                        -depth*(1.f-layer.scatter)*vec3(.19f,.064f,.035f);
        const vec3 snow=vec3(.65f,.72f,.82f)*(1.f+.18f*(layer.roughness-.805f));
        if(added+layer.powder>0.f)
            m.basecolor=(diffuse*vec3(m.basecolor)+added*white+layer.powder*snow)/(diffuse+added+layer.powder);
        if(layer.powder>0.f) {
            m.specular=m.specular+layer.powder*(.75f-m.specular);
            m.sheen=m.sheen+layer.powder*(.22f-m.sheen);
            m.clearcoat=m.clearcoat*(1.f-layer.powder);
            m.metallic=m.metallic*(1.f-layer.powder);
            m.anisotropic=m.anisotropic*(1.f-layer.powder);
        }
        m.nrm=normalize(float3(m.nrm)-t*layer.slope.x-b*layer.slope.y);
    }
    m.roughness+=(layer.roughness-m.roughness)*cover;
    m.specTrans*=1.f-layer.scatter;
    // The water beneath a detached fragment applies its own tint. Avoid
    // filtering the beam through the water colour at both ice interfaces.
    const vec3 transmission=ice.enclosed?vec3(1.f):vec3(m.transColor);
    const float film=layer.clearMargin;
    const vec3 tint=transmission+(vec3(1.f)-transmission)*film;
    m.transColor=tint*vec3(expf(-.53f*layer.absorption),expf(-.17f*layer.absorption),expf(-.085f*layer.absorption));
#endif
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
                                                            float* foam=nullptr,float* bubbles=nullptr,IceSample* ice=nullptr) {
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
        const float gain=zeno_water_device::addInteraction(s,x,z,wave,d,foam,nullptr,nullptr,bubbles,ice);
        if(guide)guide->variance*=gain*gain;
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
    if(s.wakeCount || hasShore(s) || (foam && *foam>0.f)
#ifdef ZENO_WATER_ICE
       || s.ice.amount>0.f
#endif
    ) zeno_water_device::addInteraction(s,fmaf(dir.x,t,origin.x)+offset.x,fmaf(dir.z,t,origin.z)+offset.y,wave,d,foam,guide,nullptr,bubbles,ice);
    return wave;
}
// Invert the structured triangle in parameter space. XZ alone cannot
// distinguish the two faces of the sheet, particularly at the crest.
__device__ inline float2 sheetUV(const zeno_water_device::Surface& s,float2* uv,int vertex=-1) {
    using namespace zeno_water_device;
    auto id=optixGetClusterId();const auto* o=object(id);
    const auto p=o->patches[id];
    const auto tri=structuredGeometry::triangle(optixGetPrimitiveIndex(),GridSegments);
    #pragma unroll
    for(int i=0;i<3;++i) {
        const unsigned v=i==0?tri.x:i==1?tri.y:tri.z;
        const unsigned x=v%(GridSegments+1),y=v/(GridSegments+1);
        uv[i]=s.flipWinding?domain(p,y,x):domain(p,x,y);
    }
    if(vertex>=0)return uv[vertex];
    const auto b=optixGetTriangleBarycentrics();
    return uv[0]*(1.f-b.x-b.y)+uv[1]*b.x+uv[2]*b.y;
}
// At impact the streaks turn into boiling water. Evaluate the same rolling
// normal and entrained foam on either side in local metres, independent
// of the sheet UVs and the horizontal displacement of the receiving pool.
__forceinline__ __device__ float3 impactNormal(const zeno_water_device::Surface& s,float3 position,
                                               float3 n,float* foam=nullptr,float* air=nullptr) {
    using namespace zeno_water_device;
    const auto& f=s.fall;
    if(!(f.breakup>0.f))return n;
    const auto q=s.transformed?zeno_water_device::transformPoint(s.geometryToObject,position):position;
    const float radius=fallToeRadius(f);
    const float d=f.impact?fallDistance(f,q.x,q.z):fabsf(q.y-f.level);
    if(d>=1.6f*radius)return n;
    const float x=q.x/f.scale,z=q.z/f.scale;
    const float roll=fallNoise(.81f*x+.53f*f.time,.72f*z-.81f*f.time);
    const float crossFlow=fallNoise(1.25f*z+.98f*f.time,1.6f*x+roll);
    const float weight=fallRamp(1.77f+.36f*roll+.24f*crossFlow-1.5f*d/radius)*fallRamp(f.breakup*1.6f);
    const float chop=fallNoise(5.1f*x+roll,6.4f*z+crossFlow+1.9f*f.time);
    const auto bed=normalize(make_float3(.48f*roll+.26f*chop,1.f,.49f*crossFlow-.22f*chop));
    if(foam && air) {
        const float coverage=fallSat(f.foam*(.87f+.18f*roll+.16f*chop));
        *foam=fallMix(*foam,coverage,weight);
        *air=fminf(1.f-*foam,fallMix(*air,(1.f-coverage)*fallSat(f.aeration),weight));
    }
    return normalize(n*(1.f-weight)+bed*weight);
}
__device__ inline float3 sheetNormal(const zeno_water_device::Surface& s,float2 st,float3 position,
                                    float3* tangent=nullptr,float* foam=nullptr,float* air=nullptr,
                                    float3 ray={}) {
    using namespace zeno_water_device;
    const auto& f=s.fall;
    if(fallTrailUV(st.x)) {
        const unsigned id=fallSource(st.x);
        const auto p=fallStation(f,fallLaunch(f,id));
        const auto ring=fallRing(st.x,id);
        const bool packet=st.y>FallTubePatches;
        const float t=packet?packetAge(f,id,st.y,f.time):st.y*fallTubeTime(f,id)/FallTubePatches;
        const float3 side=make_float3(-p.w,0.f,p.z);
        const bool frozen=fallFrozen(f,fallLaunch(f,id),0.f)>.5f;
        const float vy=9.81f*(t+fallReleaseTime(f,id));
        const float3 face=frozen?make_float3(p.z,0.f,p.w):normalize(make_float3(p.z*vy,fallJetSpeed(f,id),p.w*vy));
        const float3 n=side*ring.x-face*ring.y;
        if(tangent)*tangent=-side*ring.y-face*ring.x;
        if(foam) {
            *foam=fallSat(f.aeration*(packet?.06f:.085f+.55f*t/f.flight));
            *air=(1.f-*foam)*fallSat(f.aeration*(packet?.17f:.36f));
        }
        return normalize(s.transformed?zeno_water_device::transformNormal(s.geometryToObject,n):n);
    }
    const float age=fallAge(f,st.y),vy=fmaxf(0.f,9.81f*age);
    const auto section=fallSection(f,st.x,rsqrtf(f.speed*f.speed+vy*vy));
    const auto p=fallStation(f,section.u);
    const float r=fallSat(age/f.flight);
    const float3 face=normalize(make_float3(p.z*vy,f.speed,p.w*vy));
    const float3 side=make_float3(-p.w,0.f,p.z);
    const float3 along=cross(face,side);
    const float frozen=fallFrozen(f,st.x,age);
    const float a=section.u*f.length/f.scale,b=(age-f.time)*f.speed/f.scale;
    const float rib=fallNoise(.145f*a,.09f*b);
    const float curl=fallNoise(.57f*a+rib*.37f,.32f*b);
    const float chop=fallNoise(1.85f*a+.4f*curl,1.2f*b);
    const float w=a+1.25f*rib+.37f*curl+.09f*chop;
    const float streak=fallNoise(5.5f*w,b*1.35f);
    const float fleck=fallNoise(w*17.f+streak,b*5.1f+r);
    const float envelope=fallApproach(f,age);
    const float inlet=fallInlet(f)*fallRamp(-age*f.speed/(32.f*f.scale));
    const float strength=f.turbulence*fallMix(.25f,1.f,envelope);
    const float half=section.half*fallThicknessRatio(rib,curl,chop,fallBreakup(f,r));
    const float faceSign=st.y>.5f?-1.f:1.f;
    const float rimSign=st.x<.5f?-1.f:1.f;
    // Fold the two normals onto a common, outward-facing edge normal.
    const float3 normal=normalize(face*(faceSign*section.width)+
        side*(rimSign*section.round*half/section.radius));
    const float3 across=cross(along,normal)*faceSign;
    const float filament=fallNoise(2.8f*w+.18f*fleck,.48f*b);
    float3 n=normalize(normal+(across*(.18f*curl+.18f*streak+.12f*fleck+.1f*filament)+
        along*(.1f*chop+.087f*fleck))*strength*(faceSign*section.width)+
        along*(.22f*strength*section.round*streak));
    if(foam) {
        const float broken=fallRamp(r*1.55f)*f.breakup;
        const float onset=fallRamp(1.f+age*f.speed/(20.f*f.scale));
        // Advect fine strands along the flow. Convert optical depth to
        // coverage smoothly so a crest never jumps to an opaque material.
        const float thread=fallNoise(w*41.f+fleck,b*6.2f);
        const float white=.025f*onset+.24f*r+.51f*broken+.13f*curl+.11f*chop+
                          .21f*streak+.14f*fleck+.12f*thread-.21f*rib+.22f*filament;
        const float density=f.aeration*(envelope+.07f*inlet);
        const float froth=fmaxf(0.f,white);
        *foam=1.f-exp2f(-density*3.2f*froth*froth);
        // Estimate the refracted chord of this elliptical cross section.
        // The short axis limits path length even for a grazing air ray.
        const float3 dir=s.transformed?normalize(zeno_water_device::transformVector(s.geometryToObject,ray)):normalize(ray);
        const float cosine=fabsf(dot(dir,normal));
        const float chord=2.f*fallMix(half,section.radius,section.round)*rsqrtf(.44f+.56f*cosine*cosine);
        const float depth=(.022f*onset+.38f*r+1.34f*broken+.11f*froth)*chord/f.scale;
        const float entrained=fallSat(.72f+.32f*filament+.28f*streak-.25f*rib);
        *air=(1.f-*foam)*(1.f-exp2f(-density*1.65f*depth*entrained));
    }
    if(frozen>0.f) {
        const float upstream=fminf(0.f,age*f.speed/f.scale);
        const float grooves=fallNoise(3.1f*a,7.f*r+2.f*upstream)+.48f*fallNoise(11.f*a,14.f*r+5.f*upstream);
        n=normalize(n*(1.f-frozen)+(normal+.155f*grooves*across)*frozen);
    }
    n=impactNormal(s,position,n,foam,air);
    if(tangent)*tangent=across-n*dot(across,n);
    return normalize(s.transformed?zeno_water_device::transformNormal(s.geometryToObject,n):n);
}

#ifdef ZENO_WATER_ICE
__device__ inline const zeno_water_device::Patch* detachedPatch(const zeno_water_device::Surface& s) {
    if(!s.ice.detached)return nullptr;
    auto id=optixGetClusterId();const auto* o=object(id);
    const auto& p=o->patches[id];
    return p.coarseEdges==zeno_water_device::PlatePatch?&p:nullptr;
}
__device__ inline float3 plateNormal(const float3* v) {
    return normalize(cross(v[1]-v[0],v[2]-v[0]));
}
#endif
__forceinline__ __device__ float3 normal(float3 position,const float4* worldToObject=nullptr,int vertex=-1) {
    const auto* s=surface();if(!s)return make_float3(0,1,0);
#ifdef ZENO_WATER_ICE
    if(detachedPatch(*s)) {
        float3 vertices[3];optixGetTriangleVertexData(vertices);
        return plateNormal(vertices);
    }
#endif
    if(s->fall.stations && !s->fall.impact) {
        float2 uv[3];
        return sheetNormal(*s,sheetUV(*s,uv,vertex),position);
    }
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
    if(s->fall.impact)n=impactNormal(*s,position,normalize(n));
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
__forceinline__ __device__ void waveAttributes(MatInput& attrs,float2* uv,float3* variance,float footprint,float2* foamSlope,float* crestLight,IceSample* ice) {
    const auto* s=surface();
    // U follows +X and V follows +Z on the undisplaced surface.
    zeno_water_device::SlopeFilter filtered{};
    if(variance && s && footprint>0.f && (isOcean(*s) || s->rain.density>0.f))
        filtered.pixelVariance=footprint*footprint/12.f;
    zeno_water_device::Horizontal d{};
    float2 rest[3];
    const auto offset=lateral?restOffset(*s,attrs.vertices,-1,rest):make_float2(0.f);
    auto wave=s?waves(*s,attrs.objPos,attrs.worldToObject,offset,lateral?&d:nullptr,
                       filtered.pixelVariance>0.f?&filtered:nullptr,&attrs.waterFoam,&attrs.waterBubbles,ice):zeno_water_device::Sample{};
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
    if(s && s->fall.impact) {
        localNormal=impactNormal(*s,attrs.objPos,normalize(localNormal),&attrs.waterFoam,&attrs.waterBubbles);
        localTangent-=dot(localTangent,localNormal)*localNormal;
    }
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
__forceinline__ __device__ void attributes(MatInput& attrs,float2* uv,float3* variance=nullptr,float footprint=0.f,float2* foamSlope=nullptr,float* crestLight=nullptr,IceSample* ice=nullptr) {
    const auto* s=surface();
#ifdef ZENO_WATER_ICE
    if(s && s->ice.detached)if(const auto* patch=detachedPatch(*s)) {
        const auto& w=s->wakes[patch->x].wake;
        const auto& p=s->ice.breaks[patch->x].plates[patch->y];
        const auto n=plateNormal(attrs.vertices);
        attrs.N=normalize(transformNormal(n,attrs.worldToObject));
        float3 t=make_float3(p.c,p.c*p.dx+p.s*p.dz,p.s);
        if(s->transformed)t=zeno_water_device::transformVector(s->objectToGeometry,t);
        t-=n*dot(n,t);
        if(dot(t,t)<1.e-7f)t=attrs.vertices[1]-attrs.vertices[0];
        attrs.T=normalize(transformVector(t,attrs.objectToWorld));attrs.B=cross(attrs.T,attrs.N);
        for(int i=0;i<3;++i) {
            const auto a=s->transformed?zeno_water_device::transformPoint(s->geometryToObject,attrs.vertices[i]):attrs.vertices[i];
            const float x=a.x-w.x-p.x,z=a.z-w.z-p.z;
            uv[i]=make_float2(p.c*x+p.s*z,p.c*z-p.s*x);
        }
        if(ice) {
            const auto b=optixGetTriangleBarycentrics();
            const auto q=uv[0]*(1.f-b.x-b.y)+uv[1]*b.x+uv[2]*b.y;
            const auto local=q+make_float2(float(p.seed&65535)*.001f,float(p.seed>>16)*.001f);
            const unsigned part=optixGetPrimitiveIndex()%8;
            const bool wall=part>=2;
            // Split optical thickness between entry and exit interfaces.
            const float vein=zeno_water_device::iceNoise(9.f*local.x,9.f*local.y);
            const float frost=__saturatef((wall?.81f:.54f)+.37f*vein);
            *ice={1.f,0.f,frost,(part==0?.88f:.12f)*p.draft,0.f,local,part==0?p.snow:0.f,
                  (wall?.82f:.23f)*(.75f+.53f*vein),true};
        }
        attrs.proceduralTriangle=true;attrs.triangleUVs=uv;attrs.vertex_idx=make_uint3(0,1,2);
        return;
    }
#endif
    if(s && s->fall.stations && !s->fall.impact) {
        float3 tangent;
        const auto incident=transformVector(optixGetWorldRayDirection(),attrs.worldToObject);
        const auto st=sheetUV(*s,uv);
        const auto n=sheetNormal(*s,st,attrs.objPos,&tangent,&attrs.waterFoam,&attrs.waterBubbles,incident);
#ifdef ZENO_WATER_ICE
        if(ice && s->fall.freeze>0.f) {
            using namespace zeno_water_device;
            const auto& f=s->fall;
            const bool trail=fallTrailUV(st.x);
            const float u=trail?fallLaunch(f,fallSource(st.x)):st.x;
            const float age=trail?0.f:fallAge(f,st.y);
            const float a=fallFrozen(f,u,age);
            const float cover=trail?float(a>.5f):a;
            attrs.waterFoam*=1.f-cover;attrs.waterBubbles*=1.f-cover;
            const float2 q=make_float2(u*f.length,trail?st.y*f.scale:age*f.speed+4.905f*fmaxf(0.f,age)*fmaxf(0.f,age));
            const float frost=.57f+.32f*fallNoise(4.f*q.x,.65f*q.y);
            *ice={cover,0.f,frost,f.iceDepth*cover,0.f,q,0.f,0.f};
        }
#endif
        attrs.N=normalize(transformNormal(n,attrs.worldToObject));
        if(s->transformed)tangent=zeno_water_device::transformVector(s->objectToGeometry,tangent);
        attrs.T=normalize(transformVector(tangent,attrs.objectToWorld));
        attrs.B=cross(attrs.T,attrs.N);
        attrs.proceduralTriangle=true;attrs.triangleUVs=uv;attrs.vertex_idx=make_uint3(0,1,2);
        return;
    }
    if(s && horizontal(*s)) return waveAttributes<true>(attrs,uv,variance,footprint,foamSlope,crestLight,ice);
    waveAttributes<false>(attrs,uv,variance,footprint,foamSlope,crestLight,ice);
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
#ifdef ZENO_WATER_ICE
    if(const auto* p=detachedPatch(s)) {
        hit.face|=zeno_water_device::PlateMotion;
        hit.uv=make_float2(float(p->x),float(p->y));
        return;
    }
#endif
    if(horizontal(s) || (s.fall.stations && !s.fall.impact)) {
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
