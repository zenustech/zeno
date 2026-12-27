#pragma once
#include "RainBatch.h"

namespace rainLight {
using namespace zeno_water_device;
__device__ bool sheltered(float3 p,float3 up) {
    // A glass roof still stops a drop. Test physical intersections along
    // the incoming path, independently of optical transmission.
    if(!params.handle)return false;
    optixTraverse(params.handle,p,up,1.e-4f,1.e16f,0.f,DefaultMatMask,
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        RAY_TYPE_OCCLUSION,RAY_TYPE_COUNT,RAY_TYPE_OCCLUSION);
    return optixHitObjectIsHit();
}
__device__ bool sample(GenericLight& light,float3 p,RainLamp& lamp,float& dist) {
    if(light.type==zeno::LightType::Direction||light.intensity<=0.f||!light.mask)return false;
    LightSampleRecord l{};
    if(light.type==zeno::LightType::Spot||light.type==zeno::LightType::Projector) {
        const bool spot=light.type==zeno::LightType::Spot;
        if(spot)light.cone.sample(&l,{},p);
        else light.point.SampleAsLight(&l,{},p);
        const float n=dot(-l.dir,light.N);
        if(n<=0.f||l.intensity<=0.f)return false;
        const float f=clamp(light.spreadMajor,.001f,.999f);
        const float g=spot||light.spreadMinor<=0.f?f:clamp(light.spreadMinor,.001f,.999f);
        const float u=dot(-l.dir,light.T)/(n*tanf(f*1.5707963f));
        const float v=dot(-l.dir,light.B)/(n*tanf(g*1.5707963f));
        if(fabsf(u)>1.f||fabsf(v)>1.f)return false;
        if(!spot)l.intensity=PointIntensity(n*n*l.dist*l.dist,n*l.dist,1.f);
        l.uv=.5f+.5f*make_float2(u,v);
    } else if(light.type==zeno::LightType::IES && light.ies) {
        sampleSphereIES(l,{},p,light.cone.p,0.f);
        if(l.PDF<=0.f)return false;
        const float x=dot(-l.dir,light.T),y=dot(-l.dir,light.B);
        float azimuth=(x==0.f&&y==0.f)?0.f:atan2f(y,x);
        if(azimuth<0.f)azimuth+=2.f*M_PIf;
        l.intensity*=sampleIES(reinterpret_cast<const float*>(light.ies),
            azimuth,atan2f(sqrtf(x*x+y*y),dot(-l.dir,light.N)));
    } else if(light.shape==zeno::LightShape::Point) {
        light.point.SampleAsLight(&l,{},p);
        l.uv=make_float2(.5f);
    } else {
        float3 n;
        float area;
        bool sphere=false;
        switch(light.shape) {
        case zeno::LightShape::Plane:
        case zeno::LightShape::Ellipse:
            l.p=light.planar.center();n=light.N;
            area=light.planar.frame(n).Area()*(light.shape==zeno::LightShape::Ellipse?.7853982f:1.f);break;
        case zeno::LightShape::Sphere:
            l.p=light.sphere.center;area=.25f*light.sphere.area;n={};sphere=true;break;
        case zeno::LightShape::TriMesh:
            l.p=light.triangle.center();n=light.triangle.faceNormal;area=light.triangle.area;break;
        default:return false;
        }
        float3 delta=l.p-p;
        float d2=dot(delta,delta);
        if(d2<1.e-9f||area<=0.f)return false;
        l.dist=sqrtf(d2);l.dir=delta/l.dist;l.uv=make_float2(.5f);
        float cosine=sphere?1.f:dot(n,-l.dir);
        if(light.config&zeno::LightConfigDoubleside)cosine=fabsf(cosine);
        if(cosine<=0.f)return false;
        l.n=sphere?-l.dir:n;l.NoL=cosine;
        float projected=area*cosine;
        l.intensity=projected/(d2+.3183099f*projected);
        lamp.radius=sqrtf(.3183099f*l.intensity);
        if(light.spreadMajor<1.f&&light.spreadNormalize!=0.f)
            l.intensity*=light_spread_attenuation(l,light);
    }
    if(!(l.dist>.0003f)||!cihouMaxDistanceContinue(l,light))return false;
    if(light.falloffExponent!=2.f)l.intensity*=powf(l.dist,2.f-light.falloffExponent);
    auto c=cihouLightEmission(l,light,1u);
    lamp.energy=make_float3(c.x,c.y,c.z)*l.intensity;
    lamp.direction=l.dir;
    dist=l.dist;
    return isfinite(lamp.energy.x+lamp.energy.y+lamp.energy.z);
}
// The origin is the actual midpoint of the drop, in camera-relative space.
// One scene hit per angular texel supplies both reflection and refraction.
// A miss has zero alpha and retains the original filtered sky.
__device__ __noinline__ float4 scene(float3 pos,unsigned pixel) {
    const float a=((pixel%RainBatch::width+.5f)/RainBatch::width-.25f)*6.283185307f;
    const float b=((pixel/RainBatch::width+.5f)/RainBatch::height-.5f)*3.14159265f;
    float sa,ca,sb,cb;
    sincosf(a,&sa,&ca);
    sincosf(b,&sb,&cb);
    RadiancePRD q{};
    q.pixel_area=q.textureConeSpread=6.283185307f/RainBatch::width;
    q.attenuation=make_float3(1.f);
    q.maxDistance=1.e16f;
    q.seed=1664525u*pixel+1013904223u;
    q.samplerPixel=pixel;
    q.medium=DisneyBSDF::PhaseFunctions::vacuum;
    q.origin=pos;
    q.direction=make_float3(cb*ca,sb,cb*sa);
    q.ss_alpha_queue[0]=half3(-1.f);
    q.minSpecRough=.01f;
    // Secondary shading avoids primary and first-bounce guide writes.
    q.depth=2;
    q.max_depth=3;
    for(unsigned skip=0;skip<8;++skip) {
        const float tmin=q._tmin_;
        const unsigned mask=q._mask_;
        q._tmin_=0.f;
        q._mask_=EverythingMask;
        q.alphaHit=false;
        traceRadiance(params.handle,q.origin,q.direction,tmin,q.maxDistance,&q,mask);
        if(!q.alphaHit)break;
    }
    if(q._tmax_>=1.e16f||q.alphaHit||!isfinite(q.radiance.x+q.radiance.y+q.radiance.z))return {};
    return make_float4(clamp(q.radiance,0.f,1.e4f),1.f);
}

__device__ __noinline__ void run(){
    auto& batch=*params.rainBatch;
    const auto idx=optixGetLaunchIndex();
    const unsigned i=idx.x+idx.z*RainBatch::launchWidth;
    if(i>=RainBatch::capacity) {
        const unsigned k=(i-RainBatch::capacity)/RainBatch::texels;
        const auto entry=batch.counts.largest[k];
        if(!entry)return;
        const auto& f=batch.drops[unsigned(entry)];
        const unsigned texel=(i-RainBatch::capacity)%RainBatch::texels;
        batch.maps[k][texel]=params.handle?scene(.5f*(f.start+f.end()),texel):make_float4(0.f);
        return;
    }
    if(i>=batch.counts.count)return;
    auto& drop=batch.drops[i];
    const float3 pos=.5f*(drop.start+drop.end());
    if(sheltered(pos,normalize(drop.upstream))){drop.weight=0.f;return;}
    RainLighting lit{};
    lit.keyVisibility=make_float3(1.f);
    // The sky key is specified in texture space. The distant light is
    // already in world space, matching the CUDA illumination pass.
    if(params.handle && params.waveLight.w>0.f) {
        auto dir=make_float3(params.waveLight);
        if(params.lightSelection.pmf(LightSelection::Group::Distant)==0.f) {
            const auto& inv=params.sky_onitator;
            dir=make_float3(dot(make_float3(inv[0]),dir),dot(make_float3(inv[1]),dir),dot(make_float3(inv[2]),dir));
        }
        ShadowPRD key{};
        key.origin=pos;
        key.attanuation=make_float3(1.f);
        key.maxDistance=1.e16f;
        key.depth=1;
        traceOcclusion(params.handle,pos,dir,1.e-4f,key.maxDistance,&key,DefaultMatMask);
        lit.keyVisibility=key.attanuation;
    }
    if(!params.num_lights || !params.lights) {
        batch.lighting[i]=lit;
        return;
    }
    float best=0.f,next=0.f;
    const float3 world=pos+params.cam.eye;
    const auto tree=reinterpret_cast<pbrt::LightTreeSampler*>(params.lightTreeSampler);
    // Use stable light-tree quantiles in scenes with many emitters.
    // Keep only the two strongest visible candidates after occlusion.
    const bool many=params.num_lights>32u && tree;
    unsigned previous=~0u;
    for(unsigned j=0;j<(many?8u:params.num_lights);++j) {
        unsigned index=j;
        if(many) {
            const auto pick=tree->sample((j+.5f)/8.f,reinterpret_cast<const Vector3f&>(world),{});
            if(pick.prob<=0.f||pick.lightIdx>=params.num_lights||pick.lightIdx==previous)continue;
            previous=index=pick.lightIdx;
        }
        RainLamp lamp{};
        float dist;
        if(!sample(params.lights[index],world,lamp,dist))continue;
        float e=dot(lamp.energy,make_float3(.25f,.65f,.10f));
        if(e<=next||e<1.e-5f)continue;
        ShadowPRD shadow{};
        shadow.origin=pos;shadow.attanuation=make_float3(1.f);shadow.lightIdx=index;
        shadow.maxDistance=dist;shadow.depth=1;
        if(params.handle)traceOcclusion(params.handle,pos,lamp.direction,1.e-4f,dist-.0002f,&shadow,DefaultMatMask);
        lamp.energy*=shadow.attanuation;
        e=dot(lamp.energy,make_float3(.25f,.65f,.10f));
        if(e>best){
            lit.lamps[1]=lit.lamps[0];next=best;
            lit.lamps[0]=lamp;best=e;
        }else if(e>next){lit.lamps[1]=lamp;next=e;}
    }
    batch.lighting[i]=lit;
}
} // namespace rainLight
