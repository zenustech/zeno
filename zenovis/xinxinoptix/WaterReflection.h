#pragma once

// Receiver lookup in the forward-projected flux volume. A layer point
// follows the direction of the flat-water reflection as its height changes.
namespace waterReflection {
using zeno_water_device::ReflectionField;

__device__ __forceinline__ float fade(float lo,float hi,float x) {
    const float t=fminf(1.f,fmaxf(0.f,(x-lo)/(hi-lo)));
    return t*t*(3.f-2.f*t);
}
__device__ __forceinline__ float4 decode(ushort4 p) {
    return make_float4(__half2float(__ushort_as_half(p.x)),__half2float(__ushort_as_half(p.y)),
                       __half2float(__ushort_as_half(p.z)),__half2float(__ushort_as_half(p.w)));
}
__device__ __forceinline__ float4 bilinear(const ushort4* base,unsigned width,float2 grid) {
    const unsigned i=unsigned(grid.x),j=unsigned(grid.y);
    const auto* p=base+i+j*width;
    const float a=grid.x-i,b=grid.y-j;
    return (decode(p[0])*(1.f-a)+decode(p[1])*a)*(1.f-b)+
           (decode(p[width])*(1.f-a)+decode(p[width+1])*a)*b;
}
__device__ __forceinline__ float4 fetch(const ReflectionField& f,float2 pos) {
    float2 uv=(pos-f.origin)/f.pitch;
    uv.x=fminf(float(f.width)-1.001f,fmaxf(0.f,uv.x));
    uv.y=fminf(float(f.height)-1.001f,fmaxf(0.f,uv.y));
    return bilinear(f.rays,f.width,uv);
}
__device__ __forceinline__ float2 shift(float4 ray,float y) {
    return make_float2(ray.x,ray.y)*fmaxf(0.f,y-ray.z);
}
struct Gradient {
    float2 x,z;
    __device__ float det()const{return x.x*z.y-x.y*z.x;}
};
__device__ __forceinline__ Gradient derivative(const ReflectionField& f,float2 p,float h,float r) {
    const auto dx=make_float2(r,0.f),dz=make_float2(0.f,r);
    return {make_float2(1.f,0.f)+(shift(fetch(f,p+dx),h)-shift(fetch(f,p-dx),h))*(.5f/r),
            make_float2(0.f,1.f)+(shift(fetch(f,p+dz),h)-shift(fetch(f,p-dz),h))*(.5f/r)};
}
__device__ __forceinline__ float3 worldVector(const ReflectionField& f,float3 local) {
    const float4 v=(local.x*f.x+local.y*f.y+local.z*f.z)/f.scale;
    return make_float3(v.x,v.y,v.z);
}
struct Beam {
    float3 wi;
    float3 energy;
};
__device__ __forceinline__ bool sample(unsigned slot,float3 origin,float3 normal,
                                      ShadowPRD& vis,Beam& beam) {
    const float footprint=vis.textureConeWidth;
    const auto& f=params.water.objects[slot].reflection;
    const float4 world=make_float4(origin+params.cam.eye,1.f);
    const float h=dot(f.y,world);
    if(!(h>.001f && h<f.range))return false;
    const float2 target=make_float2(dot(f.x,world),dot(f.z,world));
    const float step=f.pitch;
    const float2 start=target+make_float2(f.light.x,f.light.z)*(h/f.light.y);
    const float2 grid=((start-f.origin)/step-make_float2(.5f))*.5f;
    const float layer=h/f.layerStep;
    const float edge=fminf(fminf(grid.x,f.width/2-1-grid.x),fminf(grid.y,f.height/2-1-grid.y));
    if(!(edge>0.f && layer<f.layers-1))return false;
    // A wall can be on camera while the pool is not. Request simulation
    // without asking for full view-dependent geometry on the next frame.
    if(params.water.hits) {
        const auto pixelId=optixGetLaunchIndex();
        const auto stripe=(pixelId.x+37u*pixelId.y)%zeno_water_device::HitMaskStripes;
        atomicOr(&params.water.hits->waves[stripe],1ull<<slot);
    }

    const unsigned k=unsigned(layer);
    const float t=layer-k;
    const unsigned cells=f.width*f.height;
    const auto* slice=f.rays+cells+k*(cells/4);
    const float4 flux=bilinear(slice,f.width/2,grid)*(1.f-t)+bilinear(slice+cells/4,f.width/2,grid)*t;
    if(!(flux.w>.15f*f.flatFlux))return false;
    // Use the energy centroid to seed a local differential solve. It
    // restores narrow folds lost when filtering the coarse forward grid.
    const float3 mean=make_float3(flux.x,flux.y,flux.z)/flux.w;
    const float2 seed=target-make_float2(mean.x,mean.y)*(h-mean.z);
    const float pixel=footprint*f.scale;
    const float alpha=f.roughness*f.roughness;
    const float spread=sqrtf(.25f*f.angularRadius*f.angularRadius+2.f*alpha*alpha);
    const float radius=fmaxf(step,fmaxf(.5f*pixel,h*spread));
    if(radius>.45f)return false;
    float2 p=seed;
    float4 ray=fetch(f,p);
    float2 error=target-p-shift(ray,h);
    float2 trial;
    float2 residual;
    // Regularize the inverse near folds where the determinant crosses zero.
    auto j=derivative(f,p,h,radius);
    float area=j.det();
    const float2 delta=make_float2(j.z.y*error.x-j.z.x*error.y,j.x.x*error.y-j.x.y*error.x)
                       *(area/(area*area+.08f));
    trial=p+delta*fminf(1.f,.25f*rsqrtf(fmaxf(1.e-10f,dot(delta,delta))));
    const auto refined=fetch(f,trial);
    residual=target-trial-shift(refined,h);
    if(dot(residual,residual)<dot(error,error)) {
        p=trial;ray=refined;error=residual;
        j=derivative(f,p,h,radius);
        area=j.det();
    }
    const float rise=h-ray.z;
    const float2 uv=(p-f.origin)/step;
    if(!(rise>0.f && ray.w>0.f && uv.x>=0.f && uv.x<f.width-1 && uv.y>=0.f && uv.y<f.height-1))return false;
    const float3 local=make_float3(p.x-target.x,-rise,p.y-target.y);
    const float travel=length(local);
    const auto wi=worldVector(f,local/travel);
    if(travel>=f.range || dot(wi,normal)<=0.f)return false;
    // At a grazing exit the light disk projects to an ellipse, longest
    // in the ray direction. Convolve the local ray bundle with that ellipse.
    // det(J J^T + B) stays positive at folds. Normalize by the flat-water
    // determinant so increasing blur cannot add energy on a flat patch.
    const float2 slope=make_float2(ray.x,ray.y);
    const float sigma=travel*spread;
    const float ratio=sigma/(2.5f*radius);
    const float v=ratio*ratio;
    const float w=v+.5f*(pixel/radius)*(pixel/radius);
    const float2 axis=make_float2(-slope.y,slope.x);
    const float a=dot(j.x,axis),b=dot(j.z,axis);
    const float common=w*(w+v*dot(slope,slope))+.14f*.14f;
    const float flat=1.f+2.f*w+v*dot(slope,slope)+common;
    const float blurred=area*area+w*(dot(j.x,j.x)+dot(j.z,j.z))+v*(a*a+b*b)+common;
    const float peak=fmaxf(0.f,sqrtf(flat/blurred)-1.05f);
    // Accept a larger residual along the projected major axis only.
    const float filter=1.4f*radius+pixel;
    const float along=dot(error,slope);
    const float residual2=dot(error,error)-sigma*sigma*along*along/
        (filter*filter+sigma*sigma*(1.f+dot(slope,slope)));
    // Blend two estimates of focused excess. The forward term includes
    // all crossing bundles and survives a failed local solve. The differential
    // term resolves the high-frequency structure of the dominant bundle.
    const float concentration=fmaxf(0.f,flux.w/f.flatFlux-1.05f);
    const float broad=f.flatFlux*concentration/(1.f+.24f*concentration);
    const float sharp=ray.w*peak/(1.f+.24f*peak)*
        (1.f-fade(.35f*filter,1.8f*filter,sqrtf(fmaxf(0.f,residual2))));
    const float weight=(.32f*broad+.68f*sharp)*(travel/fmaxf(.12f*travel,rise))*
        fade(0.f,f.movingWindow?.065f*f.width:2.f,edge)*fade(0.f,2.f*radius,rise)*
        (1.f-fade(.78f*f.range,f.range,travel))*(1.f-fade(float(f.layers)-2.f,float(f.layers)-1.f,layer))*
        (1.f-fade(.18f,.45f,radius))*(1.f-fade(.05f,.5f,f.roughness));
    if(!(weight>1.e-5f))return false;

    // Both segments must be clear. Keep ordinary cutout and transparent
    // shadow handling and avoid tracing into the sampled water endpoint.
    // Direct lighting has finished. Reuse its shadow payload and continue
    // the RNG sequence, but reset all per-path state before each beam.
    vis.lightIdx=UINT_MAX;
    vis.attanuation=make_float3(1.f);vis.radiance=make_float3(0.f);
    vis.depth=0;vis.nonThinTransHit=0;vis.resumeShadowT=-1.f;
    vis.vol.homo_matid=UINT_MAX;vis.fog_dt=vis.fog_tmax=0.f;
    vis.waterLeg=false;vis.sunCandidate=false;vis.sunRadius=0.f;
    vis.textureConeSpread=0.f;
    vis.origin=origin;vis.ShadowNormal=normal;
    const float distance=travel/f.scale;
    const float eps=fminf(.2f*distance,.4f*step/f.scale);
    vis.maxDistance=distance-eps;
    traceOcclusion(params.handle,origin,wi,0.f,vis.maxDistance,&vis,~LightMatMask & EverythingMask);
    if(lengthSquared(vis.attanuation)==0.f)return false;
    // Start a distinct shadow segment. A transparent first leg must not
    // carry a cutout resume distance or an unfinished medium into the sky.
    // Preserve attenuation and advance the RNG across both segments.
    vis.resumeShadowT=-1.f;
    vis.vol.homo_matid=UINT_MAX;
    vis.depth=0;vis.nonThinTransHit=0;vis.fog_dt=vis.fog_tmax=0.f;
    vis.radiance=make_float3(0.f);vis.textureConeWidth=footprint;
    vis.ShadowNormal=worldVector(f,make_float3(0.f,1.f,0.f));
    vis.origin=origin+wi*distance+vis.ShadowNormal*eps;
    vis.maxDistance=FLT_MAX;
    traceOcclusion(params.handle,vis.origin,worldVector(f,f.light),0.f,FLT_MAX,&vis,~LightMatMask & EverythingMask);
    beam={wi,weight*f.irradiance*vis.attanuation};
    return lengthSquared(beam.energy)>0.f;
}
} // namespace waterReflection
