// Independent optical pass. Only macro flakes participate in this scene.
// It writes the same depth-tested weather records as the filtered cards.
#include <optix.h>
#include <optix_device.h>
#include "SnowIce.cuh"
using namespace zeno::water;
using namespace zeno::water::snow;
using namespace zeno_water_device;
extern "C" {
__constant__ __align__(16) unsigned char snowLaunch[sizeof(SnowWork)];
}

__device__ const SnowWork& work() {return *reinterpret_cast<const SnowWork*>(snowLaunch);}

// Fetch the current triangle inside CH. Several consecutive traversals in
// raygen must never share a facet normal.
extern "C" __global__ void __closesthit__facet() {
    float3 v[3];
    optixGetTriangleVertexData(v);
    auto n=normalize(optixTransformNormalFromObjectToWorldSpace(cross(v[1]-v[0],v[2]-v[0])));
    if(dot(n,optixGetWorldRayDirection())>0.f)n=-n;
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(__float_as_uint(n.x));
    optixSetPayload_2(__float_as_uint(n.y));
    optixSetPayload_3(__float_as_uint(n.z));
}
namespace {
struct Facet {
    float distance;
    float3 normal;
};
__device__ float3 local(const IceFrame& basis,float3 v) {
    return {dot(v,basis.u),dot(v,basis.v),dot(v,basis.n)};
}
struct CrystalRay {
    OptixTraversableHandle scene;
    float scaleZ;
    // Keep distances in radii and directions normalized in the physical
    // frame. Scaling only at traversal preserves the Snell angles.
    __device__ Facet trace(float3 origin,float3 dir,float lo,float hi) const {
        unsigned t=0,x=0,y=0,z=0;
        origin.z*=scaleZ;dir.z*=scaleZ;
        optixTrace(scene,origin,dir,lo,hi,0.f,255,OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,t,x,y,z);
        if(!t)return {};
        return {__uint_as_float(t),normalize(make_float3(__uint_as_float(x),__uint_as_float(y),scaleZ*__uint_as_float(z)))};
    }
};
__device__ float3 world(const IceFrame& basis,float3 v) {
    return v.x*basis.u+v.y*basis.v+v.z*basis.n;
}
__device__ void traceIce(const SnowLaunch& view,const Flake& f,float3 center,float3 ray,
                         float3& sum,float& weight,float& depth) {
    const auto& light=view.light;
    const float inv=rsqrtf(dot(f.u,f.u));
    IceFrame basis{f.u*inv,f.v*inv,cross(f.u,f.v)*(inv*inv),-ray};
    const auto eye=local(basis,-center)*inv;
    const auto dir=local(basis,ray);
    const float taper=rain::fade((solidSize(f,view.p)-SolidPixels)/60.f);
    CrystalRay crystal{view.crystals[f.texture],1.f/(.18f+.5f*taper)};
    const float distance=length(eye);
    const auto hit=crystal.trace(eye,dir,fmaxf(0.f,distance-1.1f),distance+1.1f);
    if(!hit.distance)return;
    const auto point=eye+hit.distance*dir;
    const auto uv=make_float2(.5f+.5f*point.x,.5f+.5f*point.y);
    const auto ice=crystalDetail(view.atlas+f.texture*FlakeStride,uv,f.size);
    const float epsilon=fmaxf(.00004f,hit.distance*6.e-7f);
    float3 inside=bendIce(dir,hit.normal,1.f/1.31f),origin=point;
    IceExit exit{};
    for(int i=0;i<3 && dot(inside,inside)>.5f;++i) {
        const auto back=crystal.trace(origin,inside,epsilon,2.1f);
        if(!back.distance)break;
        const auto through=bendIce(inside,back.normal,1.31f);
        if(dot(through,through)>.5f) {
            exit.direction=world(basis,through);
            exit.cosine=__saturatef(-dot(through,back.normal));
            break;
        }
        origin+=inside*back.distance;
        inside-=2.f*dot(inside,back.normal)*back.normal;
    }
    const auto key=local(basis,light.source.key);
    if(dot(hit.normal,key)>0.f && crystal.trace(point,key,epsilon,2.1f).distance>0.f)exit.shadow=1.f;
    float coverage=1.f;
    const auto color=iceRadiance(light,basis,ice,f.size,coverage,exit,world(basis,hit.normal),f.light);
    const float opacity=__saturatef(coverage*f.weight);
    sum+=color*opacity;
    weight+=opacity;
    depth=fminf(depth,hit.distance*dot(ray,view.p.camera.front)/inv);
}
} // namespace

extern "C" __global__ void __raygen__snow() {
    const unsigned count=work().count;
    if(!count)return;
    const unsigned index=optixGetLaunchIndex().x;
    const unsigned group=index/256;
    const unsigned slot=group%count;
    const auto& rect=work().rects[slot];
    const auto& view=work().view;
    const auto& p=view.p;
    const auto& c=p.camera;
    const auto& f=view.close->flakes[rect.index];
    const auto open=dlssProject(c,f.center-.5f*f.travel,p.width,p.height);
    const auto shut=dlssProject(c,f.center+.5f*f.travel,p.width,p.height);
    const float sweep=length(shut-open);
    const unsigned stride=256*(1+(optixGetLaunchDimensions().x/256-1-slot)/count);
    for(unsigned i=256*(group/count)+index%256;i<rect.width*rect.height;i+=stride) {
        const unsigned x=rect.x+i%rect.width,y=rect.y+i/rect.width;
        float3 sum=make_float3(0.f);
        float weight=0.f,depth=32.f;
        // Clip long exposures to the times the pixel can see the crystal.
        // The bounding sphere includes the facet relief and the pixel corners.
        float begin=-.5f,end=.5f;
        if(sweep>f.size*.5f) {
            const auto ray=normalize(c.front*c.focal_length+
                c.right*(((x+.5f)/p.width-.5f+c.horizontal_shift)*c.width)+
                c.up*(((y+.5f)/p.height-.5f+c.vertical_shift)*c.height));
            const float3 delta=f.travel-ray*dot(f.travel,ray);
            const float3 origin=f.center-ray*dot(f.center,ray);
            const float t=-dot(origin,delta)/fmaxf(1.e-18f,dot(delta,delta));
            const float3 nearest=origin+t*delta;
            const float d2=1.21f*dot(f.u,f.u)-dot(nearest,nearest);
            if(d2<=0.f)continue;
            const float span=sqrtf(d2/fmaxf(1.e-18f,dot(delta,delta)));
            begin=fmaxf(begin,t-span);
            end=fminf(end,t+span);
            if(begin>=end)continue;
        }
        // Keep the original four subpixel samples for short shutters.
        // Cover long sweeps in groups of four, rotating the spatial order
        // between groups to avoid coherent streaks on narrow crystal arms.
        const float lengthPx=(end-begin)*sweep;
        const int samples=4*min(12,max(1,int(ceilf(lengthPx*.75f))));
        const float step=(end-begin)/samples;
        for(int sample=0;sample<samples;++sample) {
            const int k=(sample+(sample>>2))&3;
            const float sx=x+(.125f+.25f*k);
            const float sy=y+(.125f+.25f*((2*k+1+k/2)%4));
            const auto ray=normalize(c.front*c.focal_length+
                c.right*((sx/p.width-.5f+c.horizontal_shift)*c.width)+
                c.up*((sy/p.height-.5f+c.vertical_shift)*c.height));
            const float t=begin+(sample+.5f)*step;
            traceIce(view,f,f.center+t*f.travel,ray,sum,weight,depth);
        }
        if(weight>0.f)publishSnow(p,x,y,depth,LitDrop,weatherRGB(sum/weight),weight*step);
    }
}
