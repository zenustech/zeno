// Close-up optical pass. All drops trace the same motion GAS in their own
// local frames. No particle instances enter the main scene or its history.
#include <optix.h>
#include <optix_device.h>
#define ZENO_RAIN_TRACE
#include "RainStreak.cuh"

using namespace zeno::water;
using namespace zeno::water::rain_optics;
using namespace zeno_water_device;
extern "C" {
__constant__ __align__(16) unsigned char rainLaunch[sizeof(RainWork)];
}
__device__ const RainWork& work() {return *reinterpret_cast<const RainWork*>(rainLaunch);}

extern "C" __global__ void __closesthit__drop() {
    const auto face=work().launch.faces[optixGetPrimitiveIndex()];
    const auto uv=optixGetTriangleBarycentrics();
    const float key=optixGetRayTime()*(Keys-1);
    const unsigned k=min(Keys-2,unsigned(key));
    const float3* n=work().launch.normals+k*Vertices;
    const auto interp=[&](unsigned i){return lerp(n[i],n[i+Vertices],key-k);};
    const float3 normal=(1.f-uv.x-uv.y)*interp(face.x)+uv.x*interp(face.y)+uv.y*interp(face.z);
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(__float_as_uint(normal.x));
    optixSetPayload_2(__float_as_uint(normal.y));
    optixSetPayload_3(__float_as_uint(normal.z));
}

namespace {
struct Frame {
    float3 x,y,z; // rows of world-to-local, including the inverse axial stretch
    float phase;
    __device__ float3 local(float3 v) const {return {dot(v,x),dot(v,y),dot(v,z)};}
    __device__ float hit(float3 origin,float3 dir,float3& normal) const {
        unsigned t=0,a=0,b=0,c=0;
        optixTrace(work().launch.gas,origin,local(dir),.0001f,4.f,phase,255,
                   OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,t,a,b,c);
        if(!t)return 0.f;
        normal=normalize(x*__uint_as_float(a)+y*__uint_as_float(b)+z*__uint_as_float(c));
        return __uint_as_float(t);
    }
};

struct DropLens {
    const Light& light;
    const RainLighting& lighting;
    const Raindrop& f;
    Motion motion;
    float pixels;

    struct Gains {
        float key;
        float lamps[sizeof(RainLighting::lamps)/sizeof(RainLamp)];
    };
    __device__ float3 incoming(float3 d,float variance,float width,const Gains& gain,float3* mean=nullptr) const {
        auto rgb=environment(light,d,mean);
        if(light.profiles) {
            const auto& src=light.source;
            if(mean)*mean+=src.irradiance*(gain.key*InvSolidAngle);
            rgb+=src.irradiance*(gain.key*lobe(d,src.key,width/(variance+src.radius*src.radius)));
        }
        unsigned i=0;
        #pragma unroll
        for(const auto& l:lighting.lamps) {
            if(dot(l.energy,l.energy)==0.f)break;
            if(mean)*mean+=l.energy*(gain.lamps[i]*InvSolidAngle);
            rgb+=l.energy*(gain.lamps[i++]*lobe(d,l.direction,width/(variance+l.radius*l.radius)));
        }
        return rgb;
    }
    __device__ float3 glass(const Frame& frame,float3 ray,float3 point,float3 normal,float blur,float t,float dt) const {
        const float c=__saturatef(-dot(normal,ray));
        const float ct=sqrtf(1.f-(1.f-c*c)/(WaterIOR*WaterIOR));
        const float variance=blur+.25f/(pixels*pixels*fmaxf(.01f,c*c));
        // Only the outgoing direction changes between internal bounces.
        Gains gain{};
        const auto& src=light.source;
        if(light.profiles)gain.key=motion.focus(t,ray,src.key,src.radius,pixels,dt);
        unsigned j=0;
        #pragma unroll
        for(const auto& l:lighting.lamps) {
            if(dot(l.energy,l.energy)==0.f)break;
            gain.lamps[j++]=motion.focus(t,ray,l.direction,l.radius,pixels,dt);
        }
        auto mean=skyMean(light);
        const float3 mirror=incoming(ray+2.f*c*normal,variance,.09f+.40f*c*c,gain,&mean);
        const float reflectance=fresnel(c,ct);
        float3 dir=(ray+(c-WaterIOR*ct)*normal)/WaterIOR;
        float3 rgb{};
        float remaining=1.f-reflectance;
        // Sequential traces keep the continuation stack at depth one.
        // Follow a second internal reflection for grazing paths and TIR.
        for(int i=0;i<3 && remaining>.002f;++i) {
            const float travel=frame.hit(point,dir,normal);
            if(travel==0.f)break;
            point+=frame.local(dir)*travel;
            float through;
            const auto out=exitRay(dir,normal,through);
            if(through>0.f) {
                const float weight=remaining*through;
                rgb+=weight*incoming(out,variance,i==0?1.f:.35f,gain);
                remaining-=weight;
            }
            dir-=2.f*dot(normal,dir)*normal;
        }
        // Use the same angular average as the analytic lens for unresolved paths.
        return rgb+reflectance*mirror+remaining*mean;
    }
    __device__ void draw(const LensTile& tile,unsigned j) const {
        const unsigned area=tile.side*tile.side;
        const unsigned k=j/area;
        const float t=tile.phases==1?.5f:float(k)/(tile.phases-1);
        const auto body=motion.shape(t,1.f);
        const float height=.5f*(body.upper+body.lower);
        const float scale=cbrtf(height);
        const float cycles=(motion.phase+motion.phaseSpan*t+motion.azimuth)/(2.f*Pi);
        const auto ref=make_float3(cosf(motion.azimuth),0.f,sinf(motion.azimuth));
        const float3 y=normalize(cross(body.axis,ref));
        const Frame frame{cross(y,body.axis),y,body.axis/height,cycles-floorf(cycles)};
        const float texel=(2.f*MaxExtent)/tile.side;
        const float u=(j%tile.side+.5f)*texel-MaxExtent;
        const float v=((j/tile.side)%tile.side+.5f)*texel-MaxExtent;
        const float3 offset=u*tile.x+v*tile.y;
        const auto center=lerp(f.a,f.b,t);
        const float3 ray=normalize(center+offset*f.radius);
        const auto origin=frame.local(offset*scale-2.f*ray);
        float3 normal;
        const float hit=frame.hit(origin,ray,normal);
        ushort4 value{};
        if(hit>0.f) {
            const auto point=origin+frame.local(ray)*hit;
            const auto rgb=clamp(glass(frame,ray,point,normal,.0006f,t,1.f/tile.phases),0.f,65504.f);
            // Positive linear entry depth in radii. Zero is reserved for a miss.
            const float depth=2.f+(hit-2.f)/scale;
            value={__half_as_ushort(__float2half_rn(rgb.x)),__half_as_ushort(__float2half_rn(rgb.y)),
                   __half_as_ushort(__float2half_rn(rgb.z)),__half_as_ushort(__float2half_rn(depth))};
        }
        tile.texels[j]=value;
    }
};
} // namespace

extern "C" __global__ void __raygen__rain() {
    const auto& w=*work().launch.workspace;
    // Distribute the launch over the actual occupied area. A single near
    // drop can use every warp, with no host count query or per-drop launch.
    unsigned j=optixGetLaunchIndex().x;
    for(unsigned k=0;k<RainBatch::probes;++k) {
        const auto& tile=work().tiles[k];
        if(tile.blend<=0.f)continue;
        const unsigned count=tile.side*tile.side*tile.phases;
        if(j<count) {
            const unsigned i=unsigned(w.batch.counts.largest[k]);
            const auto& f=w.batch.drops[i];
            const auto& lighting=w.batch.lighting[i];
            const auto e=lensExposure(w,f,lighting,k,tile.pixels);
            const auto m=motion(2000.f*f.radius,f.seed,f.untilImpact,fminf(f.untilImpact,f.shutter));
            const DropLens lens{e.light,lighting,f,m,tile.pixels};
            for(;j<count;j+=optixGetLaunchDimensions().x)lens.draw(tile,j);
        }
        j-=count;
    }
}
