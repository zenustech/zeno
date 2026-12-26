#include "WaterScene.h"
#include "RainBatch.h"
#include <sutil/vec_math.h>
#include <cuda_fp16.h>
#include "WaterSampling.h"
#include "../../zenovis/xinxinoptix/RenderCamera.h"
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include "SnowIce.cuh"
#include "SnowMesh.cuh"
#include "RainMesh.cuh"

namespace zeno::water::rain_optics {
__device__ float3 projectionRay(const Projection& p,int x,int y) {
    const auto& c=p.camera;
    return normalize(c.front*c.focal_length+
        c.right*(((x+.5f)/p.width-.5f+c.horizontal_shift)*c.width)+
        c.up*(((y+.5f)/p.height-.5f+c.vertical_shift)*c.height));
}

template<class Lens=void>
__device__ void streak(const Projection& p,float3 a,float3 b,float radius,float weight,float seed,
                       rain_optics::Motion motion,const Exposure& shower,unsigned firstLane,unsigned lanes,const RainLighting* local=nullptr,
                       const Lens* mesh=nullptr) {
    const auto& c=p.camera;
    const float za=dot(a,c.front),zb=dot(b,c.front);
    const float z=.5f*(za+zb);
    const float pixel=pixelFootprint(p,z);
    const float r2=radius*radius+.64f*pixel*pixel;
    const float gain=weight*p.strength*rain::fade((z-.065f)*16.f)*radius*radius/r2;
    if(gain<.0019f)return;
    const auto start=dlssProject(c,a,p.width,p.height),end=dlssProject(c,b,p.width,p.height);
    const float2 d=end-start;
    const float bound=MaxExtent*sqrtf(r2)*c.focal_length*fmaxf(p.width/c.width,p.height/c.height)/
                      (fminf(za,zb)-MaxExtent*radius)*fmaxf(length(a)/za,length(b)/zb);
    const bool vertical=fabsf(d.x)<fabsf(d.y);
    const float u=vertical?start.y:start.x,v=vertical?start.x:start.y;
    const float du=vertical?d.y:d.x,dv=vertical?d.x:d.y;
    const int major=vertical?p.height:p.width,minor=vertical?p.width:p.height;
    const int lo=max(0,__float2int_rd(u+fminf(du,0.f)-bound));
    const int hi=min(major-1,__float2int_rd(u+fmaxf(du,0.f)+bound));
    const float invDu=fabsf(du)>.001f?1.f/du:0.f;
    const float3 vel=b-a;
    const float invR=rsqrtf(r2);
    const auto& light=shower.light;
    const auto center=normalize(a+b);
    const auto side=cross(vel,center);
    const float3 across=dot(side,side)>1.e-18f?normalize(side):c.right;
    const float fraction=motion.duration>=shower.shutter?1.f:motion.duration/shower.shutter;
    const float horizontal=center.x*center.x+center.z*center.z;
    const float az=atan2f(center.z,center.x);
    const float resolved=rain::fade((radius/pixel-.22f)*.68f);
    const float detail=rain::fade((radius/pixel-.42f)*1.45f)*
                       rain::fade((shower.opticalDistance-length(.5f*(a+b)))*4.f);
    // Partition scanlines among the assigned warps. All lanes can help
    // with the columns on macro shots where there are more threads than rows.
    const int rows=hi-lo+1;
    if(rows<=0)return;
    const int step=min(rows,int(lanes));
    const int startColumn=int(firstLane)/step;
    const int columnStep=1+(int(lanes)-1-int(firstLane)%step)/step;
    for(int i=lo+int(firstLane)%step;i<=hi;i+=step) {
        const float mid=v+__saturatef((i+.5f-u)*invDu)*dv;
        const int first=max(0,__float2int_rd(mid-1.42f*bound));
        const int last=min(minor-1,__float2int_rd(mid+1.42f*bound));
        for(int j=first+startColumn;j<=last;j+=columnStep) {
            const int x=vertical?j:i,y=vertical?i:j;
            const float3 ray=projectionRay(p,x,y);
            const float3 ap=a-dot(a,ray)*ray,vp=vel-dot(vel,ray)*ray;
            const float vv=dot(vp,vp);
            const float t=vv>1.e-16f?__saturatef(-dot(ap,vp)/vv):.5f;
            const auto nearest=ap+vp*t;
            // All admissible deformations fit inside this swept bound.
            if(dot(nearest,nearest)>r2*MaxExtent*MaxExtent)continue;
            auto analytic=[&]() -> Sample {
                // Freeze the cross section only for this ray's short residence
                // interval. Along the streak, t advances through the exposure.
                auto body=motion.shape(t,resolved);
                const float ratio=.5f*(body.upper+body.lower);
                body.upper=rain_optics::mix(1.f,body.upper,resolved);
                body.lower=rain_optics::mix(1.f,body.lower,resolved);
                const auto shape=rain_optics::footprint(body,ray,across,invR);
                float2 q=shape.local(-ap);
                q.y+=shape.shift;
                const float2 sweep=shape.local(-vp);
                float enter=1.f,leave=0.f;
                rain_optics::clipHalf(q,sweep,shape.topBottom.x,-1.f,enter,leave);
                rain_optics::clipHalf(q,sweep,shape.topBottom.y, 1.f,enter,leave);
                if(leave<=enter)return {};
                const float time=.5f*(enter+leave);
                const float2 offset=q+sweep*time;
                const float h=offset.y<0.f?shape.topBottom.x:shape.topBottom.y;
                const float rr=offset.x*offset.x+offset.y*offset.y/(h*h);
                if(rr>=1.f)return {};
                const auto point=offset.x*shape.across+offset.y*shape.down;
                const float dz=body.distance<false>(point,ray)/shape.invRadius;
                const float centerShift=body.centroid()*dot(body.axis,ray)/shape.invRadius;
                const float depth=za+time*(zb-za)+(dz-centerShift)*dot(c.front,ray);
                const float exposure=rain_optics::shutterMean(time*fraction,(leave-enter)*fraction);
                const float cover=gain*exposure*(leave-enter)*__saturatef((1.f-rr)*(.9f+radius/pixel));
                if(cover<.5f/255.f)return {};
                if(light.profiles || light.sky || light.scene || local) {
                    // The coarse table integrates a whole chord. Resolve
                    // oscillations per shutter sample for nearby lenses.
                    const float span=motion.phaseSpan*(leave-enter);
                    const float strength=resolved*__saturatef(4.f*horizontal)*rain::fade((1.f-span)*1.8f);
                    const auto lens=motion.distortion(time,az,strength);
                    float direct=0.f;
                    if(detail<1.f && light.profiles) {
                        // The table already integrates along the falling axis.
                        // Use the same transverse distortion at the chord center.
                        const auto key=light.source.key;
                        const auto optical=lens.sample(offset.x,0.f);
                        const auto uv=rain_optics::angles(key,ray,shape.across,shape.down);
                        const float cosAngle=dot(body.axis,ray);
                        const float aspect=sqrtf(ratio*ratio+(1.f-ratio*ratio)*cosAngle*cosAngle);
                        // Blend toward the footprint integral for narrow glints.
                        const float backlit=rain::fade((dot(key,ray)-.2f)*1.6f);
                        const float width=resolved*(1.f-.34f*backlit);
                        direct=optical.y*rain_optics::profile(light.profiles,uv,aspect,optical.x,width);
                    }
                    auto rgb=rain_optics::radiance(light,body,shape,ray,q,sweep,enter,leave,
                                                   direct,detail,radius/pixel,motion,az,strength,fraction,local);
                    if(local && detail<1.f) for(const auto& lamp:local->lamps) {
                        if(dot(lamp.energy,lamp.energy)==0.f)break;
                        const auto optical=lens.sample(offset.x,0.f);
                        const float cosAngle=dot(body.axis,ray);
                        const float aspect=sqrtf(ratio*ratio+(1.f-ratio*ratio)*cosAngle*cosAngle);
                        const auto uv=rain_optics::angles(lamp.direction,ray,shape.across,shape.down);
                        const float width=resolved/(1.f+lamp.radius*lamp.radius*6.f);
                        const float response=rain_optics::profile(shower.profiles,
                            uv,aspect,optical.x,width);
                        const float focus=motion.focus(time,ray,lamp.direction,lamp.radius,radius/pixel,leave-enter);
                        rgb+=lamp.energy*((1.f-detail)*response*optical.y*focus);
                    }
                    return {rgb,depth,cover};
                } else {
                    const float glint=(.65f+.70f*seed)*(.72f-.58f*dot(point,c.right));
                    return {make_float3(glint),depth,cover};
                }
            };
            Sample s{};
            if constexpr(std::is_void_v<Lens>) {
                s=analytic();
            } else {
                s=mesh->sample(ray,ap,vp,t,gain,fraction);
                if(mesh->blend<1.f) {
                    const auto a0=analytic();
                    const float wa=a0.alpha*(1.f-mesh->blend),wb=s.alpha*mesh->blend;
                    if(wa+wb<.5f/255.f)continue;
                    s={(a0.color*wa+s.color*wb)/(wa+wb),(a0.depth*wa+s.depth*wb)/(wa+wb),wa+wb};
                }
            }
            if(s.alpha<.5f/255.f)continue;
            if(light.profiles || light.sky || light.scene || local)
                publish(p,x,y,s.depth,LitDrop,weatherRGB(s.color),s.alpha);
            else
                publish(p,x,y,s.depth,Glint,__float2uint_rn(255.f*__saturatef(s.color.x)),s.alpha);
        }
    }
}
} // namespace zeno::water::rain_optics

namespace zeno::water {
using namespace snow;
namespace {
using namespace zeno_water_device;
using rain_optics::MaxExtent;
using rain_optics::streak;
constexpr int Radius=80; // rain cells, 16 metres
struct Receiver {
    const Surface* surface;
    float world[12],inv[6];
};
struct Receivers {
    Receiver first;
    const Receiver* many;
    unsigned count;
    WeatherMap mesh;
    __device__ const Receiver& operator[](unsigned i) const { return many?many[i]:first; }
};
struct Shower {
    Rain rain;
    rain_optics::Exposure optics;
    Receivers water;
    RainBatch* batch;
};
__device__ float2 restXZ(const Receiver& r,float x,float z) {
    return {x*r.inv[0]+z*r.inv[1]+r.inv[2],x*r.inv[3]+z*r.inv[4]+r.inv[5]};
}
__device__ bool contains(const Surface& s,float2 q) {
    if(s.shore.lakeDepth)return lakeContains(s.shore,q.x,q.y);
    if(s.ocean.radius>0.f)return planetContains(s,q.x,q.y);
    if(isOcean(s))return true;
    const float u=2.f*(q.x-s.center[0])/s.size[0],v=2.f*(q.y-s.center[2])/s.size[1];
    return (s.ellipse?u*u+v*v:fmaxf(u*u,v*v))<1.f;
}
__device__ float unit(unsigned id) {
    return float(rain::hash(id)>>8)*(1.f/16777216.f);
}
// Integrate a small lat-long map for curved lenses and the fill on
// subpixel streaks. The scene sky is sampled separately from the profile.
__global__ void filterSky(cudaTextureObject_t texture,float strength,float4* map) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    float4 sum=make_float4(0.f);
    for(int i=0;i<64;++i) {
        const float u=(x+((i&7)+.5f)/8.f)/LensWidth,v=(y+((i>>3)+.5f)/8.f)/LensHeight;
        sum+=tex2D<float4>(texture,u,v);
    }
    map[y*LensWidth+x]=sum*(strength/64.f);
}
__device__ float3 contact(const Projection& p,const Shower& shower,float x,float z) {
    float level;
    float2 slope;
    if(weatherSurface(shower.water.mesh,x-p.camera.eye.x,z-p.camera.eye.z,level,slope))
        return {x,level+p.camera.eye.y,z};
    float3 hit={x,p.ground,z};
    bool found=false;
    for(unsigned i=0;i<shower.water.count;++i) {
        const auto& r=shower.water[i];
        const auto q=restXZ(r,x,z);
        if(!contains(*r.surface,q))continue;
        const auto& s=*r.surface;
        const auto point=transformPoint(r.world,surfacePoint(s,q,s.ocean.radius>0.f?planetUpAt(s,q.x,q.y):float3{}));
        if(!found || point.y>hit.y)hit=point;
        found=true;
    }
    return hit;
}

template<bool Upcoming>
__device__ bool drop(const Projection& p,const Shower& shower,int ix,int iz,unsigned lane,Raindrop& f) {
    rain::Event e;
    if(!rain::event<Upcoming>(shower.rain,ix,iz,lane,e))return false;
    const float shutter=shower.optics.shutter;
    const float remaining=-e.age*shower.rain.cycleSeconds;
    const float t0=remaining+.5f*shutter;
    if(t0<=0.f)return false;
    const float x=Rain::cell*(ix+e.x),z=Rain::cell*(iz+e.z);
    const float dx=x-p.camera.eye.x,dz=z-p.camera.eye.z;
    const float distance2=dx*dx+dz*dz;
    if(distance2>=256.f)return false;
    const float speed=9.65f-10.3f*__expf(-.6f*e.diameter);
    // An instantaneous exposure sees the entire drop until contact.
    const float coverage=t0>=shutter?1.f:t0/shutter;
    const float w=e.weight*rain::fade((256.f-distance2)/156.f)*rain::fade((1.f+e.age)*5.f)*
                  coverage;
    // End the sweep at the displaced, published impact of this exact event.
    const float3 base=contact(p,shower,x,z)-p.camera.eye;
    const float drift=1.25f-.075f*e.diameter;
    const float3 velocity={-p.wind.x*drift,speed,-p.wind.y*drift};
    const auto a=base+t0*velocity;
    const float radius=e.diameter*.0005f;
    f={a,velocity,radius,w,unit(__float_as_uint(e.x)^__float_as_uint(e.z)),t0,shutter,shower.optics.opticalDistance};
    const auto b=f.end();
    const float za=dot(a,p.camera.front),zb=dot(b,p.camera.front);
    if(fminf(za,zb)<=.065f)return false;
    const auto start=dlssProject(p.camera,a,p.width,p.height),end=dlssProject(p.camera,b,p.width,p.height);
    const auto& c=p.camera;
    const float pixel=rain_optics::pixelFootprint(p,.5f*(za+zb));
    const float pad=MaxExtent*sqrtf(radius*radius+.64f*pixel*pixel)*c.focal_length*fmaxf(p.width/c.width,p.height/c.height)/
                    (fminf(za,zb)-MaxExtent*radius)*fmaxf(length(a)/za,length(b)/zb);
    return fmaxf(start.x,end.x)>=-pad && fminf(start.x,end.x)<=p.width+pad &&
           fmaxf(start.y,end.y)>=-pad && fminf(start.y,end.y)<=p.height+pad;
}
__device__ float3 fromLane(float3 a,int i) {
    return {__shfl_sync(~0u,a.x,i),__shfl_sync(~0u,a.y,i),__shfl_sync(~0u,a.z,i)};
}
template<bool Upcoming>
__device__ void renderDrops(const Projection& p,const Shower& shower,int ix,int iz,unsigned lane) {
    Raindrop f{};
    const bool visible=drop<Upcoming>(p,shower,ix,iz,lane,f);
    bool inlineWork=visible;
    if(visible) {
        auto& batch=*shower.batch;
        const auto i=atomicAdd(&batch.counts.count,1u);
        if(i<RainBatch::capacity) {
            f.weight*=p.strength;
            batch.drops[i]=f;
            inlineWork=false;
            const auto& c=p.camera;
            // Schedule by screen area. Defocus reduces detail, but the
            // coverage of a nearby drop can still span the whole frame.
            const auto mid=.5f*(f.start+f.end());
            const float pixel=rain_optics::pixelSize(p,dot(mid,c.front));
            if(f.radius>.65f*pixel) {
                batch.nearby[atomicAdd(&batch.counts.nearCount,1u)]=i;
                if(f.radius>8.f*pixel && length(mid)<shower.optics.opticalDistance) {
                    // Insert by projected radius, independent of which warp arrives first.
                    auto v=(static_cast<unsigned long long>(__float_as_uint(f.radius/pixel))<<32)|i;
                    for(auto& slot:batch.counts.largest) {
                        const auto previous=atomicMax(&slot,v);
                        if(!previous)break;
                        if(previous<v)v=previous;
                    }
                }
            }
        }
    }
    // A burst beyond the bounded lighting queue still gets sky illumination.
    for(unsigned mask=__ballot_sync(~0u,inlineWork);mask;mask&=mask-1) {
        const int i=__ffs(mask)-1;
        const float r=__shfl_sync(~0u,f.radius,i);
        const float id=__shfl_sync(~0u,f.seed,i),remaining=__shfl_sync(~0u,f.untilImpact,i);
        const auto motion=rain_optics::motion(2000.f*r,id,remaining,fminf(remaining,shower.optics.shutter));
        streak(p,fromLane(f.start,i),fromLane(f.end(),i),r,__shfl_sync(~0u,f.weight,i),id,motion,shower.optics,
               (threadIdx.y*blockDim.x+threadIdx.x)&31,32);
    }
}
// The same event that ended an airborne sweep ejects small beads from a
// solid receiver. Water already has its own impact and expanding wave.
__device__ bool meshImpact(const Projection& p,const Shower& shower,int ix,int iz,unsigned lane,
                           rain::Event& e,float3& hit,float2& slope) {
    if(!rain::event<false>(shower.rain,ix,iz,lane,e))return false;
    if(e.age*shower.rain.cycleSeconds>.26f || e.diameter<1.6f)return false;
    hit={Rain::cell*(ix+e.x)-p.camera.eye.x,0.f,Rain::cell*(iz+e.z)-p.camera.eye.z};
    if(!weatherSurface(shower.water.mesh,hit.x,hit.z,hit.y,slope))return false;
    const float z=dot(hit,p.camera.front);
    if(z<.14f || dot(hit,hit)>64.f || dot(slope,slope)>2.f)return false;
    const float pixel=rain_optics::pixelFootprint(p,z);
    if(e.diameter*.001f<.24f*pixel)return false;
    const auto screen=dlssProject(p.camera,hit,p.width,p.height);
    const float pad=.25f/pixel;
    return screen.x>=-pad && screen.x<=p.width+pad && screen.y>=-pad && screen.y<=p.height+pad;
}
__device__ void splash(const Projection& p,const Shower& shower,float3 hit,float2 slope,
                       float age,float diameter,float strength,float seed) {
    const float size=diameter*.001f;
    const auto n=normalize(make_float3(-slope.x,1.f,-slope.y));
    const auto axis=normalize(make_float3(1.f,slope.x,0.f));
    const float shutter=shower.optics.shutter;
    const float energy=rain::fade((diameter-1.6f)*.42f);
    #pragma unroll 1
    for(unsigned j=0;j<5;++j) {
        const auto key=__float_as_uint(seed)+j*13u;
        const float angle=6.28318531f*seed+j*2.4f;
        const auto side=cosf(angle)*axis+sinf(angle)*cross(n,axis);
        // The rim throws mostly low beads and a few higher jets. Reduce
        // the normal impulse on an incline so the lifetime stays bounded.
        const float toss=unit(key);
        const float speed=(.48f+.74f*toss*toss)*(.6f+.4f*energy);
        const auto v=n*(n.y*speed)+side*(.24f+.48f*unit(key+1));
        const float life=speed/4.905f;
        const float a=fmaxf(0.f,age-.5f*shutter),b=fminf(life,age+.5f*shutter);
        if(age>=life || b<a)continue;
        auto point=[&](float t){return hit+v*t-make_float3(0.f,4.905f*t*t,0.f);};
        const auto start=point(a),end=point(b);
        if(fminf(dot(start,p.camera.front),dot(end,p.camera.front))<.075f)continue;
        const float r=size*(.14f+.117f*unit(key+2));
        const float weight=strength*energy*rain::fade((64.f-dot(hit,hit))*.035f)*rain::fade((life-age)*48.f);
        const auto m=rain_optics::motion(2000.f*r,seed,life-a,b-a);
        streak(p,start,end,r,weight,seed,m,shower.optics,(threadIdx.y*blockDim.x+threadIdx.x)&31,32);
    }
}
__global__ void projectRain(Projection p,Shower shower) {
    const int ix=__float2int_rd(p.camera.eye.x/Rain::cell)+int(blockIdx.x*blockDim.x+threadIdx.x)-Radius;
    const int iz=__float2int_rd(p.camera.eye.z/Rain::cell)+int(blockIdx.y*blockDim.y+threadIdx.y)-Radius;
    for(unsigned lane=0;lane<shower.rain.density;++lane) {
        renderDrops<true>(p,shower,ix,iz,lane);
        if(shower.optics.shutter>0.f)renderDrops<false>(p,shower,ix,iz,lane);
        if(!shower.water.mesh.heights)continue;
        rain::Event e{};
        float3 hit{};
        float2 slope{};
        const bool visible=meshImpact(p,shower,ix,iz,lane,e,hit,slope);
        const float seed=unit(__float_as_uint(e.x)^__float_as_uint(e.z));
        // As for nearby drops, let the warp share the covered pixels.
        for(unsigned mask=__ballot_sync(~0u,visible);mask;mask&=mask-1) {
            const int i=__ffs(mask)-1;
            splash(p,shower,fromLane(hit,i),{__shfl_sync(~0u,slope.x,i),__shfl_sync(~0u,slope.y,i)},
                   __shfl_sync(~0u,e.age,i)*shower.rain.cycleSeconds,__shfl_sync(~0u,e.diameter,i),
                   __shfl_sync(~0u,e.weight,i),__shfl_sync(~0u,seed,i));
        }
    }
}

// Unresolved drops use one warp each. Divide the near list over all
// remaining warps so a frame-filling exposure never stalls a single warp.
template<bool Near>
__global__ void illuminate(Projection p,const RainWorkspace* w) {
    const auto& batch=w->batch;
    const unsigned count=Near?batch.counts.nearCount:min(batch.counts.count,RainBatch::capacity);
    if(!count)return;
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    // The largest lenses already get a dedicated grid. Limit duplicate
    // setup for sparse views while sharing long streaks in dense rain.
    const unsigned warps=Near?min(gridDim.x*blockDim.x/32,128u*count):gridDim.x*blockDim.x/32;
    if(warp>=warps)return;
    for(unsigned index=Near?warp%count:warp;index<count;index+=warps) {
        const unsigned i=Near?batch.nearby[index]:index;
        const auto& f=batch.drops[i];
        if(f.weight<=0.f)continue;
        const float pixel=rain_optics::pixelSize(p,.5f*dot(f.start+f.end(),p.camera.front));
        if(!Near && f.radius>.65f*pixel)continue;
        // The largest drops are handled separately. A close lens may
        // cover more pixels than all the other nearby drops together.
        bool large=false;
        if(Near && f.radius>8.f*pixel) {
            for(unsigned k=0;k<RainBatch::probes;++k) {
                const auto slot=batch.counts.largest[k];
                if(slot && unsigned(slot)==i){large=true;break;}
            }
        }
        if(large)continue;
        const auto& lighting=batch.lighting[i];
        const auto shower=rain_optics::exposureFor(*w,f,lighting);
        const auto motion=rain_optics::motion(2000.f*f.radius,f.seed,f.untilImpact,f.duration());
        const unsigned first=(Near?32*(warp/count):0)+(threadIdx.x&31);
        const unsigned lanes=Near?32*(1+(warps-1-warp%count)/count):32;
        const auto energy=lighting.lamps[0].energy;
        streak(p,f.start,f.end(),f.radius,f.weight,f.seed,motion,shower,first,lanes,
               dot(energy,energy)>0.f?&lighting:nullptr);
    }
}

// Integrate the actual motion mesh along the shutter path. Sampling the
// small lens images is cheaper than re-tracing several glass paths per
// output pixel and lets us integrate the boundary without discrete stripes.
struct MovingLens {
    rain_optics::LensTile tile;
    const Raindrop& drop;
    float blend;
    float3 front;

    __device__ float4 read(unsigned i,float& depth) const {
        const auto q=tile.texels[i];
        depth=__half2float(__ushort_as_half(q.w));
        return {__half2float(__ushort_as_half(q.x)),__half2float(__ushort_as_half(q.y)),
                __half2float(__ushort_as_half(q.z)),q.w?1.f:0.f};
    }
    __device__ float4 filter(float2 xy,unsigned k,float& depth) const {
        const unsigned x=unsigned(xy.x),y=unsigned(xy.y);
        const unsigned i=(k*tile.side+y)*tile.side+x;
        float a,b,c,d;
        const auto v00=read(i,a),v10=read(i+1,b);
        const auto v01=read(i+tile.side,c),v11=read(i+tile.side+1,d);
        const float u=xy.x-x,v=xy.y-y;
        using rain_optics::mix;
        depth=mix(mix(a,b,u),mix(c,d,u),v);
        return lerp(lerp(v00,v10,u),lerp(v01,v11,u),v);
    }
    __device__ rain_optics::Sample sample(float3 ray,float3 ap,float3 vp,float closest,
                                         float gain,float fraction) const {
        const float speed=length(vp)/drop.radius;
        const float reach=MaxExtent/fmaxf(speed,1.e-8f);
        const float begin=fmaxf(0.f,closest-reach),end=fminf(1.f,closest+reach);
        const float scale=tile.side/(2.f*MaxExtent*drop.radius);
        const float2 q=make_float2(.5f*(tile.side-1))-scale*make_float2(dot(tile.x,ap),dot(tile.y,ap));
        const float2 delta=-scale*make_float2(dot(tile.x,vp),dot(tile.y,vp));
        // Integrate in atlas texels, including the bright rim of small lenses.
        const float distance=length(delta);
        const int count=drop.shutter==0.f?1:clamp(int(ceilf((end-begin)*distance)),2,96);
        // Alternate cross-track subpixel positions to integrate the thin
        // rim of a moving lens without adding a second set of atlas reads.
        const float width=rain::fade((count-3.f)/8.f)*tile.side/(2.f*MaxExtent*tile.pixels);
        const float2 across=make_float2(delta.y,-delta.x)*(.30f*width/fmaxf(distance,1.e-6f));
        const float step=(end-begin)/count;
        float4 sum{};
        float depth=0.f;
        for(int j=0;j<count;++j) {
            const float t=begin+(j+.5f)*step;
            const auto xy=q+t*delta+((j&1)?across:-across);
            if(xy.x<0.f || xy.y<0.f || xy.x>=tile.side-1 || xy.y>=tile.side-1)continue;
            const float phase=t*(tile.phases-1);
            const unsigned k=unsigned(phase);
            float z;
            auto value=filter(xy,k,z);
            if(k+1<tile.phases) {
                float z1;
                const auto other=filter(xy,k+1,z1);
                value=lerp(value,other,phase-k);
                z=rain_optics::mix(z,z1,phase-k);
            }
            const float w=rain_optics::shutterMean(t*fraction,step*fraction);
            sum+=value*w;
            depth+=w*(value.w*dot(lerp(drop.start,drop.end(),t),ray)+(z-2.f*value.w)*drop.radius);
        }
        if(sum.w==0.f)return {};
        return {make_float3(sum)/sum.w,depth*dot(ray,front)/sum.w,gain*sum.w*step};
    }
};
// Give each probe its own block grid. Both analytic and triangle
// exposures benefit from distributing the work of a large image.
__global__ void exposeLenses(Projection p,const RainWorkspace* w,const rain_optics::RainWork* work) {
    const unsigned k=blockIdx.y;
    const auto slot=w->batch.counts.largest[k];
    if(!slot)return;
    const unsigned i=unsigned(slot);
    const auto& f=w->batch.drops[i];
    if(f.weight<=0.f)return;
    const auto& lighting=w->batch.lighting[i];
    const auto e=rain_optics::lensExposure(*w,f,lighting,k,__uint_as_float(unsigned(slot>>32)));
    const auto m=rain_optics::motion(2000.f*f.radius,f.seed,f.untilImpact,f.duration());
    const auto energy=lighting.lamps[0].energy;
    const auto* local=dot(energy,energy)>0.f?&lighting:nullptr;
    const unsigned first=blockIdx.x*blockDim.x+threadIdx.x,lanes=gridDim.x*blockDim.x;
    if(work && work->tiles[k].blend>0.f) {
        const auto& tile=work->tiles[k];
        const MovingLens lens{tile,f,tile.blend,p.camera.front};
        streak(p,f.start,f.end(),f.radius,f.weight,f.seed,m,e,first,lanes,local,&lens);
    } else {
        streak(p,f.start,f.end(),f.radius,f.weight,f.seed,m,e,first,lanes,local);
    }
}

#include "WaterSnow.cuh"

void check(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(std::string("Precipitation: ")+cudaGetErrorString(status));
}
} // namespace
zeno_water_device::RainBatch* PrecipitationRuntime::rainBatch() const {
    return rainWorkspace?&rainWorkspace->batch:nullptr;
}
void PrecipitationRuntime::shadeRain(const CameraInfo& camera,unsigned width,unsigned height,cudaStream_t stream) const {
    Projection p{camera,{},1.f,0.f,width,height,layer};
    static_assert(RainBatch::width==LensWidth && RainBatch::height==LensHeight);
    if(rainMesh)rainMesh->trace(p,rainWorkspace,stream);
    const auto* work=rainMesh?rainMesh->params.as<rain_optics::RainWork>():nullptr;
    illuminate<false><<<1536,128,0,stream>>>(p,rainWorkspace);
    illuminate<true><<<1536,128,0,stream>>>(p,rainWorkspace);
    exposeLenses<<<dim3(512,RainBatch::probes),128,0,stream>>>(p,rainWorkspace,work);
    check(cudaGetLastError());
}
void projectWeather(const Precipitation& f,const std::vector<WeatherReceiver>& receivers,const CameraInfo& camera,
                    const WeatherLight& lighting,unsigned width,unsigned height,Pixel* layer,unsigned char*& flakes,
                    OptixDeviceContext context,std::shared_ptr<SnowMesh>* meshes,RainWorkspace*& work,
                    std::shared_ptr<RainMesh>& mesh,bool first,WeatherMap map,const TraceSnowShadows& traceSnow) {
    Projection p{camera,{f.wind[0],f.wind[1]},f.visibility,f.groundHeight,width,height,layer};
    Receivers water{};
    water.mesh=map;
    water.count=unsigned(receivers.size());
    Receiver* many=nullptr;
    std::vector<Receiver> host;
    if(water.count>1)host.resize(water.count);
    for(unsigned i=0;i<water.count;++i) {
        const auto& src=receivers[i];
        auto& dst=water.count>1?host[i]:water.first;
        dst.surface=src.surface;
        std::memcpy(dst.world,src.world.data(),sizeof(dst.world));
        std::memcpy(dst.inv,src.inverse,sizeof(dst.inv));
    }
    if(water.count>1) {
        const auto bytes=host.size()*sizeof(Receiver);
        check(cudaMallocAsync(reinterpret_cast<void**>(&many),bytes,0));
        check(cudaMemcpyAsync(many,host.data(),bytes,cudaMemcpyHostToDevice,0));
        water.many=many;
    }
    float4* sky=nullptr;
    if(lighting.sky) {
        check(cudaMallocAsync(reinterpret_cast<void**>(&sky),(LensWidth*LensHeight+1)*sizeof(float4),0));
        filterSky<<<dim3(LensWidth/16,LensHeight/8),dim3(16,8)>>>(lighting.sky,lighting.strength,sky);
    }
    if(sky)snowFill<<<1,32>>>(sky,f.snow || lighting.keyFromSky ? 6.f*lighting.ambient : 1.e20f);
    if(f.snow) {
        if(!flakes) {
            check(cudaMallocAsync(reinterpret_cast<void**>(&flakes),FlakeStride*Variants+sizeof(CloseSnow),0));
            bakeSnow<<<dim3(FlakeSize/16,FlakeSize/16,Variants),dim3(16,16)>>>(flakes);
            check(cudaGetLastError());
        }
        auto* close=reinterpret_cast<CloseSnow*>(flakes+FlakeStride*Variants);
        check(cudaMemsetAsync(close,0,offsetof(CloseSnow,flakes)));
        const IceLight ice{lighting,sky};
        // Only a macro shot can resolve side walls. Reject fields whose
        // largest possible flake at the near cutoff is still too small.
        const float pixels=f.diameter*.00144f*height*camera.focal_length/(NearFocus*camera.height);
        const bool solid=context && meshes && ice.active() && pixels>=SolidPixels;
        projectSnow(p,f,flakes,water,ice,close,solid,traceSnow);
        if(solid) {
            if(!*meshes) {
                auto cache=std::make_shared<SnowMesh>();
                cache->init(context,flakes);
                *meshes=std::move(cache);
            }
            (*meshes)->trace({p,ice,flakes,close});
        }
    } else {
        const bool direct=dot(lighting.key,lighting.key)>0.f;
        if(!work) {
            namespace ro=rain_optics;
            RainWorkspace* fresh=nullptr;
            check(cudaMallocAsync(reinterpret_cast<void**>(&fresh),sizeof(RainWorkspace),0));
            ro::bake<<<dim3(ro::Width,ro::Shapes),128>>>(fresh->profiles);
            ro::reduceWidth<<<(ro::Shapes*ro::Arc*ro::Side+127)/128,128>>>(fresh->profiles);
            const auto status=cudaGetLastError();
            if(status!=cudaSuccess){cudaFreeAsync(fresh,0);check(status);}
            work=fresh;
        }
        // Bound by the largest possible event at the near cutoff. No
        // readback or per-frame GAS update is needed to select the lens.
        const float maxRadius=f.diameter*.000675f;
        const float pixels=maxRadius*height*camera.focal_length/(.065f*camera.height);
        if(!mesh && context && pixels>rain_optics::MeshRadius && f.opticalDistance>.065f) {
            auto lens=std::make_shared<RainMesh>();
            lens->init(context);
            mesh=std::move(lens);
        }
        if(first) {
            check(cudaMemsetAsync(&work->batch.counts,0,sizeof(work->batch.counts)));
            check(cudaMemcpyAsync(&work->source,&lighting,sizeof(lighting),cudaMemcpyHostToDevice,0));
            if(sky)check(cudaMemcpyAsync(work->sky,sky,sizeof(work->sky),cudaMemcpyDeviceToDevice,0));
        }
        auto* rainProfiles=work->profiles;
        Shower shower{f.rainField(),{f.shutter,f.opticalDistance,
                      {lighting,sky,direct?rainProfiles:nullptr},rainProfiles},water,&work->batch};
        projectRain<<<dim3(2*Radius/16,2*Radius/8),dim3(16,8)>>>(p,shower);
    }
    if(sky)check(cudaFreeAsync(sky,0));
    if(many)check(cudaFreeAsync(many,0));
    check(cudaGetLastError());
}
} // namespace zeno::water
