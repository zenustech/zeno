#pragma once
#include "SnowIce.cuh"
#include "RainBatch.h"

namespace zeno::water::rain_optics {
using namespace zeno_water_device;

// Width across a streak, polar/equatorial axis ratio, then two angles
// describing the incident direction in the streak's reference frame.
// The last width stores a footprint integral for subpixel rain.
constexpr int Width=32, Shapes=17, Side=48, Arc=32, Row=Width+1;
constexpr int Entries=Row*Shapes*Side*Arc;
constexpr float Pi=3.14159265359f;
constexpr float WaterIOR=1.333f;

struct Paths {
    float3 reflected,transmitted,secondary;
    float reflection,transmission,internal;
};
__device__ float fresnel(float a,float b) {
    const float s=(a-WaterIOR*b)/(a+WaterIOR*b);
    const float p=(WaterIOR*a-b)/(WaterIOR*a+b);
    return .5f*(s*s+p*p);
}
// Two half ellipsoids meet at a common equator with identical normals.
// Coordinates are in equatorial radii. Select the second quadratic only
// if a ray crosses the equator before leaving the first half.
struct Body {
    float3 axis;
    float upper,lower;
    // The two half volumes are proportional to their heights and each
    // centroid lies at 3/8 of its height. Keep the mass on the event path.
    __device__ float centroid() const {return .375f*(lower-upper);}
    __device__ float coefficient(float y) const {
        const float h=y<0.f?upper:lower;
        return 1.f/(h*h)-1.f;
    }
    __device__ float3 normal(float3 q) const {
        const float y=dot(q,axis);
        return normalize(q+axis*(coefficient(y)*y));
    }
    template<bool Exit>
    __device__ float distance(float3 origin,float3 ray) const {
        const float y=dot(origin,axis),dy=dot(ray,axis);
        const float aa=dot(origin,ray),bb=dot(origin,origin)-1.f;
        float k=coefficient(y),s=0.f;
        #pragma unroll
        for(int i=0;i<2;++i) {
            const float a=1.f+k*dy*dy,b=aa+k*y*dy;
            const float root=sqrtf(fmaxf(0.f,b*b-a*(bb+k*y*y)));
            s=((Exit?root:-root)-b)/a;
            const float next=coefficient(y+s*dy);
            if(k==next)break;
            k=next;
        }
        return s;
    }
    __device__ float3 nextFace(float3& origin,float3 dir) const {
        origin+=dir*distance<true>(origin,dir);
        return normal(origin);
    }
};
__device__ float3 exitRay(float3 d,float3 n,float& weight) {
    const float c=__saturatef(dot(d,n));
    const float k=1.f-WaterIOR*WaterIOR*(1.f-c*c);
    if(k<=0.f){weight=0.f;return make_float3(0.f);}
    const float ct=sqrtf(k);
    weight=1.f-fresnel(ct,c);
    return WaterIOR*d+(ct-WaterIOR*c)*n;
}
__device__ Paths paths(float3 point,float3 ray,const Body& body) {
    const auto normal=body.normal(point);
    const float c=__saturatef(-dot(normal,ray));
    const float ct=sqrtf(1.f-(1.f-c*c)/(WaterIOR*WaterIOR));
    Paths r;
    r.reflected=ray+2.f*c*normal;
    r.reflection=fresnel(c,ct);
    float3 dir=(ray+(c-WaterIOR*ct)*normal)/WaterIOR;
    const auto back=body.nextFace(point,dir);
    float through;
    r.transmitted=exitRay(dir,back,through);
    r.transmission=(1.f-r.reflection)*through;
    dir-=2.f*dot(dir,back)*back;
    const auto other=body.nextFace(point,dir);
    float escape;
    r.secondary=exitRay(dir,other,escape);
    r.internal=(1.f-r.reflection)*(1.f-through)*escape;
    return r;
}
// The remaining internal path has no known exit direction. Use the
// angular mean of each source so it cannot amplify the first glint.
__device__ float residual(const Paths& r) {
    return fmaxf(0.f,1.f-r.transmission-r.reflection-r.internal);
}
constexpr float InvSolidAngle=.25f/Pi;
__device__ float lobe(float3 d,float3 l,float k) {
    return (.159154943f*k)*__expf(k*fminf(0.f,dot(d,l)-1.f));
}
__device__ float response(const Paths& r,float3 l,float kt,float kr) {
    return r.reflection*lobe(r.reflected,l,kr)+r.transmission*lobe(r.transmitted,l,kt)+
           r.internal*lobe(r.secondary,l,kr)+residual(r)*InvSolidAngle;
}
#ifndef ZENO_RAIN_TRACE
// Integrate a unit source over the chord swept past the camera ray.
// No camera, frame, HDR map or light intensity is baked into this table.
__global__ void bake(float* table) {
    constexpr int Samples=32;
    __shared__ Paths rays[Samples];
    const int lane=threadIdx.x;
    const int u=blockIdx.x,shape=blockIdx.y;
    if(lane<Samples) {
        const float x=(2.f*u+1.f)/Width-1.f;
        const float y=((2.f*lane+1.f)/Samples-1.f)*sqrtf(1.f-x*x);
        const float z=-sqrtf(fmaxf(0.f,1.f-x*x-y*y));
        const float ratio=.5f+.8f*shape/(Shapes-1);
        rays[lane]=paths({x,y*ratio,z},{0,0,1},{{0,1,0},ratio,ratio});
    }
    __syncthreads();
    for(int i=lane;i<Side*Arc;i+=blockDim.x) {
        const float az=(float(i%Side)/(Side-1)-.5f)*Pi;
        const float el=float(i/Side)*Pi/(Arc-1);
        const float3 light={sinf(az),sinf(el)*cosf(az),cosf(el)*cosf(az)};
        float value=0.f;
        for(int j=0;j<Samples;++j)value+=response(rays[j],light,90.f,90.f);
        table[(i*Shapes+shape)*Row+u]=value/Samples;
    }
}
__global__ void reduceWidth(float* table) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=Shapes*Arc*Side)return;
    float sum=0.f,total=0.f;
    for(int u=0;u<Width;++u) {
        const float x=(2.f*u+1.f)/Width-1.f;
        const float w=sqrtf(1.f-x*x);
        sum+=w*table[i*Row+u];
        total+=w;
    }
    table[i*Row+Width]=sum/total;
}

#endif

struct Light {
    WeatherLight source;
    const float4* sky;
    const float* profiles;
    const float4* scene=nullptr;
    float blend=0.f;
};
struct Angles {
    int index;
    float x,y;
};
__device__ Angles angles(float3 key,float3 ray,float3 across,float3 down) {
    const float x=(.5f+asinf(clamp(dot(across,key),-1.f,1.f))/Pi)*(Side-1);
    const float y=atan2f(fabsf(dot(down,key)),dot(ray,key))*((Arc-1)/Pi);
    const int a=min(Side-2,max(0,int(x))),b=min(Arc-2,max(0,int(y)));
    return {a+Side*b,x-a,y-b};
}
__device__ float mix(float a,float b,float t) {return a+(b-a)*t;}
__device__ float lookup(const float* t,float shape,float across,float width) {
    const int i=min(Shapes-2,int(shape)),j=min(Width-2,int(across));
    const float* a=t+Row*i;
    const float delta=across-j;
    const float coarse=mix(a[Width],a[Width+Row],shape-i);
    if(width==0.f)return coarse;
    const float fine=mix(mix(a[j],a[j+1],delta),mix(a[j+Row],a[j+Row+1],delta),shape-i);
    return mix(coarse,fine,width);
}
__device__ float profile(const float* t,Angles uv,float ratio,float offset,float resolved) {
    constexpr int stride=Shapes*Row;
    const float s=__saturatef((ratio-.5f)*1.25f)*(Shapes-1);
    const float x=clamp((offset+1.f)*(.5f*Width)-.5f,0.f,float(Width-1));
    t+=uv.index*stride;
    return mix(mix(lookup(t,s,x,resolved),lookup(t+stride,s,x,resolved),uv.x),
                mix(lookup(t+Side*stride,s,x,resolved),lookup(t+(Side+1)*stride,s,x,resolved),uv.x),uv.y);
}
// Approximate a changing lens in the drop's cross section. Pin both
// edges, so the highlight can move without moving the drop or the impact.
struct Distortion {
    float shift,shear;
    __device__ float2 sample(float x,float y) const {
        const float edge=fmaxf(0.f,1.f-x*x-y*y);
        const float slope=shift+shear*x;
        // The derivative keeps the integrated direct light stable when
        // the highlight narrows or widens. Limits below keep it positive.
        return {x-edge*slope,1.f+2.f*x*slope-edge*shear};
    }
};
struct Motion {
    float phase,phaseSpan,amplitude,mean,skew,azimuth,duration;
    // Approximate angular focusing from unresolved capillary waves. Each
    // wrapped lobe has unit mean over a cycle. Only concentrated light
    // sources get this response, never the ambient or the scene image.
    __device__ float focus(float t,float3 view,float3 light,float radius,float pixels,float dt) const {
        const float horizontal=__saturatef(16.f*(1.f-light.y*light.y)*(1.f-view.y*view.y));
        const float strength=rain::fade((pixels-.14f)*1.75f)*__saturatef(amplitude*8.f)*horizontal;
        if(strength==0.f)return 1.f;
        const float a=phase+phaseSpan*t;
        const float turn=azimuth+atan2f(light.x*view.z-light.z*view.x,
                                       light.x*view.x+light.z*view.z);
        const float spread=radius*radius+.083333f*dt*dt*phaseSpan*phaseSpan;
        const float u=.79f*strength/(1.f+18.f*spread);
        const float v=.72f*strength/(1.f+32.f*spread);
        const float p=__cosf(5.477226f*a+6.f*turn);
        const float q=__cosf(8.366600f*a-8.f*turn);
        return .65f*(1.f-u*u)/(1.f+u*u-2.f*u*p)+.35f*(1.f-v*v)/(1.f+v*v-2.f*v*q);
    }
    __device__ Distortion distortion(float t,float az,float strength) const {
        // Higher surface modes at the 6th and 8th Rayleigh frequencies,
        // relative to the quadrupole. Amplitudes are an optical fit.
        const float a=phase+t*phaseSpan;
        const float f=__sinf(5.477226f*a+6.f*(az+azimuth));
        const float g=__sinf(8.366600f*a-8.f*(az+azimuth));
        const float scale=amplitude*strength;
        const float shift=scale*(1.7f*f+1.25f*g);
        const float shear=scale*(2.2f*f-1.7f*g);
        // Bound the slope of the warp at both edges. The direct-light
        // integral uses its Jacobian and must remain positive.
        const float limit=.47f/fmaxf(.47f,fabsf(shift)+fabsf(shear));
        return {limit*shift,limit*shear};
    }
    __device__ Body shape(float t,float resolve) const {
        // The phase is tied to the event, including a partial shutter at impact.
        const float a=phase+t*phaseSpan;
        const float height=fmaxf(.48f,mean+amplitude*(sinf(a)+.20f*sinf(2.f*a+azimuth)));
        const float tilt=resolve*amplitude*(1.3f*sinf(a+azimuth)+.45f);
        const float3 axis=normalize(make_float3(tilt*cosf(azimuth),-1.f,tilt*sinf(azimuth)));
        const float asymmetry=skew*(1.f+.28f*cosf(a));
        return {axis,height+asymmetry,height-asymmetry};
    }
};
__device__ Motion motion(float diameter,float seed,float untilImpact,float duration) {
    // Rayleigh's quadrupole frequency for water, diameter in millimetres.
    const float omega=2.f*Pi*342.f*rsqrtf(diameter*diameter*diameter);
    const float size=__saturatef((diameter-.8f)/4.6f);
    const float strength=rain::fade((diameter-.65f)/2.8f);
    return {2.f*Pi*seed-omega*untilImpact,omega*duration,(.090f+.084f*seed)*strength,
            1.f-.36f*size,.196f*size,2.f*Pi*(seed*7.13f),duration};
}
__device__ float3 skyMean(const Light& light) {
    return light.sky?make_float3(light.sky[snow::LensWidth*snow::LensHeight]):make_float3(0.f);
}
__device__ float3 environment(const Light& light,float3 d,float3* fill=nullptr) {
    auto col=light.sky?snow::lensSky(light.source,light.sky,d):make_float3(0.f);
    if(light.source.keyFromSky)col=clamp(col,0.f,6.f*light.source.ambient);
    if(light.scene) {
        // Probes are in world space. Alpha holds geometry coverage, so
        // misses retain the filtered sky without a second sun highlight.
        WeatherLight identity{};
        identity.rotation[0].x=identity.rotation[1].y=identity.rotation[2].z=1.f;
        auto v=snow::lensSample(identity,light.scene,d);
        col+=(make_float3(v)-v.w*col)*light.blend;
        // Keep the same scene coverage for the unresolved background.
        if(fill)*fill+=(make_float3(v)-v.w*(*fill))*light.blend;
    }
    return col;
}
// Orthographic silhouette at a given camera ray. Both halves share a
// horizontal radius. Their projected heights include the viewing angle.
struct Footprint {
    float3 across,down;
    float2 topBottom;
    float invRadius,shift;
    __device__ float2 local(float3 v) const {
        return make_float2(dot(v,across),dot(v,down))*invRadius;
    }
};
__device__ Footprint footprint(const Body& body,float3 ray,float3 fallback,float invR) {
    const auto side=cross(body.axis,ray);
    const float h2=__saturatef(dot(side,side));
    const auto across=h2>1.e-10f?side*rsqrtf(h2):fallback;
    const float ratio=.5f*(body.upper+body.lower);
    // Volume = 4 pi / 3 * equatorialRadius^3 * ratio.
    const float shift=body.centroid()*sqrtf(h2);
    return {across,cross(ray,across),
        make_float2(sqrtf(1.f+h2*(body.upper*body.upper-1.f)),sqrtf(1.f+h2*(body.lower*body.lower-1.f))),
        invR*cbrtf(ratio),shift};
}
__device__ void clipHalf(float2 q,float2 v,float height,float sign,float& enter,float& leave) {
    const float y=q.y*sign,dy=v.y*sign;
    float lo=0.f,hi=1.f;
    if(dy>0.f)lo=fmaxf(lo,-y/dy);
    else if(dy<0.f)hi=fminf(hi,-y/dy);
    else if(y<0.f)return;
    if(hi<=lo)return;
    q.y/=height;v.y/=height;
    const float vv=dot(v,v);
    if(vv>1.e-12f) {
        const float t=-dot(q,v)/vv;
        const float2 d=q+t*v;
        const float delta=1.f-dot(d,d);
        if(delta<=0.f)return;
        const float span=sqrtf(delta/vv);
        lo=fmaxf(lo,t-span);
        hi=fminf(hi,t+span);
    } else if(dot(q,q)>=1.f)return;
    if(hi>lo){enter=fminf(enter,lo);leave=fmaxf(leave,hi);}
}
// Mean of the unit-integral shutter 6s(1-s) over the visible interval.
// s is measured in the original shutter, even if the drop lands early.
__device__ float shutterMean(float mid,float span) {
    return fmaxf(0.f,6.f*mid*(1.f-mid)-.5f*span*span);
}
__device__ float3 radiance(const Light& light,const Body& body,const Footprint& shape,
                            float3 ray,float2 q,float2 v,float enter,float leave,
                            float direct,float detail,float pixels,const Motion& motion,float az,float strength,float fraction,
                            const RainLighting* local) {
    const auto fill=skyMean(light);
    // Filter the angular response over the time this ray intersects the
    // drop. A narrow streak can still resolve glints along its length.
    const float mid=.5f*(enter+leave);
    const float focus=light.profiles?motion.focus(mid,ray,light.source.key,light.source.radius,pixels,leave-enter):1.f;
    const auto irradiance=light.source.irradiance*focus;
    const auto coarse=fill+irradiance*direct;
    if(detail==0.f)return coarse;
    const float sweep=length(v);
    const float broad=rain::fade((sweep*(leave-enter)-.44f)/1.35f);
    const float blur=light.source.radius;
    const float variance=.0012f+.0035f*broad+.13f/(pixels*pixels)+blur*blur;
    const float sigma=.021f*rain::fade(sweep*.4f)+.45f*rsqrtf(pixels*pixels+.64f);
    float3 sky=make_float3(0.f);
    float glint=0.f,weight=0.f;
    const int samples=motion.duration==0.f?1:(broad>.3f && pixels>4.f?10:6);
    const float span=(leave-enter)*fraction/samples;
    #pragma unroll 1
    for(int i=0;i<samples;++i) {
        const float t=mix(enter,leave,(i+.5f)/samples);
        const float exposure=shutterMean(t*fraction,span);
        weight+=exposure;
        float2 uv=q+t*v;
        const float height=uv.y<0.f?shape.topBottom.x:shape.topBottom.y;
        const auto optical=motion.distortion(t,az,strength).sample(uv.x,uv.y/height);
        uv.x=optical.x;
        float3 point=uv.x*shape.across+uv.y*shape.down;
        point+=ray*body.distance<false>(point,ray);
        const auto r=paths(point,ray,body);
        if(light.sky || light.scene) {
            auto ambient=fill;
            const auto mirror=environment(light,r.reflected,&ambient);
            sky+=exposure*r.reflection*mirror;
            if(r.transmission>0.f)sky+=exposure*r.transmission*environment(light,r.transmitted);
            const auto secondary=r.internal>.005f?environment(light,r.secondary):ambient;
            sky+=exposure*(r.internal*secondary+residual(r)*ambient);
        }
        if(light.profiles || local) {
            // The pixel subtends a larger range of normals at the limb.
            // Reflection magnifies that spread more than transmission.
            const float c2=fmaxf(.008f,1.f-dot(uv,uv));
            const float kt=c2/(variance*c2+sigma*sigma);
            const float kr=kt*(.07f+.45f*c2);
            if(light.profiles) {
                glint+=optical.y*exposure*response(r,light.source.key,kt,kr);
            }
            // Resolved droplets follow the actual reflected and refracted
            // directions instead of stretching a point highlight into a line.
            if(local) for(const auto& lamp:local->lamps) {
                if(dot(lamp.energy,lamp.energy)==0.f)break;
                const float a2=lamp.radius*lamp.radius;
                const float k=c2/((variance-blur*blur+a2)*c2+sigma*sigma);
                const float m=k*(.07f+.45f*c2);
                const auto dir=lamp.direction;
                const float gain=motion.focus(t,ray,dir,lamp.radius,pixels,(leave-enter)/samples);
                sky+=lamp.energy*(gain*optical.y*exposure*response(r,dir,k,m));
            }
        }
    }
    const auto color=(sky+irradiance*glint)/fmaxf(weight,1.e-8f);
    return lerp(coarse,color,detail);
}
} // namespace zeno::water::rain_optics
