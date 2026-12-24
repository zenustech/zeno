#pragma once
#include "WaterScene.h"
#include "../../zenovis/xinxinoptix/RenderCamera.h"
#include <sutil/vec_math.h>
#include <cuda_fp16.h>

namespace zeno::water {
namespace snow {
using namespace zeno_water_device;
using Pixel=unsigned long long;
struct Projection {
    CameraInfo camera;
    float2 wind;
    float strength,ground;
    unsigned width,height;
    Pixel* layer;
};
__device__ Pixel weatherRecord(float depth,WeatherKind kind,unsigned data,float weight) {
    unsigned alpha=__float2uint_rn(255.f*__saturatef(weight));
    if(!alpha)return ~0ull;
    const Pixel z=__half_as_ushort(__float2half_rn(depth));
    return (z<<48)|(Pixel(kind)<<40)|(Pixel(data)<<8)|alpha;
}
__device__ void publish(const Projection& p,int x,int y,float depth,WeatherKind kind,unsigned data,float weight) {
    const Pixel value=weatherRecord(depth,kind,data,weight);
    if(value!=~0ull)atomicMin(p.layer+y*p.width+x,value);
}

// A faint shutter fringe must not punch holes in an overlapping crystal.
// Within a narrow depth bin rank by coverage, then by the original record.
// Keep the exact half depth for scene occlusion and use a total order so
// the result does not depend on which warp arrives first.
__device__ bool preferSnow(Pixel a,Pixel b) {
    if((a>>52)!=(b>>52))return a<b;
    if((a&255)!=(b&255))return (a&255)>(b&255);
    return a<b;
}
__device__ void publishSnow(const Projection& p,int x,int y,float depth,WeatherKind kind,unsigned data,float weight) {
    const Pixel value=weatherRecord(depth,kind,data,weight);
    if(value==~0ull)return;
    auto* cell=p.layer+y*p.width+x;
    Pixel expected=~0ull;
    do {
        const auto prev=atomicCAS(cell,expected,value);
        if(prev==expected)return;
        expected=prev;
    } while(preferSnow(value,expected));
}

constexpr int LensWidth=96,LensHeight=48;
__device__ float4 lensSample(const WeatherLight& light,const float4* map,float3 d) {
    const auto& m=light.rotation;
    const float3 w=make_float3(dot(make_float3(m[0]),d),dot(make_float3(m[1]),d),dot(make_float3(m[2]),d));
    const float u=1.25f+atan2f(w.z,w.x)*.15915494309f;
    const float v=.5f+asinf(fmaxf(-1.f,fminf(1.f,w.y)))*.31830988618f;
    const float x=u*LensWidth-.5f,y=fmaxf(0.f,fminf(LensHeight-1.f,v*LensHeight-.5f));
    const int i=int(x)%LensWidth,j=min(int(y),LensHeight-2),k=(i+1)%LensWidth;
    const float fx=x-int(x),fy=y-j;
    const float4* row=map+j*LensWidth;
    return lerp(lerp(row[i],row[k],fx),lerp(row[i+LensWidth],row[k+LensWidth],fx),fy);
}
__device__ float3 lensSky(const WeatherLight& light,const float4* map,float3 d) {
    return make_float3(lensSample(light,map,d));
}
__device__ unsigned weatherRGB(float3 rgb) {
    const uchar4 t=packReflection(rgb);
    return t.x|(unsigned(t.y)<<8)|(unsigned(t.z)<<16)|(unsigned(t.w)<<24);
}
constexpr int FlakeSize=256,FlakesPerFamily=8;
constexpr int SmallFlake=FlakeSize/8;
constexpr int FlakeStride=4*FlakeSize*FlakeSize+SmallFlake*SmallFlake;
enum class Crystal { Hexagon,Sector,Stellar,PlatesOnArms,Dendrite,Fern,Count };
constexpr int Variants=int(Crystal::Count)*FlakesPerFamily;

constexpr float MaxRelief=.046f;
constexpr int MapSize=FlakeSize*FlakeSize;
template<int N>
__device__ float flakeSample(const unsigned char* image,float2 uv) {
    const float2 p=clamp(uv,0.f,1.f)*float(N-1);
    const int x=min(N-2,max(0,int(p.x))),y=min(N-2,max(0,int(p.y)));
    const unsigned char* b=image+y*N+x;
    const float a=(1.f-p.x+x)*b[0]+(p.x-x)*b[1];
    const float c=(1.f-p.x+x)*b[N]+(p.x-x)*b[N+1];
    return (a+(c-a)*(p.y-y))*(1.f/255.f);
}
struct IceLight {
    WeatherLight source;
    const float4* sky;
    __host__ __device__ bool active() const {return sky || dot(source.key,source.key)>0.f;}
};
struct IceFrame {
    float3 u,v,n,eye;
};
// The two interfaces of a thin parallel sheet return light in the mirror
// direction. The transmitted ray continues through the underlying pixel.
__device__ float iceReflection(float cosine) {
    constexpr float ior=1.31f;
    const float ct=sqrtf(1.f-(1.f-cosine*cosine)/(ior*ior));
    const float rs=(cosine-ior*ct)/(cosine+ior*ct);
    const float rp=(ior*cosine-ct)/(ior*cosine+ct);
    const float f=.5f*(rs*rs+rp*rp);
    return 2.f*f/(1.f+f);
}
struct IceDetail {
    float2 slope;
    float frost,rough,height;
};
__device__ IceDetail crystalDetail(const unsigned char* image,float2 uv,float size) {
    IceDetail d{{},.55f,.29f,0.f};
    if(size<=32.f)return d;
    const float r=fmaxf(.64f/FlakeSize,.64f/size);
    const float2 dx=make_float2(r,0),dy=make_float2(0,r);
    if(fminf(uv.x,uv.y)<r || fmaxf(uv.x,uv.y)>1.f-r)return d;
    const float mix=rain::fade((size-32.f)/80.f);
    const auto* h=image+MapSize;
    d.height=MaxRelief*flakeSample<FlakeSize>(h,uv);
    // uv spans two radii, so central differences are four r apart.
    d.slope=(mix*MaxRelief/(4.f*r))*make_float2(
        flakeSample<FlakeSize>(h,uv-dx)-flakeSample<FlakeSize>(h,uv+dx),
        flakeSample<FlakeSize>(h,uv-dy)-flakeSample<FlakeSize>(h,uv+dy));
    d.frost+=mix*(flakeSample<FlakeSize>(image+2*MapSize,uv)-d.frost);
    d.rough+=mix*(flakeSample<FlakeSize>(image+3*MapSize,uv)-d.rough);
    return d;
}
// Directions point along the ray. The normal faces the incident medium.
__device__ float3 bendIce(float3 ray,float3 n,float eta) {
    const float c=-dot(ray,n);
    const float k=1.f-eta*eta*(1.f-c*c);
    if(c<=0.f || k<=0.f)return {};
    return eta*ray+(eta*c-sqrtf(k))*n;
}
struct IceExit {
    float3 direction;
    float shadow,cosine;
};
__device__ float2 tangentUV(const IceFrame& frame,float3 v) {
    return make_float2(dot(v,frame.u),dot(v,frame.v));
}
__device__ IceExit sheetExit(const IceFrame& frame,const IceDetail& ice,
                             const unsigned char* image,float2 uv,float size,float3 key) {
    const float3 n=normalize(frame.n+ice.slope.x*frame.u+ice.slope.y*frame.v);
    const float3 inside=bendIce(-frame.eye,n,1.f/1.31f);
    const auto step=tangentUV(frame,inside)*(ice.height/fmaxf(.25f,-dot(inside,frame.n)));
    const auto end=clamp(uv+step,0.f,1.f);
    const auto back=crystalDetail(image,end,size);
    const float3 exit=normalize(frame.n-back.slope.x*frame.u-back.slope.y*frame.v);
    const float3 out=bendIce(inside,exit,1.31f);
    // A shallow key can be obscured by a neighbouring rib.
    float shadow=0.f;
    const float z=fabsf(dot(key,frame.n));
    if(z<.9f) {
        for(float distance=.008f;distance<=.032f;distance*=2.f) {
            const auto q=clamp(uv+tangentUV(frame,key)*distance,0.f,1.f);
            const float ridge=MaxRelief*flakeSample<FlakeSize>(image+MapSize,q);
            shadow=fmaxf(shadow,rain::fade((ridge-ice.height-2.f*z*distance)*120.f));
        }
    }
    return {out,shadow,__saturatef(-dot(out,exit))};
}

__device__ float3 iceRadiance(const IceLight& light,const IceFrame& frame,IceDetail ice,
                             float size,float& coverage,IceExit exit={},float3 face={}) {
    const auto slope=ice.slope;
    const auto& l=light.source;
    const auto n=dot(face,face)>.5f?face:normalize(frame.n+slope.x*frame.u+slope.y*frame.v);
    const float incidence=dot(frame.eye,n);
    const float cosine=__saturatef(fabsf(incidence));
    const float3 reflected=2.f*incidence*n-frame.eye;
    const float detail=rain::fade((size-8.f)/54.f);
    const float resolved=rain::fade((size-65.f)/75.f);
    const bool trapped=dot(exit.direction,exit.direction)<.5f;
    float reflectivity=.12f+detail*(iceReflection(cosine)-.12f);
    if(!trapped && resolved>0.f) {
        // Convert the parallel-slab response to per-face Fresnel. Sum the
        // internal paths with the actual exit angle of the other facet.
        const float back=iceReflection(exit.cosine);
        const float frontF=reflectivity/(2.f-reflectivity),backF=back/(2.f-back);
        const float r=frontF+(1.f-frontF)*(1.f-frontF)*backF/fmaxf(1.e-6f,1.f-frontF*backF);
        reflectivity+=resolved*(r-reflectivity);
    }
    const float visibility=1.f-.76f*exit.shadow*resolved;
    const float grain=__saturatef(dot(slope,slope)*2.f);
    const float veins=__saturatef(ice.frost+.14f*grain)*(1.f-.46f*resolved);
    const float frost=.90f+detail*(veins-.90f);
    const float scatter=(1.f-reflectivity)*frost;
    // Near-parallel faces transmit the scene already traced for this pixel.
    // For a large deviation, approximate off-axis radiance with the HDR sky.
    const float bend=trapped?1.f:length(exit.direction+frame.eye);
    const float refracted=light.sky?(1.f-reflectivity-scatter)*resolved*rain::fade(bend*7.f):0.f;
    const float opacity=reflectivity+scatter+refracted;
    // Preserve fractional coverage along the silhouette. Clear ice between
    // ribs transmits more of the actual background than the frosted veins.
    coverage+=detail*(coverage*opacity-coverage);
    const float facing=fabsf(dot(n,l.key));
    const float3 ambient=light.sky?make_float3(light.sky[LensWidth*LensHeight]):make_float3(0.f);
    float3 mirror=ambient;
    if(light.sky && detail>0.f) {
        // A concentrated sky highlight is already integrated in irradiance.
        // Limit the low-resolution lookup so a single hot texel cannot flash.
        const auto sky=lensSky(l,light.sky,reflected);
        mirror=lerp(ambient,clamp(sky,0.f,6.f*l.ambient),detail);
    }
    // Broad scattering within frost and a narrower lobe from clear facets.
    // Widen the highlight for the angular footprint of distant crystals.
    const float roughness=ice.rough*(1.f-.32f*resolved)+.08f*frost+.30f*(1.f-detail);
    const float r2=roughness*roughness+l.radius*l.radius;
    const float d=1.f-__saturatef(dot(reflected,l.key));
    const float spec=detail*(.159155f*r2)/((r2+d)*(r2+d));
    // Below the scale of a branch, integrate the bright edges and scattered
    // light as one broad lobe. Avoid sparsely sampling a specular peak.
    const float forward=.5f-.5f*dot(l.key,frame.eye);
    const float bulk=(.48f+.36f*facing+.16f*forward)*.31830989f;
    const float facet=(.18f+.82f*facing)*.159155f;
    const auto diffuse=ambient+visibility*l.irradiance*(bulk+detail*(facet-bulk));
    float3 through=mirror;
    if(refracted>0.f && !trapped) {
        through=clamp(lensSky(l,light.sky,exit.direction),0.f,8.f*l.ambient);
        // The HDR core was removed during filtering. Restore it when a
        // backlit prism refracts the key into the camera.
        const float spread=2.f*r2+.012f;
        const float delta=1.f-__saturatef(dot(exit.direction,l.key));
        through+=l.irradiance*((.159155f*spread)/((spread+delta)*(spread+delta)));
    }
    const auto rgb=(scatter*diffuse+reflectivity*(mirror+spec*visibility*l.irradiance)+refracted*through)/opacity;
    return rgb;
}

struct Flake {
    float3 center,u,v;
    float3 travel; // Camera-relative displacement over the shutter interval.
    float size,weight;
    unsigned texture,light;
};
struct CloseSnow {
    static constexpr unsigned Capacity=256;
    static constexpr unsigned SmallCapacity=16384; // 1 MiB, shared across fields.
    unsigned count,smallCount;
    Flake flakes[Capacity];
    Flake small[SmallCapacity];
};

__device__ unsigned shadeIce(const IceLight& light,const IceFrame& frame,IceDetail ice,
                             float size,float& coverage,IceExit exit={}) {
    return weatherRGB(iceRadiance(light,frame,ice,size,coverage,exit));
}
// Depth fade already hides flakes closer than 12 cm. Avoid switching an
// entire field to geometry for the last few centimetres of that fade.
constexpr float SolidPixels=108.f;
constexpr float NearFocus=.24f;
__device__ float solidSize(const Flake& f,const Projection& p) {
    return f.size*fminf(1.f,dot(f.center,p.camera.front)/NearFocus);
}
struct SnowRect {
    unsigned x,y,width,height,index;
};
struct SnowLaunch {
    Projection p;
    IceLight light;
    const unsigned char* atlas;
    const CloseSnow* close;
    const OptixTraversableHandle* crystals;
};
struct SnowWork {
    SnowLaunch view;
    unsigned count;
    SnowRect rects[CloseSnow::Capacity];
};
} // namespace
} // namespace zeno::water
