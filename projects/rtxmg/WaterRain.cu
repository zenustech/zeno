#include "WaterScene.h"
#include <sutil/vec_math.h>
#include <cuda_fp16.h>
#include "WaterSampling.h"
#include "../../zenovis/xinxinoptix/RenderCamera.h"
#include <cstring>
#include <stdexcept>

namespace zeno::water {
namespace {
using namespace zeno_water_device;
using Pixel=unsigned long long;
constexpr int Radius=80; // rain cells, 16 metres
struct Projection {
    CameraInfo camera;
    float2 wind;
    float strength,ground;
    unsigned width,height;
    Pixel* layer;
};
struct Receiver {
    const Surface* surface;
    float world[12],inv[6];
};
struct Receivers {
    Receiver first;
    const Receiver* many;
    unsigned count;
    __device__ const Receiver& operator[](unsigned i) const { return many?many[i]:first; }
};
struct Shower {
    Rain rain;
    float shutter,opticalDistance;
    Receivers water;
};
__device__ float2 restXZ(const Receiver& r,float x,float z) {
    return {x*r.inv[0]+z*r.inv[1]+r.inv[2],x*r.inv[3]+z*r.inv[4]+r.inv[5]};
}
__device__ bool contains(const Surface& s,float2 q) {
    if(isOcean(s))return true;
    const float u=2.f*(q.x-s.center[0])/s.size[0],v=2.f*(q.y-s.center[2])/s.size[1];
    return (s.ellipse?u*u+v*v:fmaxf(u*u,v*v))<1.f;
}
__device__ float unit(unsigned id) {
    return float(rain::hash(id)>>8)*(1.f/16777216.f);
}
__device__ void publish(const Projection& p,int x,int y,float depth,WeatherKind kind,unsigned data,float weight) {
    unsigned alpha=__float2uint_rn(255.f*__saturatef(weight));
    if(!alpha)return;
    const Pixel z=__half_as_ushort(__float2half_rn(depth));
    atomicMin(p.layer+y*p.width+x,(z<<48)|(Pixel(kind)<<40)|(Pixel(data)<<8)|alpha);
}

__device__ float3 projectionRay(const Projection& p,int x,int y) {
    const auto& c=p.camera;
    return normalize(c.front*c.focal_length+
        c.right*(((x+.5f)/p.width-.5f+c.horizontal_shift)*c.width)+
        c.up*(((y+.5f)/p.height-.5f+c.vertical_shift)*c.height));
}

// A close spherical drop covers tens of degrees of the environment per
// pixel. Integrate a small lat-long map to avoid undersampling the HDR sky.
// Built only for fields with near optics, outside the path tracer.
constexpr int LensWidth=96,LensHeight=48;
__global__ void filterSky(cudaTextureObject_t texture,float strength,float4* map) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    float4 sum=make_float4(0.f);
    for(int i=0;i<64;++i) {
        const float u=(x+((i&7)+.5f)/8.f)/LensWidth,v=(y+((i>>3)+.5f)/8.f)/LensHeight;
        sum+=tex2D<float4>(texture,u,v);
    }
    map[y*LensWidth+x]=sum*(strength/64.f);
}
__device__ float3 lensSky(const WeatherLight& light,const float4* map,float3 d) {
    const auto& m=light.rotation;
    const float3 w=make_float3(dot(make_float3(m[0]),d),dot(make_float3(m[1]),d),dot(make_float3(m[2]),d));
    const float u=1.25f+atan2f(w.z,w.x)*.15915494309f;
    const float v=.5f+asinf(fmaxf(-1.f,fminf(1.f,w.y)))*.31830988618f;
    const float x=u*LensWidth-.5f,y=fmaxf(0.f,fminf(LensHeight-1.f,v*LensHeight-.5f));
    const int i=int(x)%LensWidth,j=min(int(y),LensHeight-2),k=(i+1)%LensWidth;
    const float fx=x-int(x),fy=y-j;
    const float4* row=map+j*LensWidth;
    return make_float3(lerp(lerp(row[i],row[k],fx),lerp(row[i+LensWidth],row[k+LensWidth],fx),fy));
}
__device__ float3 lensSample(const WeatherLight& light,const float4* map,float3 d,float3 offset) {
    // Snell at both interfaces, unpolarized Fresnel at incidence. Fold
    // repeated internal reflections into the two exit directions.
    const float ci=sqrtf(fmaxf(0.f,1.f-dot(offset,offset)));
    const float3 n=offset-ci*d;
    constexpr float ior=1.333f;
    const float ct=sqrtf(1.f-(1.f-ci*ci)/(ior*ior));
    const float rs=(ci-ior*ct)/(ci+ior*ct),rp=(ior*ci-ct)/(ior*ci+ct);
    const float f=.5f*(rs*rs+rp*rp);
    const float3 reflected=d+2.f*ci*n;
    const float3 inside=(d+(ci-ior*ct)*n)/ior;
    const float3 exitNormal=n+2.f*ct*inside;
    const float3 through=ior*inside+(ci-ior*ct)*exitNormal;
    return lerp(lensSky(light,map,reflected),lensSky(light,map,through),(1.f-f)/(1.f+f));
}
__device__ float2 lensPoint(unsigned data) {
    return make_float2(float(data&255),float((data>>8)&255))*(2.f/255.f)-make_float2(1.f);
}
__device__ unsigned encodePoint(float3 p,float3 right,float3 up) {
    return __float2uint_rn(255.f*__saturatef(.5f+.5f*dot(p,right))) |
          (__float2uint_rn(255.f*__saturatef(.5f+.5f*dot(p,up)))<<8);
}
__global__ void resolveLenses(Projection p,WeatherLight light,const float4* map) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=p.width || y>=p.height)return;
    auto& drop=p.layer[y*p.width+x];
    if(((drop>>40)&255u)!=WaterLens)return;
    const auto& c=p.camera;
    const float3 ray=projectionRay(p,x,y);
    const float3 right=normalize(c.right-dot(c.right,ray)*ray);
    const float3 up=normalize(c.up-dot(c.up,ray)*ray-dot(c.up,right)*right);
    const float2 a=lensPoint(unsigned(drop>>8)),b=lensPoint(unsigned(drop>>24));
    float3 rgb=make_float3(0.f);
    // Uniform integration through the clipped interval. Midpoints avoid
    // sampling the two grazing singularities at the extreme ends.
    for(int i=0;i<4;++i) {
        const float2 uv=lerp(a,b,(i+.5f)*.25f);
        rgb+=lensSample(light,map,ray,right*uv.x+up*uv.y);
    }
    const uchar4 t=packReflection(.25f*rgb);
    const unsigned color=t.x|(unsigned(t.y)<<8)|(unsigned(t.z)<<16)|(unsigned(t.w)<<24);
    drop=(drop&0xffff0000000000ffull)|(Pixel(LitDrop)<<40)|(Pixel(color)<<8);
}

// A swept sphere is a uniform capsule. Intersect its motion with the
// cylinder around each view ray to obtain the exact covered time interval.
// Expand by a pixel filter for unresolved drops and conserve projected area.
__device__ void streak(const Projection& p,float3 a,float3 b,float radius,float weight,float shine,float optics) {
    const auto& c=p.camera;
    const float za=dot(a,c.front),zb=dot(b,c.front);
    const float z=.5f*(za+zb);
    const float pixel=c.height*z/(c.focal_length*p.height);
    const float r2=radius*radius+.64f*pixel*pixel;
    const float gain=weight*p.strength*rain::fade((z-.065f)*16.f)*radius*radius/r2;
    if(gain<.0019f)return;
    const auto start=dlssProject(c,a,p.width,p.height),end=dlssProject(c,b,p.width,p.height);
    const float2 d=end-start;
    const float bound=sqrtf(r2)*c.focal_length*fmaxf(p.width/c.width,p.height/c.height)/
                      (fminf(za,zb)-radius)*fmaxf(length(a)/za,length(b)/zb);
    const bool vertical=fabsf(d.x)<fabsf(d.y);
    const float u=vertical?start.y:start.x,v=vertical?start.x:start.y;
    const float du=vertical?d.y:d.x,dv=vertical?d.x:d.y;
    const int major=vertical?p.height:p.width,minor=vertical?p.width:p.height;
    const int lo=max(0,__float2int_rd(u+fminf(du,0.f)-bound));
    const int hi=min(major-1,__float2int_rd(u+fmaxf(du,0.f)+bound));
    const float invDu=fabsf(du)>.001f?1.f/du:0.f;
    const float3 vel=b-a;
    const float invR=rsqrtf(r2);
    // Split a large close-up across all 32 lanes. A very near, long
    // exposure can otherwise leave one lane covering the entire screen.
    const int row=int(threadIdx.x+threadIdx.y*blockDim.x)&31;
    for(int i=lo+row;i<=hi;i+=32) {
        const float mid=v+__saturatef((i+.5f-u)*invDu)*dv;
        const int first=max(0,__float2int_rd(mid-1.42f*bound));
        const int last=min(minor-1,__float2int_rd(mid+1.42f*bound));
        for(int j=first;j<=last;++j) {
            const int x=vertical?j:i,y=vertical?i:j;
            const float3 ray=projectionRay(p,x,y);
            const float3 ap=a-dot(a,ray)*ray,vp=vel-dot(vel,ray)*ray;
            const float vv=dot(vp,vp);
            float enter=0.f,leave=1.f;
            if(vv>1.e-16f) {
                const float t=-dot(ap,vp)/vv;
                const float3 q=ap+t*vp;
                const float delta=r2-dot(q,q);
                if(delta<=0.f)continue;
                const float halfTime=sqrtf(delta/vv);
                enter=__saturatef(t-halfTime);leave=__saturatef(t+halfTime);
            }
            if(leave<=enter)continue;
            const float time=.5f*(enter+leave);
            const float3 offset=-(ap+time*vp)*invR;
            const float rr=dot(offset,offset);
            if(rr>=1.f)continue;
            const float depth=za+time*(zb-za)-radius*sqrtf(1.f-rr)*dot(c.front,ray);
            float cover=gain*(leave-enter)*__saturatef((1.f-rr)*(.9f+radius/pixel));
            unsigned data;
            WeatherKind kind=Glint;
            if(optics>0.f && length(a+time*vel)<optics && radius>.53f*pixel) {
                const float3 right=normalize(c.right-dot(c.right,ray)*ray);
                const float3 up=normalize(c.up-dot(c.up,ray)*ray-dot(c.up,right)*right);
                data=encodePoint(-(ap+enter*vp)*invR,right,up) |
                     (encodePoint(-(ap+leave*vp)*invR,right,up)<<16);
                kind=WaterLens;
            } else {
                const float glint=shine*(.72f-.58f*dot(offset,c.right));
                data=__float2uint_rn(255.f*__saturatef(glint));
            }
            publish(p,x,y,depth,kind,data,cover);
        }
    }
}

__device__ float3 contact(const Projection& p,const Shower& shower,float x,float z) {
    float3 hit={x,p.ground,z};
    bool found=false;
    for(unsigned i=0;i<shower.water.count;++i) {
        const auto& r=shower.water[i];
        const auto q=restXZ(r,x,z);
        if(!contains(*r.surface,q))continue;
        const auto point=transformPoint(r.world,displaced(*r.surface,q.x,q.y));
        if(!found || point.y>hit.y)hit=point;
        found=true;
    }
    return hit;
}

template<bool Upcoming>
__device__ bool drop(const Projection& p,const Shower& shower,int ix,int iz,unsigned lane,
                     float3& a,float3& b,float& radius,float& weight,float& shine) {
    rain::Event e;
    if(!rain::event<Upcoming>(shower.rain,ix,iz,lane,e))return false;
    const float shutter=shower.shutter;
    const float remaining=-e.age*shower.rain.cycleSeconds;
    if(remaining<-.5f*shutter)return false;
    const float x=Rain::cell*(ix+e.x),z=Rain::cell*(iz+e.z);
    const float dx=x-p.camera.eye.x,dz=z-p.camera.eye.z;
    const float distance2=dx*dx+dz*dz;
    if(distance2>=256.f)return false;
    const float speed=9.65f-10.3f*__expf(-.6f*e.diameter);
    const float t0=remaining+.5f*shutter,t1=fmaxf(remaining-.5f*shutter,0.f);
    const float w=e.weight*rain::fade((256.f-distance2)/156.f)*rain::fade((1.f+e.age)*5.f)*
                  __saturatef((t0-t1)/shutter);
    // End the sweep at the displaced, published impact of this exact event.
    const float3 base=contact(p,shower,x,z)-p.camera.eye;
    const float drift=1.25f-.075f*e.diameter;
    const float3 velocity={-p.wind.x*drift,speed,-p.wind.y*drift};
    shine=.65f+.70f*unit(__float_as_uint(e.x)^__float_as_uint(e.z));
    a=base+t0*velocity;b=base+t1*velocity;radius=e.diameter*.0005f;weight=w;
    const float za=dot(a,p.camera.front),zb=dot(b,p.camera.front);
    if(fminf(za,zb)<=.065f)return false;
    const auto start=dlssProject(p.camera,a,p.width,p.height),end=dlssProject(p.camera,b,p.width,p.height);
    const auto& c=p.camera;
    const float pixel=c.height*.5f*(za+zb)/(c.focal_length*p.height);
    const float pad=sqrtf(radius*radius+.64f*pixel*pixel)*c.focal_length*fmaxf(p.width/c.width,p.height/c.height)/
                    (fminf(za,zb)-radius)*fmaxf(length(a)/za,length(b)/zb);
    return fmaxf(start.x,end.x)>=-pad && fminf(start.x,end.x)<=p.width+pad &&
           fmaxf(start.y,end.y)>=-pad && fminf(start.y,end.y)<=p.height+pad;
}
__device__ float3 fromLane(float3 a,int i) {
    return {__shfl_sync(~0u,a.x,i),__shfl_sync(~0u,a.y,i),__shfl_sync(~0u,a.z,i)};
}
template<bool Upcoming>
__device__ void renderDrops(const Projection& p,const Shower& shower,int ix,int iz,unsigned lane) {
    float3 a{},b{};
    float radius=0.f,weight=0.f,shine=0.f;
    const bool visible=drop<Upcoming>(p,shower,ix,iz,lane,a,b,radius,weight,shine);
    // All lanes participate, including cells with no visible event.
    // Share one candidate at a time, without a global queue or atomics.
    for(unsigned mask=__ballot_sync(~0u,visible);mask;mask&=mask-1) {
        const int i=__ffs(mask)-1;
        streak(p,fromLane(a,i),fromLane(b,i),__shfl_sync(~0u,radius,i),
               __shfl_sync(~0u,weight,i),__shfl_sync(~0u,shine,i),shower.opticalDistance);
    }
}
__global__ void projectRain(Projection p,Shower shower) {
    const int ix=__float2int_rd(p.camera.eye.x/Rain::cell)+int(blockIdx.x*blockDim.x+threadIdx.x)-Radius;
    const int iz=__float2int_rd(p.camera.eye.z/Rain::cell)+int(blockIdx.y*blockDim.y+threadIdx.y)-Radius;
    for(unsigned lane=0;lane<shower.rain.density;++lane) {
        renderDrops<true>(p,shower,ix,iz,lane);
        renderDrops<false>(p,shower,ix,iz,lane);
    }
}

#include "WaterSnow.cuh"

void check(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(std::string("Precipitation: ")+cudaGetErrorString(status));
}
} // namespace
void projectWeather(const Precipitation& f,const std::vector<WeatherReceiver>& receivers,const CameraInfo& camera,
                    const WeatherLight& lighting,unsigned width,unsigned height,Pixel* layer,unsigned char*& flakes) {
    Projection p{camera,{f.wind[0],f.wind[1]},f.visibility,f.groundHeight,width,height,layer};
    Receivers water{};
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
    if(f.snow) {
        if(!flakes) {
            check(cudaMallocAsync(reinterpret_cast<void**>(&flakes),FlakeSize*FlakeSize*Variants,0));
            bakeSnow<<<dim3(FlakeSize/16,FlakeSize/16,Variants),dim3(16,16)>>>(flakes);
            check(cudaGetLastError());
        }
        projectSnow(p,f,flakes,water);
    } else {
        Shower shower{f.rainField(),f.shutter,lighting.sky?f.opticalDistance:0.f,water};
        projectRain<<<dim3(2*Radius/16,2*Radius/8),dim3(16,8)>>>(p,shower);
        if(shower.opticalDistance>0.f) {
            float4* sky=nullptr;
            check(cudaMallocAsync(reinterpret_cast<void**>(&sky),LensWidth*LensHeight*sizeof(float4),0));
            filterSky<<<dim3(LensWidth/16,LensHeight/8),dim3(16,8)>>>(lighting.sky,lighting.strength,sky);
            resolveLenses<<<dim3((width+31)/32,(height+7)/8),dim3(32,8)>>>(p,lighting,sky);
            check(cudaFreeAsync(sky,0));
        }
    }
    if(many)check(cudaFreeAsync(many,0));
    check(cudaGetLastError());
}
} // namespace zeno::water
