#pragma once
#include "WaterSampling.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

// Periodic sheet of wet foam. R is the irregular film between draining
// patches, G the denser cap of fresh bubbles, BA the fine relief gradient.
// Built once on the water stream. All banks and all surfaces share it.
namespace zeno::water::foam {
constexpr unsigned side=1024, levels=11;
static_assert(1u<<(levels-1)==side);
using zeno_water_device::foamHash;

__device__ inline float ramp(float f) {
    f=__saturatef(f);
    return f*f*(3.f-2.f*f);
}
__device__ inline float noise(float x,float z,int count,unsigned seed) {
    x*=count;z*=count;
    const int i=int(floorf(x)),j=int(floorf(z));
    const float u=ramp(x-i),v=ramp(z-j);
    float n=0.f;
    #pragma unroll
    for(int b=0;b<=1;++b)for(int a=0;a<=1;++a) {
        const unsigned h=foamHash(((i+a)&(count-1))+seed,(j+b)&(count-1));
        n+=float(h>>8)*(1.f/16777216.f)*(a?u:1.f-u)*(b?v:1.f-v);
    }
    return n-.5f;
}

// Distances to the two closest bubbles of a weighted, periodic Voronoi
// diagram. Return a film strength and a hole with a soft, rounded rim.
__device__ inline float2 cells(float u,float v,int count,unsigned seed,float thickness) {
    const float x=u*count,z=v*count;
    const int i=int(floorf(x)),j=int(floorf(z));
    float nearest=10.f,second=10.f,hole=0.f;
    #pragma unroll
    for(int b=-1;b<=1;++b)for(int a=-1;a<=1;++a) {
        const unsigned h=foamHash(((i+a)&(count-1))+seed,(j+b)&(count-1));
        const float dx=x-i-a-.08f-.84f*float(h&1023u)/1024.f;
        const float dz=z-j-b-.08f-.84f*float((h>>10)&1023u)/1024.f;
        const float r=.085f+.411f*float(h>>20)/4096.f;
        const float d=dx*dx+dz*dz;
        const float power=d-.84f*r*r;
        second=fminf(second,fmaxf(power,nearest));
        nearest=fminf(nearest,power);
        hole=fmaxf(hole,ramp(1.7f-1.8f*d/(r*r)));
    }
    return make_float2(ramp(1.25f-(second-nearest)/thickness),hole);
}

static __global__ void pattern(float2* dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const float x=(i+.5f)/side,z=(j+.5f)/side;
    const float a=noise(x,z,4,229),b=noise(x,z,4,653);
    const float X=x+.077f*a+.026f*b,Z=z+.083f*b-.026f*a;
    const float c=noise(X,Z,16,526),d=noise(X,Z,16,851);
    const float u=X+.025f*c+.007f*noise(X,Z,64,243);
    const float v=Z+.025f*d+.007f*noise(X,Z,64,891);
    const float lobe=noise(u,v,8,739)+.55f*noise(u,v,32,401)+.31f*noise(u,v,128,107);
    const float grain=noise(x,z,512,841);
    const float2 ligament=cells(u,v,8,993,.16f+.095f*lobe);
    const float2 rafts=cells(u,v,32,217,.19f);
    const float2 beads=cells(x+.012f*d,z-.012f*c,128,313,.18f);
    const float2 mist=cells(x,z,256,28,.24f);
    const float dense=ramp(.61f+.93f*lobe+.36f*rafts.x+.37f*grain);
    const float net=ramp(1.35f*ligament.x+.95f*rafts.x+.62f*lobe+.21f*grain-.14f);
    const float rim=.17f*beads.x+.16f*mist.x;
    const float holes=(1.f-.88f*beads.y)*(1.f-.66f*mist.y);
    const float fine=__saturatef(holes+rim+.23f*grain);
    const float film=__saturatef((.84f*net+.36f*dense+.42f*beads.x*dense)*fine);
    const float cap=__saturatef((.55f+.55f*dense+.19f*rafts.x-.41f*rafts.y)*fine);
    dst[j*side+i]={film,cap};
}

__device__ inline unsigned char byte(float v) {return (unsigned char)(__saturatef(v)*255.f+.5f);}
static __global__ void normals(const float2* pattern,uchar4* dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const unsigned mask=side-1;
    auto height=[&](int x,int z) {
        const auto f=pattern[(z&mask)*side+(x&mask)];
        return .63f*f.x+.37f*f.y;
    };
    const float x=height(i+1,j)-height(i-1,j);
    const float z=height(i,j+1)-height(i,j-1);
    const auto f=pattern[j*side+i];
    dst[j*side+i]=make_uchar4(byte(f.x),byte(f.y),byte(.5f+.58f*x),byte(.5f+.58f*z));
}

static __global__ void reduce(const uchar4* from,uchar4* to,int n) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*n)return;
    const int p=(k/n)*4*n+2*(k%n);
    const auto a=from[p],b=from[p+1],c=from[p+2*n],d=from[p+2*n+1];
    to[k]=make_uchar4((a.x+b.x+c.x+d.x+2)/4,(a.y+b.y+c.y+d.y+2)/4,
                      (a.z+b.z+c.z+d.z+2)/4,(a.w+b.w+c.w+d.w+2)/4);
}

// The third axis is periodic time. Store the change from the local time
// average so the coarse mips converge to the original sheet, without pumping.
constexpr int bubbleSide=256, phases=16, bubbleLevels=9;
static __global__ void animate(char2* out) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x,z=blockIdx.y*blockDim.y+threadIdx.y;
    const float u=(x+.5f)/bubbleSide,v=(z+.5f)/bubbleSide;
    const float X=(u+.018f*noise(u,v,16,127))*32.f,Z=(v+.018f*noise(u,v,16,31))*32.f;
    const int i=int(floorf(X)),j=int(floorf(Z));
    float holes[phases]{};
    // Stagger growth and the faster collapse of adjacent cells. A cell
    // may span its neighbour's border before bursting.
    for(int b=-1;b<=1;++b)for(int a=-1;a<=1;++a) {
        const unsigned h=foamHash(((i+a)&31)+641,(j+b)&31);
        const float dx=X-i-a-.1f-.8f*float(h&255u)/256.f;
        const float dz=Z-j-b-.1f-.8f*float((h>>8)&255u)/256.f;
        const float distance=sqrtf(dx*dx+dz*dz);
        if(distance>.91f)continue;
        const float radius=.29f+.45f*float((h>>16)&255u)/256.f;
        const float start=float(h>>24)/256.f;
        #pragma unroll
        for(int k=0;k<phases;++k) {
            const float t=start+float(k)/phases;
            const float age=t-floorf(t);
            const float size=radius*ramp(age*1.45f)*ramp((1.f-age)*4.f);
            holes[k]=fmaxf(holes[k],ramp(.5f+4.3f*(size-distance))*ramp(6.f*size));
        }
    }
    float mean=0.f;
    #pragma unroll
    for(int k=0;k<phases;++k)mean+=holes[k]/phases;
    #pragma unroll
    for(int k=0;k<phases;++k) {
        // Second channel grows independently at twice the rate.
        out[(k*bubbleSide+z)*bubbleSide+x]=make_char2(__float2int_rn(127.f*(mean-holes[k])),
            __float2int_rn(127.f*(mean-holes[(2*k+5)%phases])));
    }
}
static __global__ void filterBubbles(const char2* from,char2* to,int n,int frames,bool temporal) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*n*frames)return;
    const int p=(k/n)*4*n+2*(k%n)+(temporal?k/(n*n)*4*n*n:0);
    float x=0.f,y=0.f;
    for(int t=0;t<=(temporal?1:0);++t)for(int j=0;j<2;++j)for(int i=0;i<2;++i) {
        const char2 a=from[p+i+2*n*j+4*n*n*t];
        x+=a.x;y+=a.y;
    }
    const float w=temporal?.125f:.25f;
    to[k]=make_char2(__float2int_rn(w*x),__float2int_rn(w*y));
}
// Convert the compressed part of each FFT band into a resolved layer of
// foam. Reconstruct old air from the same age bins as the coverage shader.
// Restrict height to the available wave and cell scales. Finer detail stays
// in the material, so a camera change cannot cause a displacement jump.
static __global__ void loft(const float4* field,float* height,int resolution,int stride,
                            float period,float amplitude,float chop,float threshold,bool history) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=stride)return;
    const int band=id/(resolution*resolution);
    const float step=ldexpf(period/resolution,-3*band);
    const float limit=fminf(.024f,fminf(.10f*amplitude,.14f*step));
    const float4 t=field[id+stride];
    const float shear=chop*field[id].w;
    const float c=1.f-(1.f+chop*t.z)*(1.f+chop*t.w)+shear*shear;
    const float inv=1.f/(.056f*(2.f*threshold+.056f));
    auto pressure=[&](float strain) {
        const float e=zeno_water_device::excessEnergy(strain,threshold,inv);
        return zeno_water_device::whiteFraction(e);
    };
    float mass=pressure(c);
    if(history) {
        const float4 trail=field[id+2*stride];
        mass+=.42f*pressure(chop*trail.x)+.22f*pressure(chop*trail.y)
             +.11f*pressure(chop*trail.z)+.05f*pressure(chop*trail.w);
    }
    height[id]=limit*mass/(.65f+mass);
}
static __global__ void raiseField(float4* field,const float* height,int resolution,int stride,float period) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=stride)return;
    const int n=resolution,mask=n-1;
    const int x=id&mask,z=(id/n)&mask;
    const int base=id-z*n-x;
    const float left=height[base+z*n+((x-1)&mask)],right=height[base+z*n+((x+1)&mask)];
    const float down=height[base+((z-1)&mask)*n+x],up=height[base+((z+1)&mask)*n+x];
    const float scale=ldexpf(.5f*n/period,3*(id/(n*n)));
    field[id].x+=height[id];
    field[id+stride].x+=scale*(right-left);
    field[id+stride].y+=scale*(up-down);
}
struct Atlas {
    cudaMipmappedArray_t array=nullptr;
    cudaTextureObject_t texture=0;
    cudaMipmappedArray_t animation=nullptr;
    cudaTextureObject_t bubbles=0;
    Atlas()=default;
    Atlas(const Atlas&)=delete;
    Atlas& operator=(const Atlas&)=delete;
    ~Atlas(){
        if(bubbles)cudaDestroyTextureObject(bubbles);
        if(animation)cudaFreeMipmappedArray(animation);
        if(texture)cudaDestroyTextureObject(texture);
        if(array)cudaFreeMipmappedArray(array);
    }
    size_t bytes() const {
        size_t size=texture?sizeof(uchar4)*(4*side*side-1)/3:0;
        if(bubbles)for(int i=0;i<bubbleLevels;++i)
            size+=sizeof(char2)*(bubbleSide>>i)*(bubbleSide>>i)*std::max(1,phases>>i);
        return size;
    }
    template<class Buffer>
    void prepare(cudaStream_t stream,Buffer& scratch) {
        if(bubbles)return;
        auto check=[](cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));};
        const auto format=cudaCreateChannelDesc<uchar4>();
        if(!array)check(cudaMallocMipmappedArray(&array,&format,make_cudaExtent(side,side,0),levels));
        scratch.reserve(side*side*(sizeof(float2)+sizeof(uchar4)),stream);
        auto* raw=reinterpret_cast<float2*>(scratch.p);
        auto* src=reinterpret_cast<uchar4*>(raw+side*side);
        auto* dst=reinterpret_cast<uchar4*>(raw);
        const dim3 block(32,8),grid(side/32,side/8);
        pattern<<<grid,block,0,stream>>>(raw);
        normals<<<grid,block,0,stream>>>(raw,src);
        check(cudaGetLastError());
        for(unsigned level=0;level<levels;++level) {
            cudaArray_t target;
            check(cudaGetMipmappedArrayLevel(&target,array,level));
            const int n=side>>level;
            if(level) {
                reduce<<<(n*n+255)/256,256,0,stream>>>(src,dst,n);
                check(cudaGetLastError());
                auto* temp=src;src=dst;dst=temp;
            }
            const size_t row=n*sizeof(uchar4);
            check(cudaMemcpy2DToArrayAsync(target,0,0,src,row,row,n,cudaMemcpyDeviceToDevice,stream));
        }
        cudaResourceDesc resource{};
        resource.resType=cudaResourceTypeMipmappedArray;
        resource.res.mipmap.mipmap=array;
        cudaTextureDesc view{};
        view.addressMode[0]=view.addressMode[1]=cudaAddressModeWrap;
        view.filterMode=view.mipmapFilterMode=cudaFilterModeLinear;
        view.readMode=cudaReadModeNormalizedFloat;
        view.normalizedCoords=1;
        view.maxMipmapLevelClamp=float(levels-1);
        if(!texture)check(cudaCreateTextureObject(&texture,&resource,&view,nullptr));
        // Reuse the staging area after the static mip chain is submitted.
        static_assert(2*bubbleSide*bubbleSide*phases*sizeof(char2)<=side*side*sizeof(float2));
        auto* page=reinterpret_cast<char2*>(raw);
        auto* next=page+bubbleSide*bubbleSide*phases;
        const auto bubbleFormat=cudaCreateChannelDesc<char2>();
        if(!animation)check(cudaMallocMipmappedArray(&animation,&bubbleFormat,
            make_cudaExtent(bubbleSide,bubbleSide,phases),bubbleLevels));
        animate<<<dim3(bubbleSide/16,bubbleSide/16),dim3(16,16),0,stream>>>(page);
        check(cudaGetLastError());
        for(int level=0;level<bubbleLevels;++level) {
            const int n=bubbleSide>>level,frames=std::max(1,phases>>level);
            if(level) {
                filterBubbles<<<(n*n*frames+255)/256,256,0,stream>>>(page,next,n,frames,(phases>>level)>0);
                check(cudaGetLastError());
                std::swap(page,next);
            }
            cudaMemcpy3DParms copy{};
            check(cudaGetMipmappedArrayLevel(&copy.dstArray,animation,level));
            copy.srcPtr=make_cudaPitchedPtr(page,n*sizeof(char2),n*sizeof(char2),n);
            copy.extent=make_cudaExtent(n,n,frames);
            copy.kind=cudaMemcpyDeviceToDevice;
            check(cudaMemcpy3DAsync(&copy,stream));
        }
        resource.res.mipmap.mipmap=animation;
        view.addressMode[2]=cudaAddressModeWrap;
        view.maxMipmapLevelClamp=float(bubbleLevels-1);
        check(cudaCreateTextureObject(&bubbles,&resource,&view,nullptr));
    }
};
}
