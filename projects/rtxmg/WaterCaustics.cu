#include "WaterScene.h"
#include <sutil/vec_math.h>
#include "WaterSampling.h"
#include "../../zenovis/xinxinoptix/WaterCaustics.h"
#include <stdexcept>

namespace zeno::water {
namespace {
using namespace zeno_water_device;

__device__ __forceinline__ unsigned channel(float v) {
    return __float2uint_rn(fminf(65535.f,fmaxf(0.f,v*8192.f)));
}
__device__ __forceinline__ uint2 pack(float4 v) {
    return make_uint2(channel(v.x)|(channel(v.y)<<16),channel(v.z)|(channel(v.w)<<16));
}

// Center the map on the entry point for a flat surface, so depth interpolation
// follows the refracted ray instead of blending laterally shifted patterns.
__device__ __forceinline__ void emit(const CausticMap& map,float2 uv,float4 wave,float* energy) {
    const auto light=map.sun;
    const auto n=normalize(make_float3(wave.x,wave.y,wave.z));
    const float cosine=dot(light,n);
    if(!(cosine>0.f && n.y>0.f))return;
    const float flux=.25f*cosine/(n.y*light.y);
    const float eta=1.f/map.ior;
    const float k=sqrtf(fmaxf(0.f,1.f-eta*eta*(1.f-cosine*cosine)))-eta*cosine;
    const auto t=eta*light+k*n;
    if(!(t.y>.02f))return;
    const float2 direction=make_float2(t.x,t.z)/t.y;
    const auto flat=make_float2(light.x,light.z)*(eta*rsqrtf(1.f-eta*eta*(1.f-light.y*light.y)));
    const float2 shift=(-wave.w/map.pitch)*direction;
    const float2 slope=(flat-direction)/map.pitch;
    const float depths[]={map.depths.x,map.depths.y,map.depths.z,map.depths.w};
    #pragma unroll
    for(unsigned i=0;i<4;++i) {
        const float2 p=uv+shift+depths[i]*slope;
        // A tent footprint conserves each cell's incident flux. Atomic
        // addition lets different folds of the wave hit the same texel.
        if(!(p.x>=0.f && p.y>=0.f && p.x<CausticSize-1 && p.y<CausticSize-1))continue;
        const unsigned ix=unsigned(p.x),iy=unsigned(p.y);
        const float a=p.x-ix,b=p.y-iy;
        auto out=energy+(i*CausticSize+iy)*CausticSize+ix;
        atomicAdd(out,flux*(1.f-a)*(1.f-b));
        atomicAdd(out+1,flux*a*(1.f-b));
        atomicAdd(out+CausticSize,flux*(1.f-a)*b);
        atomicAdd(out+CausticSize+1,flux*a*b);
    }
}

// The forward pass amortizes a cubic query over all layers. Keep its
// derivatives continuous through FFT texel boundaries before refraction.
__device__ __forceinline__ float4 opticalWave(const Surface& s,float2 q,float variance) {
    Sample wave{};
    Horizontal d{};
    const unsigned count=s.resolution*s.resolution;
    const bool chop=s.choppiness>0.f;
    float u=(q.x-s.center[0])/s.period,v=(q.y-s.center[2])/s.period;
    if(s.field && s.amplitude>0.f)for(unsigned i=0;i<s.cascades;++i) {
        const float weight=1.f/(1.f+variance*s.slopeMoments[i].y);
        u-=floorf(u);v-=floorf(v);
        if(weight>.002f) {
            Horizontal h{};
            const auto g=sampleGrid(s.field+i*count,s.resolution,u,v,count*s.cascades,chop?&h:nullptr);
            wave.height+=weight*g.height;
            wave.dx+=weight*g.dx;wave.dz+=weight*g.dz;
            if(chop)d.add(h,s.choppiness*weight);
        }
        u*=CascadeRatio;v*=CascadeRatio;
    }
    applyBoundary(s,q.x,q.y,wave,chop?&d:nullptr);
    if(s.shore.cells || s.wakeCount || s.flow.cells)addInteraction(s,q.x,q.y,wave,&d);
    if(chop)d.slopes(wave.dx,wave.dz);
    return make_float4(-wave.dx,1.f,-wave.dz,wave.height);
}

// Share wave queries among neighboring cells. Filtering the normal before
// refraction suppresses striping at FFT texel boundaries that cannot be
// removed by filtering the final illumination alone.
constexpr unsigned Tile=16;
constexpr unsigned Interior=Tile-3;
__global__ void projectCells(const Surface* surface,CausticMap map,float spacing,float* energy) {
    const int i=threadIdx.x,j=threadIdx.y;
    const int x=int(blockIdx.x*Interior)+i-1,y=int(blockIdx.y*Interior)+j-1;
    const float2 uv=make_float2(float(x),float(y));
    const float2 q=map.origin+uv*map.pitch;
    const waterCaustics::WaveField field{*surface,spacing*spacing*.125f};
    float3 d,n;
    // Emit at equal areas in displaced space. Moving vertices horizontally
    // on flat water must not focus the light.
    if(surface->choppiness>0.f)field(q,d,n);
    else d=make_float3(0.f);
    __shared__ float4 rows[Tile][Tile],cols[Tile][Tile];
    rows[j][i]=opticalWave(*surface,q-make_float2(d.x,d.z),field.variance);
    __syncthreads();
    if(i>0 && i<Tile-1)
        cols[j][i]=.5f*rows[j][i]+.25f*(rows[j][i-1]+rows[j][i+1]);
    __syncthreads();
    if(i>0 && i<Tile-1 && j>0 && j<Tile-1)
        rows[j][i]=.5f*cols[j][i]+.25f*(cols[j-1][i]+cols[j+1][i]);
    __syncthreads();
    if(i<1 || j<1 || i>int(Interior) || j>int(Interior) || x>=int(CausticSize) || y>=int(CausticSize))return;
    // Four quadrature points from the shared corners for expanded wave cells.
    #pragma unroll 1
    for(unsigned k=0;k<4;++k) {
        const float a=(k&1)?.75f:.25f,b=(k&2)?.75f:.25f;
        const auto top=(1.f-a)*rows[j][i]+a*rows[j][i+1];
        const auto bottom=(1.f-a)*rows[j+1][i]+a*rows[j+1][i+1];
        emit(map,uv+make_float2(a-.5f,b-.5f),(1.f-b)*top+b*bottom,energy);
    }
}

// Integrate the light footprint before quantization. A constant field stays
// constant and adjacent splats do not expose a moving sampling lattice.
__global__ void filterCells(const float* energy,uint2* dst) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    const unsigned at=y*CausticSize+x;
    if(x==0 || y==0 || x+1==CausticSize || y+1==CausticSize){dst[at]=pack(make_float4(1.f));return;}
    constexpr int w=CausticSize;
    float v[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        const float* a=energy+i*w*w+at;
        v[i]=(a[-1]+a[1]+a[-w]+a[w]+a[0]*12.f)*(1.f/16.f);
    }
    dst[at]=pack(make_float4(v[0],v[1],v[2],v[3]));
}

__global__ void reduceCells(const uint2* src,uint2* dst,unsigned size) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    const unsigned stride=2*size;
    src+=2*(y*stride+x);
    using waterCaustics::unpack;
    dst[y*size+x]=pack((unpack(src[0])+unpack(src[1])+unpack(src[stride])+unpack(src[stride+1]))*.25f);
}
}

void projectCaustics(const zeno_water_device::Surface* surface,zeno_water_device::CausticMap map,
                     float spacing,float* scratch,uint2* texels) {
    using namespace zeno_water_device;
    constexpr unsigned n=CausticSize;
    constexpr dim3 block(16,16);
    constexpr dim3 grid(n/16,n/16);
    static_assert((n>>(CausticLevels-1))%16==0);
    auto check=[](cudaError_t result){
        if(result!=cudaSuccess)throw std::runtime_error(std::string("Water projection: ")+cudaGetErrorString(result));
    };
    check(cudaMemsetAsync(scratch,0,n*n*sizeof(float4),0));
    constexpr unsigned count=(n+Interior-1)/Interior;
    projectCells<<<dim3(count,count),block>>>(surface,map,spacing,scratch);
    check(cudaGetLastError());
    filterCells<<<grid,block>>>(scratch,texels);
    check(cudaGetLastError());
    for(unsigned level=1;level<CausticLevels;++level) {
        const unsigned size=n>>level;
        auto next=texels+4*size*size;
        reduceCells<<<dim3(size/16,size/16),block>>>(texels,next,size);
        check(cudaGetLastError());
        texels=next;
    }
}
} // namespace zeno::water
