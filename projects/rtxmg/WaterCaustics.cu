#include "WaterScene.h"
#include <sutil/vec_math.h>
#include "WaterSampling.h"
#include "../../zenovis/xinxinoptix/WaterCaustics.h"
#include <stdexcept>
#include <cuda_fp16.h>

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
template<bool Reflect=false>
__device__ __forceinline__ float4 opticalWave(const Surface& s,float2 q,float variance,float* clear=nullptr) {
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
    const auto rain=sampleRain(s,q.x,q.y,variance);
    wave.height+=rain.height;wave.dx+=rain.dx;wave.dz+=rain.dz;
    float rim=1.f;
    applyBoundary(s,q.x,q.y,wave,chop?&d:nullptr,Reflect?&rim:nullptr);
    if constexpr(Reflect) {
        // Use the same rest coordinates, combined foam coverage and moving
        // shoreline as the visible water. Only clear liquid focuses the light.
        const float2 phase=make_float2(q.x-s.center[0],q.y-s.center[2])/s.period;
        SlopeFilter guide{};
        guide.pixelVariance=variance;
        float foam=chop?foamMask(s,d,phase,rim,wave,&guide):0.f;
        float air=0.f;
        float liquid=1.f;
        if(foam>0.f || s.shore.cells || s.wakeCount || s.flow.cells || s.ice.amount>0.f)
            liquid=addInteraction(s,q.x,q.y,wave,&d,&foam,&guide,nullptr,&air);
        *clear=liquid*__saturatef(1.f-foam-.5f*air);
        const auto& shore=s.shore;
        if(shore.lakeDepth && !lakeContains(shore,q.x,q.y))*clear=0.f;
        if(shore.contact) {
            const float x=(q.x-shore.x)*shore.scale,z=(q.y-shore.z)*shore.scale;
            if(x>=0.f && z>=0.f && x<shore.size-1 && z<shore.size-1) {
                const unsigned i=unsigned(x),j=unsigned(z);
                const auto* c=shore.contact+j*shore.size+i;
                const auto* w=shore.cells+j*shore.size+i;
                // WaterShore's incident gain bottoms out at 1 - .78 on
                // exposed terrain. Fade the last part of the breaker band
                // and exclude the solver's thin swash film, even on wet sand.
                auto support=[&](unsigned k) {
                    const float film=float((c[k].x>>16)&255u)*(1.f/255.f);
                    return (1.f-film)*waterCaustics::ramp((w[k].y-.22f)/.08f);
                };
                const float a=x-i,b=z-j;
                *clear*=(1.f-b)*((1.f-a)*support(0)+a*support(1))+
                         b*((1.f-a)*support(shore.size)+a*support(shore.size+1));
            }
        }
    } else if(s.shore.cells || s.wakeCount || s.flow.cells || s.ice.amount>0.f)addInteraction(s,q.x,q.y,wave,&d);
    if(chop)d.slopes(wave.dx,wave.dz);
    return make_float4(-wave.dx,1.f,-wave.dz,wave.height);
}

// One sample per global corner, including the one-cell filter and the
// adjacent quad. Neighboring 13 x 13 tiles otherwise repeat their halos.
constexpr unsigned WaveSide=CausticSize+3;

template<bool Reflect>
__device__ __forceinline__ float4 opticalSample(const Surface& s,float2 q,float variance) {
    float3 d=make_float3(0.f),n;
    if(s.choppiness>0.f)waterCaustics::WaveField{s,variance}(q,d,n);
    float clear=1.f;
    float4 a=opticalWave<Reflect>(s,q-make_float2(d.x,d.z),variance,&clear);
    // Unnormalized normals always have unit Y. Keep optical coverage here.
    a.y=clear;
    return a;
}

__global__ void opticalGrid(const Surface* surface,CausticMap map,float spacing,float4* samples) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=WaveSide || y>=WaveSide)return;
    const float2 q=map.origin+make_float2(float(x)-1.f,float(y)-1.f)*map.pitch;
    samples[y*WaveSide+x]=opticalSample<true>(*surface,q,spacing*spacing*.125f);
}

// Share wave queries among neighboring cells. Filtering the normal before
// refraction suppresses striping at FFT texel boundaries that cannot be
// removed by filtering the final illumination alone.
constexpr unsigned Tile=16;
constexpr unsigned Interior=Tile-3;
template<bool Cached>
__global__ void projectCells(const Surface* surface,CausticMap map,float spacing,float* energy,const float4* samples) {
    const int i=threadIdx.x,j=threadIdx.y;
    const int x=int(blockIdx.x*Interior)+i-1,y=int(blockIdx.y*Interior)+j-1;
    const float2 uv=make_float2(float(x),float(y));
    const float2 q=map.origin+uv*map.pitch;
    __shared__ float4 rows[Tile][Tile],cols[Tile][Tile];
    // Emit at equal areas in displaced space. Moving vertices horizontally
    // on flat water must not focus the light.
    if constexpr(Cached) {
        const auto ix=min(unsigned(x+1),WaveSide-1),iy=min(unsigned(y+1),WaveSide-1);
        float4 a=samples[iy*WaveSide+ix];
        a.y=1.f;
        rows[j][i]=a;
    } else rows[j][i]=opticalSample<false>(*surface,q,spacing*spacing*.125f);
    __syncthreads();
    if(i>0 && i<Tile-1)
        cols[j][i]=.5f*rows[j][i]+.25f*(rows[j][i-1]+rows[j][i+1]);
    __syncthreads();
    if(i>0 && i<Tile-1 && j>0 && j<Tile-1)
        rows[j][i]=.5f*cols[j][i]+.25f*(cols[j-1][i]+cols[j+1][i]);
    __syncthreads();
    if(i<1 || j<1 || i>int(Interior) || j>int(Interior) || x>=int(CausticSize) || y>=int(CausticSize))return;
    if(surface->shore.lakeDepth && !lakeContains(surface->shore,q.x,q.y))return;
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

// Sample the same displaced optical surface used for refraction. Store the
// reflected direction as horizontal displacement per unit vertical travel.
template<bool Cached>
__global__ void reflectedRays(const Surface* surface,ReflectionField f,ushort4* out,
                              const float4* samples,float2 origin,float pitch) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=f.width || y>=f.height)return;
    const auto& s=*surface;
    const float2 p=f.origin+make_float2(float(x),float(y))*f.pitch;
    const float radius=f.pitch;
    const waterCaustics::WaveField field{s,radius*radius*.5f};
    const float2 q=p+make_float2(s.center[0],s.center[2]);
    float4 a;
    if constexpr(Cached) {
        // Check the exact world positions too. Large coordinates or a
        // transformed pool can move sample centers off the shared lattice.
        const float2 uv=(q-origin)/pitch;
        const float2 id=make_float2(rintf(uv.x),rintf(uv.y));
        const float2 point=origin+id*pitch;
        if(id.x>=-1.f && id.y>=-1.f && id.x<=CausticSize+1 && id.y<=CausticSize+1 &&
           point.x==q.x && point.y==q.y) {
            a=samples[unsigned(id.y+1.f)*WaveSide+unsigned(id.x+1.f)];
        } else a=opticalSample<true>(s,q,field.variance);
    } else a=opticalSample<true>(s,q,field.variance);
    const float clear=a.y;
    const float3 n=normalize(make_float3(a.x,1.f,a.z));
    const float ci=fminf(1.f,fmaxf(0.f,dot(f.light,n)));
    const float3 r=2.f*ci*n-f.light;
    const float inv=1.f/fmaxf(.10f,r.y);
    const float b=1.f-ci;
    const float fresnel=f.f0+(1.f-f.f0)*b*b*b*b*b;
    const float weight=clear*field.coverage(q,radius)*ci*fresnel*waterCaustics::ramp((r.y-.04f)*8.f);
    out[y*f.width+x]=make_ushort4(__half_as_ushort(__float2half(r.x*inv)),
        __half_as_ushort(__float2half(r.z*inv)),__half_as_ushort(__float2half(a.w)),
        __half_as_ushort(__float2half(weight)));
}

// A caustic is a many-to-one map. March through horizontal planes in
// coordinates moving with the reflected ray of a level patch. This removes
// most of the parallax between layers, even at low light elevations.
// Deposit flux and its first moments. Two crossing beams add their energies
// while their weighted direction supplies one visibility test per receiver.
__device__ __forceinline__ void deposit(float4* dst,float4 moment,float w) {
    atomicAdd(&dst->x,w*moment.x);
    atomicAdd(&dst->y,w*moment.y);
    atomicAdd(&dst->z,w*moment.z);
    atomicAdd(&dst->w,w*moment.w);
}

// Keep the optical grid at full resolution. A flux pixel integrates four
// source cells. Bilinear deposits conserve flux through pixel edges, while
// the finer surface remains available for the receiver's differential solve.
constexpr unsigned reflectionBlock=16;
constexpr unsigned reflectionHalo=10;
constexpr unsigned tileSide=reflectionBlock/2+2*reflectionHalo;
constexpr unsigned tileCells=tileSide*tileSide;

__device__ __forceinline__ void projectReflection(ReflectionField f,float baseHeight,float4* plane,
                                                   float* tile,unsigned left,unsigned top) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=f.width || y>=f.height)return;
    const ushort4 r=f.rays[y*f.width+x];
    const float weight=.25f*__half2float(__ushort_as_half(r.w));
    if(!(weight>0.f))return;
    const float2 slope=make_float2(__half2float(__ushort_as_half(r.x)),__half2float(__ushort_as_half(r.y)));
    const float elevation=__half2float(__ushort_as_half(r.z));
    const float h=baseHeight+blockIdx.z*f.layerStep;
    const float2 shear=make_float2(f.light.x,f.light.z)*(h/f.light.y);
    const float2 p=(make_float2(x-.5f,y-.5f)+(slope*(h-elevation)+shear)/f.pitch)*.5f;
    const unsigned width=f.width/2,height=f.height/2;
    if(!(p.x>=0.f && p.y>=0.f && p.x<width-1 && p.y<height-1))return;
    const unsigned i=unsigned(p.x),j=unsigned(p.y);
    const float dx=p.x-i,dy=p.y-j;
    // Unsigned differences also reject hits to the left or above the tile.
    // Keep a footprint together, including both taps along each dimension.
    const float4 flux=make_float4(slope.x,slope.y,elevation,1.f)*weight;
    const auto splat=[&](unsigned stride,auto add) {
        add(0,(1.f-dx)*(1.f-dy));
        add(1,dx*(1.f-dy));
        add(stride,(1.f-dx)*dy);
        add(stride+1,dx*dy);
    };
    if(i-left<tileSide-1 && j-top<tileSide-1) {
        // Separate channels keep adjacent deposits on different shared banks.
        float* cell=tile+(j-top)*tileSide+(i-left);
        splat(tileSide,[&](unsigned offset,float w) {
            atomicAdd(cell+offset,flux.x*w);
            atomicAdd(cell+offset+tileCells,flux.y*w);
            atomicAdd(cell+offset+2*tileCells,flux.z*w);
            atomicAdd(cell+offset+3*tileCells,flux.w*w);
        });
    } else {
        float4* cell=plane+(blockIdx.z*height+j)*width+i;
        splat(width,[&](unsigned offset,float w){deposit(cell+offset,flux,w);});
    }
}

// Most rays stay near their source in the sheared grid. Reduce their
// moments locally before merging overlapping tiles. Steep rays bypass
// the tile entirely, so the halo size only affects performance.
__global__ void accumulateReflections(ReflectionField f,float baseHeight,float4* plane) {
    constexpr unsigned threads=reflectionBlock*reflectionBlock;
    __shared__ float tile[4*tileCells];
    const unsigned tid=threadIdx.y*reflectionBlock+threadIdx.x;
    const unsigned left=blockIdx.x*(reflectionBlock/2)-reflectionHalo;
    const unsigned top=blockIdx.y*(reflectionBlock/2)-reflectionHalo;
    for(unsigned i=tid;i<4*tileCells;i+=threads)tile[i]=0.f;
    __syncthreads();
    projectReflection(f,baseHeight,plane,tile,left,top);
    __syncthreads();
    for(unsigned i=tid;i<tileCells;i+=threads) {
        const float w=tile[i+3*tileCells];
        if(w>0.f) {
            const float4 flux=make_float4(tile[i],tile[i+tileCells],tile[i+2*tileCells],w);
            // Only valid, in-bounds footprints can contribute positive flux.
            const unsigned x=left+i%tileSide,y=top+i/tileSide;
            deposit(plane+(blockIdx.z*(f.height/2)+y)*(f.width/2)+x,flux,1.f);
        }
    }
}

__global__ void storeReflections(ReflectionField f,float h,const float4* plane,ushort4* layer) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    const unsigned width=f.width/2,height=f.height/2;
    if(x>=width || y>=height)return;
    h+=blockIdx.z*f.layerStep;
    const unsigned index=(blockIdx.z*height+y)*width+x;
    const float4* cell=plane+index;
    float4 value=*cell;
    // Project the finite disk and the roughness lobe into this plane.
    // The width along the projected light expands faster at grazing angles.
    const float alpha=f.roughness*f.roughness;
    const float var=.25f*f.angularRadius*f.angularRadius+2.f*alpha*alpha;
    const float s=h/(2.f*f.pitch*f.light.y);
    const float sigma2=var*s*s;
    const float2 slope=make_float2(f.light.x,f.light.z)/f.light.y;
    const float major=sigma2*(1.f+dot(slope,slope));
    if(x && x+1<width && y && y+1<height) {
        const int row=int(width);
        // A normalized compact kernel preserves constant fields. Once a
        // lobe is much broader than the grid, leave it to ordinary lighting.
        const float wx=fminf(.32f,.055f+.45f*sigma2*(1.f+slope.x*slope.x));
        const float wy=fminf(.32f,.055f+.45f*sigma2*(1.f+slope.y*slope.y));
        const auto horizontal=[&](int i) {
            return (1.f-2.f*wx)*cell[i]+wx*(cell[i-1]+cell[i+1]);
        };
        value=(1.f-2.f*wy)*horizontal(0)+wy*(horizontal(-row)+horizontal(row));
    }
    value*=1.f/(1.f+.13f*major);
    layer[index]=make_ushort4(__half_as_ushort(__float2half(value.x)),
        __half_as_ushort(__float2half(value.y)),__half_as_ushort(__float2half(value.z)),
        __half_as_ushort(__float2half(value.w)));
}
}

// The frame buffer and displayed linear result are bottom-up. RR depth is
// top-down. Reconstruct at unjittered pixel centers on the same depth sheet.
static __global__ void resolveReflections(const uchar4* layer,const float* depth,float3* output,
                                          unsigned width,unsigned height,float2 jitter) {
    const unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=width || y>=height)return;
    const int i=int(y*width+x);
    const int sx=jitter.x>0.f?-1:1,sy=jitter.y>0.f?-1:1;
    const int dx=x+sx<width?sx:0;
    const int dy=y+sy<height?sy*int(width):0;
    const uchar4 a=layer[i],b=layer[i+dx],c=layer[i+dy],d=layer[i+dx+dy];
    if(!(a.w|b.w|c.w|d.w))return;
    const int j=int((height-1-y)*width+x);
    const float z=depth[j];
    const float limit=fmaxf(.0001f,.005f*z);
    const auto tap=[&](int k){return fabsf(depth[k]-z)<limit?1.f:0.f;};
    const float u=fabsf(jitter.x),v=fabsf(jitter.y);
    const float wa=(1.f-u)*(1.f-v),wb=u*(1.f-v)*tap(j+dx);
    const float wc=(1.f-u)*v*tap(j-dy),wd=u*v*tap(j+dx-dy);
    const float3 light=unpackReflection(a)*wa+unpackReflection(b)*wb+
                       unpackReflection(c)*wc+unpackReflection(d)*wd;
    output[i]+=light/(wa+wb+wc+wd);
}
void compositeReflections(const uchar4* layer,const float* depth,float3* output,
                          unsigned width,unsigned height,float2 jitter) {
    const dim3 grid((width+31)/32,(height+7)/8);
    resolveReflections<<<grid,dim3(32,8)>>>(layer,depth,output,width,height,jitter);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess)throw std::runtime_error(std::string("Water reconstruction: ")+cudaGetErrorString(error));
}

static void buildReflectionField(const Surface* surface,ReflectionField field,ushort4* out,float* scratch,
                                 const float4* samples,CausticMap map) {
    constexpr unsigned side=reflectionBlock;
    const dim3 grid((field.width+side-1)/side,(field.height+side-1)/side);
    const dim3 block(side,side);
    const unsigned cells=field.width*field.height;
    auto plane=reinterpret_cast<float4*>(scratch);
    auto check=[](cudaError_t error) {
        if(error!=cudaSuccess)throw std::runtime_error(std::string("Water reflection: ")+cudaGetErrorString(error));
    };
    if(samples)reflectedRays<true><<<grid,block>>>(surface,field,out,samples,map.origin,map.pitch);
    else reflectedRays<false><<<grid,block>>>(surface,field,out,nullptr,{},0.f);
    check(cudaGetLastError());
    // Four quarter-sized planes fit in the existing refraction scratch.
    const unsigned pixels=cells/4;
    for(unsigned layer=0;layer<field.layers;layer+=4) {
        const unsigned count=std::min(4u,field.layers-layer);
        const float height=layer*field.layerStep;
        check(cudaMemsetAsync(plane,0,count*pixels*sizeof(float4),0));
        const dim3 source(grid.x,grid.y,count),target((grid.x+1)/2,(grid.y+1)/2,count);
        accumulateReflections<<<source,block>>>(field,height,plane);
        storeReflections<<<target,block>>>(field,height,plane,out+cells+layer*pixels);
        check(cudaGetLastError());
    }
}

static void projectCaustics(const Surface* surface,CausticMap map,float spacing,float* scratch,
                            uint2* texels,const float4* samples) {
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
    if(samples)projectCells<true><<<dim3(count,count),block>>>(surface,map,spacing,scratch,samples);
    else projectCells<false><<<dim3(count,count),block>>>(surface,map,spacing,scratch,nullptr);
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

void projectWaterLight(const Surface* surface,CausticMap map,float spacing,uint2* texels,
                       ReflectionField field,ushort4* rays,float* scratch,bool wavesOnly) {
    const unsigned cells=field.width*field.height;
    float4* samples=nullptr;
    // Variances must agree: spacing^2/8 for refraction, pitch^2/2 for reflection.
    // An even width and height keep the float4 work area naturally aligned.
    if(wavesOnly && texels && rays && field.pitch==map.pitch && spacing==2.f*map.pitch &&
       (field.texels()-cells)*sizeof(ushort4)>=WaveSide*WaveSide*sizeof(float4)) {
        // The reflection layers start after the ray slice. They are not
        // written until both consumers have finished on the same stream.
        samples=reinterpret_cast<float4*>(rays+cells);
        constexpr unsigned extent=(WaveSide+15)/16;
        opticalGrid<<<dim3(extent,extent),dim3(16,16)>>>(surface,map,spacing,samples);
        const auto error=cudaGetLastError();
        if(error!=cudaSuccess)throw std::runtime_error(std::string("Water optical grid: ")+cudaGetErrorString(error));
    }
    if(texels)projectCaustics(surface,map,spacing,scratch,texels,samples);
    if(rays)buildReflectionField(surface,field,rays,scratch,samples,map);
}
} // namespace zeno::water
