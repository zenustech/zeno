#include "WaterQuery.h"
#include "WaterFFT.cuh"
#include "WaterSampling.h"
#include "WaterKelvin.cuh"
#include "WaterTimeline.cuh"
#include "WaterSwash.cuh"
#include <cufft.h>
#include <limits>
#include <cfloat>
#include <climits>

namespace zeno::water {
namespace {
using namespace zeno_water_device;

void check(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string("Water query: ")+cudaGetErrorString(e));
}
void check(cufftResult e) {
    if(e!=CUFFT_SUCCESS)throw std::runtime_error("Water query cuFFT: "+std::to_string(int(e)));
}
template<class T> struct Buffer {
    T* data=nullptr;
    size_t capacity=0;
    ~Buffer(){if(data)cudaFree(data);}
    void reserve(size_t n) {
        if(n<=capacity)return;
        T* next=nullptr;
        check(cudaMalloc(&next,n*sizeof(T)));
        if(data)cudaFree(data);
        data=next;capacity=n;
    }
};

__global__ void packVelocity(const float2* src,float4* field,unsigned count,unsigned stride,bool horizontal) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=stride)return;
    auto d=horizontal?src[stride+i]:make_float2(0.f,0.f);
    field[i]=make_float4(src[i].x/count,d.x/count,d.y/count,0.f);
}

__device__ bool contains(const Surface& s,float x,float z) {
    if(s.shore.lakeDepth)return lakeContains(s.shore,x,z);
    if(s.ocean.radius>0.f)return planetContains(s,x,z);
    if(s.ocean.width)return true;
    const float u=2.f*(x-s.center[0])/s.size[0],v=2.f*(z-s.center[2])/s.size[1];
    return s.ellipse?u*u+v*v<=1.f:fmaxf(fabsf(u),fabsf(v))<=1.f;
}

constexpr float rainStep=.0005f;
__global__ void query(Surface s,const float4* rates,const Probe* probes,Contact* contacts,unsigned n,bool rest,
                      Rain before,Rain after,float current,const float4* riverBed) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const auto target=probes[i];
    float x=target.x,z=target.z;
    if(!contains(s,x,z)) {
        contacts[i]={x,s.center[1],z,0,1,0,0,0,0,x,z,0,0};return;
    }
    const bool lateral=s.choppiness>0.f;
    Sample wave{};
    Horizontal d{};
    // Invert p = r + D(r). Near an overturn the Jacobian can be almost
    // singular. Retry with a fixed point step and retain the best residual.
    const float tol=2.e-5f+2.f*FLT_EPSILON*fmaxf(fabsf(x),fabsf(z));
    float best=FLT_MAX,bestX=x,bestZ=z;
    for(int step=0;step<9;++step) {
        d={};
        wave=sample(s,x,z,lateral?&d:nullptr);
        if((!lateral && !s.ocean.radius) || rest){best=0.f;break;}
        if(s.shore.cells)addShore(s.shore,x,z,wave,nullptr,nullptr,nullptr,&d);
        auto delta=make_float3(d.x,wave.height,d.z);
        if(s.ocean.radius>0.f)delta=planetFrame(planetUpAt(s,x,z),delta);
        const float ex=(x-target.x)+delta.x,ez=(z-target.z)+delta.z;
        const float err=ex*ex+ez*ez;
        if(err<best){best=err;bestX=x;bestZ=z;}
        if(err<=tol*tol)break;
        if(step==8) {
            x=bestX;z=bestZ;d={};wave=sample(s,x,z,&d);
            break;
        }
        const float a=1.f+d.xx,b=1.f+d.zz,det=a*b-d.xz*d.zx;
        if(det>.08f && err<=best) {
            x-=(b*ex-d.xz*ez)/det;z-=(a*ez-d.zx*ex)/det;
        } else {
            x=target.x-delta.x;z=target.z-delta.z;
        }
    }
    if(s.shore.cells && (lateral || s.ocean.radius>0.f) && !rest) {
        d={};wave=sample(s,x,z,&d);
    }
    Surface rate=s;rate.field=rates;rate.rain={};
    Horizontal speed{};
    const auto vy=sample<true>(rate,x,z,lateral?&speed:nullptr);
    float3 v=make_float3(speed.x,vy.height,speed.z);
    if(s.rain.density>0.f) {
        // The FFT rates contain only wind waves. Differentiate the same
        // disturbance at fixed rest coordinates, including at the loop seam.
        rate.rain=before;
        auto a=sampleRain<true>(rate,x,z);
        rate.rain=after;
        auto b=sampleRain<true>(rate,x,z);
        Sample dv{(b.height-a.height)/(2.f*rainStep),0.f,0.f};
        applyBoundary(s,x,z,dv,nullptr);
        v.y+=dv.height;
    }
    addInteraction(s,x,z,wave,&d,nullptr,nullptr,&v);
    d.slopes(wave.dx,wave.dz);
    const bool valid=best<=16.f*tol*tol && contains(s,x,z);
    float restY=s.center[1];
    if(s.shore.river.banks && valid) {
        // The query owns the entire solver atlas. Render banks retain only
        // the two rows of cross sections and never access these coordinates.
        const auto& g=s.shore;
        const unsigned m=g.size;
        const float u=(x-g.x)*g.scale,w=(z-g.z)*g.scale;
        const unsigned j=unsigned(u),l=unsigned(w);
        const auto* sections=g.river.banks+m;
        const auto* p=sections+m+l*m+j;
        const float f=u-j,b=w-l;
        restY+=(1-b)*((1-f)*p[0].x+f*p[1].x)+b*((1-f)*p[m].x+f*p[m+1].x);
        const float station=(1-b)*((1-f)*p[0].y+f*p[1].y)+b*((1-f)*p[m].y+f*p[m+1].y);
        const float t=__saturatef(station/sections[m-1].y)*(m-1);
        const unsigned k=min(unsigned(t),m-2);
        const auto a=sections[k],c=sections[k+1];
        const float dx=a.z+(t-k)*(c.z-a.z),dz=a.w+(t-k)*(c.w-a.w);
        const float speed=current*rsqrtf(fmaxf(dx*dx+dz*dz,1.e-8f));
        float vx=dx*speed,vz=dz*speed;
        if(riverBed) {
            const auto cell=shore::riverbank::at({riverBed,m},u,w);
            vx=cell.y*current;vz=cell.z*current;
        }
        v.x+=vx;v.z+=vz;
        v.y+=vx*wave.dx+vz*wave.dz;
    }
    const float inv=rsqrtf(1.f+wave.dx*wave.dx+wave.dz*wave.dz);
    auto normal=make_float3(-wave.dx*inv,inv,-wave.dz*inv);
    auto delta=make_float3(d.x,wave.height,d.z);
    if(s.ocean.radius>0.f) {
        const auto up=planetUpAt(s,x,z);
        normal=planetFrame(up,normal);
        v=planetFrame(up,v);
        delta=planetFrame(up,delta);
        delta.y+=planetRise(s.ocean.radius,up);
    }
    contacts[i]={x+delta.x,s.center[1]+delta.y,z+delta.z,normal.x,normal.y,normal.z,
                 v.x,v.y,v.z,x,z,sqrtf(best),int(valid),restY};
}
} // namespace

struct QueryField::Impl {
    Settings key;
    spectrum::Moments variance{};
    cudaStream_t stream=nullptr;
    cufftHandle plan=0;
    Buffer<float2> initial,work;
    Buffer<float4> field;
    shore::Swash swash;
    flow::Timeline interaction;
    Buffer<unsigned char> currents;
    Buffer<float4> bathymetry,surf;
    std::array<Buffer<float>,MaxWakes> wakeHeights;
    std::array<kelvin::Cache,MaxWakes> wakes;
    Buffer<Probe> input;
    Buffer<Contact> output;
    float lastTime=std::numeric_limits<float>::quiet_NaN(),lastLoop=0.f;
    bool horizontal=false;
    ~Impl() {
        if(stream)cudaStreamSynchronize(stream);
        if(plan)cufftDestroy(plan);
        if(stream)cudaStreamDestroy(stream);
    }
    bool matches(const Settings& s) const {
        return key.sea==s.sea && key.amplitude==s.amplitude && key.period==s.period &&
               key.depth==s.depth && key.windSpeed==s.windSpeed && key.wind==s.wind &&
               key.seed==s.seed && key.cascades==s.cascades && key.resolution==s.resolution &&
               (key.choppiness>0.f)==(s.choppiness>0.f);
    }
    void initialize(const Settings& s) {
        key=s;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        const auto n=s.resolution,count=n*n,total=count*s.cascades;
        std::vector<float2> src(total);
        spectrum::generate(s,src.data(),variance);
        horizontal=fft::strength(variance,s.choppiness)>0.f;
        const int planes=horizontal?6:4;
        initial.reserve(total);work.reserve(total*planes);field.reserve(total*(horizontal?3:2));
        check(cudaMemcpyAsync(initial.data,src.data(),total*sizeof(float2),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        int dims[2]{int(n),int(n)};
        check(cufftPlanMany(&plan,2,dims,nullptr,1,int(count),nullptr,1,int(count),CUFFT_C2C,planes*s.cascades));
        check(cufftSetStream(plan,stream));
    }
    void evaluate(const Settings& s,const Probe* probes,Contact* results,unsigned n,bool rest) {
        const unsigned count=s.resolution*s.resolution,total=count*s.cascades;
        input.reserve(n);output.reserve(n);
        auto rates=field.data+total*(horizontal?2:1);
        if(lastTime!=s.time || lastLoop!=s.loopDuration) {
            fft::evolve<true><<<dim3((count+255)/256,s.cascades),256,0,stream>>>(
                initial.data,work.data,s.resolution,s.period,s.depth,s.time,s.loopDuration,horizontal);
            check(cudaGetLastError());
            check(cufftExecC2C(plan,work.data,work.data,CUFFT_INVERSE));
            fft::packField<<<(total+255)/256,256,0,stream>>>(work.data,field.data,count,total,horizontal);
            packVelocity<<<(total+255)/256,256,0,stream>>>(work.data+total*(horizontal?4:3),rates,count,total,horizontal);
            check(cudaGetLastError());
        }
        Surface surface{};
        std::copy(s.center.begin(),s.center.end(),surface.center);
        std::copy(s.size.begin(),s.size.end(),surface.size);
        surface.field=field.data;surface.period=s.period;surface.amplitude=s.rmsHeight();
        surface.rain=s.rainField();
        surface.choppiness=fft::strength(variance,s.choppiness);surface.boundaryWidth=s.boundaryWidth;
        surface.resolution=s.resolution;surface.cascades=s.cascades;surface.ellipse=s.ellipse;
        surface.ocean.width=s.infinite?1.f:0.f;
        surface.ocean.radius=s.planetRadius;
        if(!s.shore.file.empty()) {
            swash.prepare(s,[&](size_t count) {
                bathymetry.reserve(count);
                return bathymetry.data;
            },stream);
            surf.reserve(swash.pixels()+(s.shore.bounded()?(swash.pixels()+3)/4:0));
            surface.shore=swash.update(s,surf.data,nullptr,stream);
            check(cudaGetLastError());
        }
        surface.wakeCount=unsigned(s.wakes.size());
        const auto frame=interaction.plan(s);
        if(frame.mask) {
            currents.reserve(flow::workspaceBytes(false,s.localFlip));
            surface.flow=interaction.update(frame,currents.data,nullptr,stream);
        } else interaction={};
        for(unsigned i=0;i<surface.wakeCount;++i) {
            auto& source=surface.wakes[i];
            source.wake=s.wakes[i];
            if(!kelvin::moving(source.wake))continue;
            wakeHeights[i].reserve(WakeCols*WakeRows);
            source.grid=wakes[i].update(s,source.wake,wakeHeights[i].data,stream);
        }
        check(cudaMemcpyAsync(input.data,probes,n*sizeof(Probe),cudaMemcpyHostToDevice,stream));
        query<<<(n+127)/128,128,0,stream>>>(surface,rates,input.data,output.data,n,rest,
                                           s.rainField(-rainStep),s.rainField(rainStep),s.shore.current,
                                           s.shore.riverBlocks && s.shore.height>0.f?swash.terrain:nullptr);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(results,output.data,n*sizeof(Contact),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        lastTime=s.time;lastLoop=s.loopDuration;
    }
};
QueryField::QueryField()=default;
QueryField::~QueryField()=default;

std::vector<Contact> QueryField::evaluate(Settings s,const std::vector<Probe>& probes,bool rest) {
    validateField(s);s.wrapTime();
    if(probes.empty())return {};
    if(probes.size()>UINT_MAX-127)throw std::runtime_error("Too many water probes");
    for(auto p:probes)if(!std::isfinite(p.x)||!std::isfinite(p.z))throw std::runtime_error("Nonfinite water probe");
    if(!impl || !impl->matches(s)) {
        impl.reset();
        auto next=std::make_unique<Impl>();next->initialize(s);impl=std::move(next);
    }
    std::vector<Contact> results(probes.size());
    impl->evaluate(s,probes.data(),results.data(),unsigned(probes.size()),rest);
    return results;
}
}
