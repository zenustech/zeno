#include "WaterSurface.h"
#include "WaterOcean.h"
#include "../../zenovis/xinxinoptix/SurfaceMotion.h"
#include "WaterTessellation.h"
#include "WaterSampling.h"
#include "ClusterRuntime.h"
#include "AllocatorBudget.h"
#include "OtkGeometryPool.h"
#include "ScenePlacements.h"
#include <optix_stubs.h>
#include <cufft.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace zeno::water {
bool Settings::operator==(const Settings& b) const {
    return std::tie(center,size,wind,amplitude,choppiness,foamThreshold,foamLifetime,period,windSpeed,depth,time,loopDuration,edgePixels,boundaryWidth,resolution,seed,maxClusters,ellipse,infinite,stabilizeRR,cascades,sbt,clusterIdBase,objectToGeometry,poolToWorld,instanceTransforms)==
        std::tie(b.center,b.size,b.wind,b.amplitude,b.choppiness,b.foamThreshold,b.foamLifetime,b.period,b.windSpeed,b.depth,b.time,b.loopDuration,b.edgePixels,b.boundaryWidth,b.resolution,b.seed,b.maxClusters,b.ellipse,b.infinite,b.stabilizeRR,b.cascades,b.sbt,b.clusterIdBase,b.objectToGeometry,b.poolToWorld,b.instanceTransforms);
}
void validate(const Settings& s) {
    if(!mega::visible(s.objectToGeometry))throw std::runtime_error("Water transform must be nonsingular");
    if(!mega::visible(s.poolToWorld))throw std::runtime_error("Water pool transform must be nonsingular");
    for(const auto& m:s.instanceTransforms)if(!mega::visible(m))throw std::runtime_error("Water instance transform must be nonsingular");
    if(s.clusterIdBase%zeno_water_device::ObjectClusterSpan || s.clusterIdBase/zeno_water_device::ObjectClusterSpan>=zeno_water_device::MaxSceneSurfaces)
        throw std::runtime_error("Invalid water cluster namespace");
    for(float v:s.center)if(!std::isfinite(v))throw std::runtime_error("Water center must be finite");
    for(float v:s.size)if(!std::isfinite(v)||v<=0)throw std::runtime_error("Water dimensions must be positive");
    for(float v:s.wind)if(!std::isfinite(v))throw std::runtime_error("Water wind direction must be finite");
    if(!std::isfinite(s.time)||!std::isfinite(s.loopDuration)||s.loopDuration<0||!std::isfinite(s.amplitude)||s.amplitude<0||s.amplitude>100||
       !std::isfinite(s.choppiness)||s.choppiness<0.f||s.choppiness>2.f||
       !std::isfinite(s.foamThreshold)||s.foamThreshold<0.f||s.foamThreshold>1.f||
       !std::isfinite(s.foamLifetime)||s.foamLifetime<0.f||
       !std::isfinite(s.period)||s.period<=0||!std::isfinite(s.depth)||s.depth<=0||
       !std::isfinite(s.windSpeed)||s.windSpeed<0||s.windSpeed>100||
       !std::isfinite(s.edgePixels)||s.edgePixels<=0||!std::isfinite(s.boundaryWidth)||s.boundaryWidth<0)
        throw std::runtime_error("Invalid water spectrum or tessellation parameter");
    if(s.resolution<32||s.resolution>2048||(s.resolution&(s.resolution-1))||!s.maxClusters||s.maxClusters>65536||s.ellipse>1)
        throw std::runtime_error("Water requires a power-of-two FFT from 32 to 2048, 1..65536 clusters, and a rectangle/ellipse footprint");
    if(!s.cascades || s.cascades>zeno_water_device::MaxCascades)
        throw std::runtime_error("Invalid water FFT cascade count");
}
namespace {
using Clock=std::chrono::steady_clock;
using namespace zeno_water_device;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("Water CUDA: ")+cudaGetErrorString(e));}
void check(OptixResult e){if(e!=OPTIX_SUCCESS)throw std::runtime_error("Water OptiX: "+std::to_string(int(e)));}
void fftCheck(cufftResult e){if(e!=CUFFT_SUCCESS)throw std::runtime_error("Water cuFFT: "+std::to_string(int(e)));}
template<class T>T* ptr(CUdeviceptr p){return reinterpret_cast<T*>(p);}
struct Buffer {
    CUdeviceptr p=0;size_t bytes=0;
    std::shared_ptr<zeno::gpu_memory::OtkGeometryPool> owner;
    bool dedicatedScratch=false;
    explicit Buffer(bool scratch=false):dedicatedScratch(scratch){}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(p && owner)owner->releaseDrained(p,bytes);else if(p)cudaFree(ptr<void>(p));}
    void reserve(size_t n,cudaStream_t stream) {
        if(n<=bytes)return;
        const auto capacity=zeno::gpu_memory::allocationCapacity(n);
        if(p){if(owner)owner->release(p,bytes,stream);else check(cudaFreeAsync(ptr<void>(p),stream));p=0;bytes=0;}
        if(zeno::gpu_memory::useOtkGeometryPool(zeno::gpu_memory::GeometryPoolKind::Water)) {
            if(!owner)owner=zeno::gpu_memory::defaultOtkGeometryPool(stream,dedicatedScratch);
            p=owner->allocate(capacity,stream);bytes=capacity;owner->trim(0);return;
        }
        void* next=nullptr;check(cudaMallocAsync(&next,capacity,stream));
        p=reinterpret_cast<CUdeviceptr>(next);bytes=capacity;
    }
    void release(cudaStream_t stream) {
        if(p && owner){owner->release(p,bytes,stream);owner->trim(0);}else if(p)check(cudaFreeAsync(ptr<void>(p),stream));p=0;bytes=0;
    }
};
struct Event {
    cudaEvent_t event{};
    explicit Event(bool timing=false){check(cudaEventCreateWithFlags(&event,timing?cudaEventDefault:cudaEventDisableTiming));}
    ~Event(){if(event)cudaEventDestroy(event);}
    void record(cudaStream_t stream){check(cudaEventRecord(event,stream));}
};
template<class T>struct Pinned {
    T* data=nullptr;size_t capacity=0;
    ~Pinned(){if(data)cudaFreeHost(data);}
    void reserve(size_t n){if(n<=capacity)return;if(data)check(cudaFreeHost(data));check(cudaHostAlloc(reinterpret_cast<void**>(&data),n*sizeof(T),cudaHostAllocDefault));capacity=n;}
};
uint32_t hash(uint32_t v){v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);}
double uniform(uint32_t v){return (double(hash(v))+.5)/4294967296.;}
bool sameSpectrum(const Settings& a,const Settings& b) {
    return a.amplitude==b.amplitude && (a.choppiness>0.f)==(b.choppiness>0.f) &&
        (a.foamLifetime>0.f)==(b.foamLifetime>0.f) && a.period==b.period && a.windSpeed==b.windSpeed && a.wind==b.wind &&
        a.depth==b.depth && a.resolution==b.resolution && a.seed==b.seed && a.cascades==b.cascades;
}
bool sameTopology(const Settings& a,const Settings& b) {
    // The ocean selector uses the spectrum's slope and curvature. Advancing
    // wave time alone still allows both kinds of water to reuse the cut.
    return a.choppiness==b.choppiness && a.infinite==b.infinite && (!a.infinite || sameSpectrum(a,b)) &&
        std::tie(a.center,a.size,a.amplitude,a.edgePixels,a.maxClusters,a.ellipse,a.objectToGeometry,a.poolToWorld,a.instanceTransforms)==
        std::tie(b.center,b.size,b.amplitude,b.edgePixels,b.maxClusters,b.ellipse,b.objectToGeometry,b.poolToWorld,b.instanceTransforms);
}
// The upper transition of one band is the complement of the lower
// transition of the next, expressed in cycles per local FFT domain.
double bandWeight(double cycles,unsigned n,unsigned band,unsigned bands) {
    if(bands==1)return 1.;
    auto highPass=[](double ratio) {
        const double t=std::clamp((ratio-.75)*2.,0.,1.);
        return t*t*(3.-2.*t);
    };
    const double crossover=n*.25; // four samples per wavelength
    const double low=band?highPass(cycles*CascadeRatio/crossover):1.;
    return low*(1.-highPass(cycles/crossover));
}
struct Spectrum {
    Settings settings;
    std::array<float3,MaxCascades> variance{};
    // Keep the RMS horizontal strain below 1/6. This limits the risk of
    // overturned triangles without changing wave height or clipping crests.
    float strength(float requested) const {
        float slope2=0.f;
        for(const auto& band:variance)slope2+=band.y;
        return slope2>0.f?std::min(requested,1.f/(6.f*std::sqrt(slope2))):0.f;
    }
    Buffer initial,workspace;
    size_t transformBytes=0;
    Pinned<cufftComplex> source;
    cufftHandle plan=0;
    ~Spectrum(){if(plan)cufftDestroy(plan);}
    void initialize(const Settings& s,cudaStream_t stream) {
        settings=s;const uint32_t n=s.resolution;const size_t count=size_t(n)*n;
        const size_t total=count*s.cascades;
        source.reserve(total);std::vector<double> power(total);
        const double windLength=std::hypot(s.wind[0],s.wind[1]);
        const double wx=windLength>0?s.wind[0]/windLength:1.,wz=windLength>0?s.wind[1]/windLength:0.;
        const double L=double(s.windSpeed)*s.windSpeed/9.81;
        double energy=0;
        std::array<double3,MaxCascades> moments{};
        for(uint32_t band=0,scale=1;band<s.cascades;++band,scale*=CascadeRatio) {
            const double period=double(s.period)/scale;
            auto& m=moments[band];
            for(uint32_t y=0;y<n;++y)for(uint32_t x=0;x<n;++x) {
                const double fx=x<=n/2?int(x):int(x)-int(n),fz=y<=n/2?int(y):int(y)-int(n);
                const double weight=bandWeight(std::sqrt(fx*fx+fz*fz),n,band,s.cascades);
                if(!weight)continue;
                const double kx=2.*3.14159265358979323846*fx/period;
                const double kz=2.*3.14159265358979323846*fz/period;
                const double k2=kx*kx+kz*kz;
                const double directional=k2>0?std::pow((kx*wx+kz*wz)/std::sqrt(k2),2):0;
                const double density=k2>0 && L>0?std::exp(-1./(k2*L*L))*directional*std::exp(-k2*.0004)/(k2*k2):0.;
                // Integrate using each frequency cell's relative area dk^2.
                // Normalize once so amplitude is the RMS height of the sum.
                const double p=density*weight*scale*scale;
                power[band*count+size_t(y)*n+x]=p;
                m.x+=p;m.y+=p*k2;m.z+=p*k2*k2;
            }
            energy+=m.x;
        }
        const double gain=energy>0?double(s.amplitude)*s.amplitude/energy:0;
        for(unsigned band=0;band<s.cascades;++band) {
            const auto m=moments[band];
            variance[band]={float(gain*m.x),float(gain*m.y),float(gain*m.z)};
        }
        const double normalization=energy>0?double(s.amplitude)*count/std::sqrt(2.*energy):0;
        for(uint32_t i=0;i<total;++i) {
            if(!power[i]){source.data[i]={0,0};continue;}
            const double radius=std::sqrt(-2.*std::log(uniform(i*2+s.seed)));
            const double angle=6.28318530717958647692*uniform(i*2+s.seed+1);
            const double scale=normalization*std::sqrt(power[i]*.5);
            source.data[i]={float(radius*std::cos(angle)*scale),float(radius*std::sin(angle)*scale)};
        }
        initial.reserve(total*sizeof(cufftComplex),stream);
        const unsigned planes=s.choppiness>0.f?(s.foamLifetime>0.f?6:4):3;
        transformBytes=planes*total*sizeof(cufftComplex);
        check(cudaMemcpyAsync(ptr<void>(initial.p),source.data,total*sizeof(cufftComplex),cudaMemcpyHostToDevice,stream));
        fftCheck(cufftCreate(&plan));fftCheck(cufftSetAutoAllocation(plan,0));
        int dimensions[2]{int(n),int(n)};size_t work=0;
        fftCheck(cufftMakePlanMany(plan,2,dimensions,nullptr,1,int(count),nullptr,1,int(count),CUFFT_C2C,planes*s.cascades,&work));
        workspace.reserve(std::max<size_t>(work,1),stream);fftCheck(cufftSetWorkArea(plan,ptr<void>(workspace.p)));fftCheck(cufftSetStream(plan,stream));
    }
};
__device__ float2 multiply(float2 a,float2 b){return make_float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
__global__ void evolve(const float2* initial,float2* output,uint32_t n,float period,float depth,float time,float loopDuration,bool horizontal,float foamLifetime=0.f) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x,count=n*n;if(i>=count)return;
    // Layout is [height, dx, dz], each containing all grids contiguously.
    // Hermitian pairing must stay within one grid.
    initial+=blockIdx.y*count;
    output+=blockIdx.y*count;
    for(unsigned b=0;b<blockIdx.y;++b)period/=CascadeRatio;
    const uint32_t x=i%n,y=i/n;
    const float kx=6.28318530717958647692f*float(x<=n/2?int(x):int(x)-int(n))/period;
    const float kz=6.28318530717958647692f*float(y<=n/2?int(y):int(y)-int(n))/period;
    const float k=hypotf(kx,kz);float omega=sqrtf(9.81f*k*tanhf(k*depth));
    // Integer multiples of the loop frequency preserve the dispersion relation
    // approximately while making both heights and velocities loop continuously.
    if(loopDuration>0.f) {
        const float fundamental=6.28318530717958647692f/loopDuration;
        omega=roundf(omega/fundamental)*fundamental;
    }
    float sine,cosine;sincosf(omega*time,&sine,&cosine);
    const auto a=multiply(initial[i],make_float2(cosine,sine));
    const auto mirror=initial[((n-y)&(n-1))*n+((n-x)&(n-1))];
    const auto b=multiply(make_float2(mirror.x,-mirror.y),make_float2(cosine,-sine));
    const float2 h=make_float2(a.x+b.x,a.y+b.y);output[i]=h;
    const float dx=x==n/2?0.f:kx,dz=y==n/2?0.f:kz;
    const unsigned stride=count*gridDim.y;
    const float2 ih=make_float2(-h.y,h.x);
    output[stride+i]=make_float2(ih.x*dx,ih.y*dx);
    output[2*stride+i]=make_float2(ih.x*dz,ih.y*dz);
    if(horizontal) {
        // With CUFFT_INVERSE, +i k/|k| H pulls samples toward crests.
        // Pack two Hermitian spectra per C2C transform as A+iB. Height
        // and slopes keep their real lanes. Zero DC and Nyquist axes.
        const float inv=k>0.f?1.f/k:0.f;
        const float xx=-dx*dx*inv,xz=-dx*dz*inv,zz=-dz*dz*inv;
        output[i]=make_float2(h.x+ih.x*xx,h.y+ih.y*xx);
        output[stride+i]=make_float2(ih.x*dx-h.x*dx*inv,ih.y*dx-h.y*dx*inv);
        output[2*stride+i]=make_float2(ih.x*dz-h.x*dz*inv,ih.y*dz-h.y*dz*inv);
        output[3*stride+i]=make_float2(h.x*xz+ih.x*zz,h.y*xz+ih.y*zz);
        if(foamLifetime>0.f) {
            // Reconstruct four consecutive time averages of -div(D), the
            // linear part of area compression at this material point. The
            // sinc integrates each frequency over its time bin, avoiding
            // strobing from short waves. No dependence on playback order.
            const float angle=omega*(foamLifetime*.125f);
            float sn,cs;sincosf(angle,&sn,&cs);
            const float weight=-(xx+zz)*(angle>1.e-5f?sn/angle:1.f);
            const float2 delta=make_float2(cs*cs-sn*sn,-2.f*sn*cs);
            auto first=multiply(a,make_float2(cs,-sn));
            auto second=multiply(b,make_float2(cs,sn));
            #pragma unroll
            for(int pair=0;pair<2;++pair) {
                const float2 one=make_float2(first.x+second.x,first.y+second.y);
                first=multiply(first,delta);second=multiply(second,make_float2(delta.x,-delta.y));
                const float2 two=make_float2(first.x+second.x,first.y+second.y);
                output[(4+pair)*stride+i]=make_float2((one.x-two.y)*weight,(one.y+two.x)*weight);
                first=multiply(first,delta);second=multiply(second,make_float2(delta.x,-delta.y));
            }
        }
    }
}
__global__ void packField(const float2* transformed,float4* field,uint32_t count,uint32_t stride,bool horizontal,bool history=false) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=stride)return;
    const auto h=transformed[i],dx=transformed[stride+i],dz=transformed[2*stride+i];
    const float2 mixed=horizontal?transformed[3*stride+i]:make_float2(0.f,0.f);
    // Group all three position channels so tessellation and motion can
    // fetch a single float4 per tap even with horizontal displacement.
    if(horizontal) {
        field[i]=make_float4(h.x/count,dx.y/count,dz.y/count,mixed.x/count);
        field[stride+i]=make_float4(dx.x/count,dz.x/count,h.y/count,mixed.y/count);
        if(history) {
            const auto a=transformed[4*stride+i],b=transformed[5*stride+i];
            field[2*stride+i]=make_float4(a.x/count,a.y/count,b.x/count,b.y/count);
        }
    } else field[i]=make_float4(h.x/count,dx.x/count,dz.x/count,0.f);
}
__global__ void fill(const Patch* patches,const Surface* surfaces,const TessellationStats* stats,float3* vertices,
                     const CUdeviceptr* templates,OptixClusterAccelBuildInputTemplatesArgs* arguments,
                     CUdeviceptr output,uint32_t stride,CUdeviceptr* handles) {
    const auto id=blockIdx.x;if(id>=stats->clusters)return;const auto p=patches[id];const auto s=surfaces[p.surface];
    for(unsigned v=threadIdx.x;v<GridVertices;v+=blockDim.x)vertices[id*GridVertices+v]=position(s,p,v%(GridSegments+1),v/(GridSegments+1));
    if(!threadIdx.x) {
        OptixClusterAccelBuildInputTemplatesArgs a{};a.clusterIdOffset=s.clusterIdBase+id;a.sbtIndexOffset=s.sbt;
        a.clusterTemplate=templates[0];a.vertexBuffer=reinterpret_cast<CUdeviceptr>(vertices+id*GridVertices);a.vertexStrideInBytes=sizeof(float3);arguments[id]=a;
        handles[id]=output+size_t(id)*stride;
    }
}
__global__ void templateSizeArguments(const CUdeviceptr* handle,OptixClusterAccelBuildInputTemplatesArgs* arguments) {
    if(!threadIdx.x){OptixClusterAccelBuildInputTemplatesArgs a{};a.clusterTemplate=*handle;*arguments=a;}
}
__global__ void gasArguments(const TessellationStats* stats,CUdeviceptr handles,OptixClusterAccelBuildInputClustersArgs* args) {
    if(!threadIdx.x)*args={stats->clusters,0,handles};
}
struct MotionDirectory {
    struct Entry {
        const zeno_water_device::Surface *current, *previous;
        unsigned count, previousCount;
    } slots[zeno_water_device::MaxSceneSurfaces];
};
static_assert(sizeof(MotionDirectory) + sizeof(SurfaceMotionInput) <= 4096);
__global__ void resolveWaterMotion(SurfaceMotionInput input,
                                   const __grid_constant__ MotionDirectory directory) {
    const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= input.width * input.height)
        return;
    const unsigned slot = input.hits[pixel].object ^ SurfaceMotionWater;
    if (slot >= zeno_water_device::MaxSceneSurfaces)
        return;
    const auto& entry = directory.slots[slot];
    if (!entry.current)
        return;
    const auto hit = input.hits[pixel];
    if (hit.face >= entry.count || hit.face >= entry.previousCount || hit.transform == SurfaceMotionInvalid) {
        input.output[pixel]=make_float2(1.e9f,1.e9f);return;
    }
    const auto& a = entry.current[hit.face];
    const auto& b = entry.previous[hit.face];
    const auto point=a.transformed?zeno_water_device::transformPoint(a.geometryToObject,hit.point):hit.point;
    const float x=b.center[0]+hit.uv.x*b.size[0],z=b.center[2]+hit.uv.y*b.size[1];
    // Follow one material point in all three axes. Preserve the residual
    // between its sampled wave and the actual tessellated intersection.
    const float u=a.choppiness>0.f?a.center[0]+hit.uv.x*a.size[0]:point.x;
    const float v=a.choppiness>0.f?a.center[2]+hit.uv.y*a.size[1]:point.z;
    const auto currentPoint=zeno_water_device::displaced(a,u,v);
    auto previousPoint=zeno_water_device::displaced(b,x,z);
    previousPoint.x+=point.x-currentPoint.x;
    previousPoint.y+=point.y-currentPoint.y;
    previousPoint.z+=point.z-currentPoint.z;
    if(b.transformed)previousPoint=zeno_water_device::transformPoint(b.objectToGeometry,previousPoint);
    surfaceMotionWrite(input,pixel,hit,previousPoint);
}

}

struct Runtime::Impl {
    struct Bank {
        Buffer patches,surfaces,arguments,clas,clasHandles,gas,gasHandle,gasArgs,tessellationInputs,tessellationStats,tessellationTotal,instanceTransforms;
        std::vector<std::unique_ptr<Buffer>> fields;
        std::vector<float> fieldTimes,fieldLoopDurations,fieldFoamLifetimes;
        std::vector<uint64_t> fieldGenerations;
        std::vector<Settings> settings;
        Pinned<zeno_water_device::Surface> uploadSurfaces;
        Pinned<TessellationInput> uploadTessellation;
        Pinned<float> uploadTransforms;
        Pinned<TessellationStats> tessellationResult;
        Pinned<uint64_t> result;
        Event done,read,auxiliary,selected,begin{true},fftEnd{true},tessellationEnd{true},clasBegin{true},clasEnd{true},gasEnd{true};
        bool wasRead=false,wasAuxiliary=false;
        uint32_t maxSbt=0;
        uint64_t topologyRevision=0;
        size_t reservedClusters=0;
        OptixAccelBufferSizes clasSizes{},gasSizes{};
        Statistics stats;
    };
    cudaStream_t stream{};
    Bank banks[2];
    std::vector<std::unique_ptr<Buffer>> motionFields;
    Buffer motionSurfaces;
    Pinned<zeno_water_device::Surface> motionUpload;
    Event motionCopied;
    bool haveMotionCopy=false;
    unsigned motionCount=0;
    int motionActive=-1;
    uint64_t motionRevision=~uint64_t(0);
    Buffer staging,scratch{true},templateData,templateHandle,templateArgs,templateClasSize;
    Buffer workA,workB,workCut,hashKeys,hashValues,split;
    uint32_t templateSbtLimit=0,templateClasStride=0;
    Pinned<uint32_t> templateSizeResult;
    bool templateReady=false;
    Pinned<OptixClusterAccelBuildInputGridsArgs> templateUpload;
    std::vector<std::unique_ptr<Spectrum>> spectra;
    std::vector<uint64_t> generations;
    std::vector<Settings> plannedSettings;
    View plannedView{};
    bool havePlan=false;
    int active=-1,pending=-1;
    uint64_t revision=0,topologyRevision=0,contentRevision=0;
    struct Selection {
        int bank=-1;
        View view{};
        uint32_t maxSbt=0;
        size_t capacity=0;
        uint64_t topologyRevision=0;
        bool reuseTopology=false,canReuseCut=false,sbtChanged=false,readCount=false;
        double submitMs=0;
    } selection;
    bool finishSelection(OptixDeviceContext,bool);
    Impl(){check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    ~Impl(){
        if(stream)cudaStreamSynchronize(stream);
        for(auto& b:banks){if(b.wasRead)cudaEventSynchronize(b.read.event);if(b.wasAuxiliary)cudaEventSynchronize(b.auxiliary.event);}
        spectra.clear();if(stream)cudaStreamDestroy(stream);
    }
    void build(OptixDeviceContext ctx,OptixClusterAccelBuildInput input,CUdeviceptr args,Buffer& output,Buffer& handles,const OptixAccelBufferSizes* reserved=nullptr,CUdeviceptr count=0) {
        OptixAccelBufferSizes sizes{};
        if(reserved)sizes=*reserved;
        else check(optixClusterAccelComputeMemoryUsage(ctx,OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS,&input,&sizes));
        output.reserve(sizes.outputSizeInBytes,stream);scratch.reserve(sizes.tempSizeInBytes,stream);
        OptixClusterAccelBuildModeDesc desc{};desc.mode=OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS;
        desc.implicitDest.outputBuffer=output.p;desc.implicitDest.outputBufferSizeInBytes=output.bytes;
        desc.implicitDest.tempBuffer=scratch.p;desc.implicitDest.tempBufferSizeInBytes=scratch.bytes;
        desc.implicitDest.outputHandlesBuffer=handles.p;
        check(optixClusterAccelBuild(ctx,stream,&desc,&input,args,count,0));
    }
    void initializeTemplate(OptixDeviceContext ctx,uint32_t sbt) {
        if(templateReady && sbt<=templateSbtLimit)return;
        templateReady=false;
        unsigned int limit=0;check(optixDeviceContextGetProperty(ctx,OPTIX_DEVICE_PROPERTY_LIMIT_MAX_STRUCTURED_GRID_RESOLUTION,&limit,sizeof(limit)));
        if(limit<GridSegments)throw std::runtime_error("The GPU does not support the required 8x8 structured cluster grid");
        templateUpload.reserve(1);auto& a=templateUpload.data[0];a={};a.dimensions[0]=GridSegments;a.dimensions[1]=GridSegments;
        a.basePrimitiveInfo.primitiveFlags=OPTIX_CLUSTER_ACCEL_PRIMITIVE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
        templateArgs.reserve(std::max(sizeof(a),sizeof(OptixClusterAccelBuildInputTemplatesArgs)),stream);templateHandle.reserve(sizeof(uint64_t),stream);
        check(cudaMemcpyAsync(ptr<void>(templateArgs.p),&a,sizeof(a),cudaMemcpyHostToDevice,stream));
        OptixClusterAccelBuildInput input{};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_TEMPLATES_FROM_GRIDS;
        input.grids.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;input.grids.maxArgCount=1;
        input.grids.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;input.grids.maxWidth=GridSegments;input.grids.maxHeight=GridSegments;
        // Template limits include the material offset applied at instantiation.
        input.grids.maxSbtIndexValue=sbt;
        build(ctx,input,templateArgs.p,templateData,templateHandle);
        // The generic implicit-build reservation assumes arbitrary topology.
        // All water clusters instantiate this fixed grid, so query its compact
        // CLAS size once, following optix-subd's explicit-destination path.
        templateSizeArguments<<<1,1,0,stream>>>(ptr<const CUdeviceptr>(templateHandle.p),ptr<OptixClusterAccelBuildInputTemplatesArgs>(templateArgs.p));
        check(cudaGetLastError());
        input={};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TEMPLATES;
        input.triangles.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;input.triangles.maxArgCount=1;input.triangles.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangles.maxSbtIndexValue=sbt;input.triangles.maxUniqueSbtIndexCountPerArg=1;
        input.triangles.maxTriangleCountPerArg=GridSegments*GridSegments*2;input.triangles.maxVertexCountPerArg=GridVertices;
        OptixAccelBufferSizes sizes{};check(optixClusterAccelComputeMemoryUsage(ctx,OPTIX_CLUSTER_ACCEL_BUILD_MODE_GET_SIZES,&input,&sizes));
        scratch.reserve(sizes.tempSizeInBytes,stream);templateClasSize.reserve(sizeof(uint32_t),stream);templateSizeResult.reserve(1);
        OptixClusterAccelBuildModeDesc desc{};desc.mode=OPTIX_CLUSTER_ACCEL_BUILD_MODE_GET_SIZES;
        desc.getSize.outputSizesBuffer=templateClasSize.p;desc.getSize.tempBuffer=scratch.p;desc.getSize.tempBufferSizeInBytes=scratch.bytes;
        check(optixClusterAccelBuild(ctx,stream,&desc,&input,templateArgs.p,0,0));
        check(cudaMemcpyAsync(templateSizeResult.data,ptr<void>(templateClasSize.p),sizeof(uint32_t),cudaMemcpyDeviceToHost,stream));
        // Initialization (or an increased SBT limit) only; normal selection,
        // animation and publication retain their asynchronous build chain.
        check(cudaStreamSynchronize(stream));
        templateClasStride=templateSizeResult.data[0];
        if(!templateClasStride || templateClasStride%128)throw std::runtime_error("Invalid water cluster template size");
        templateSbtLimit=sbt;templateReady=true;
    }
    void publish() {
        auto& b=banks[pending];
        if(active<0 || b.settings!=banks[active].settings)++contentRevision;
        b.stats.contentRevision=contentRevision;
        active=pending;pending=-1;b.stats.pending=false;b.stats.revision=++revision;
        check(cudaEventElapsedTime(&b.stats.fftMs,b.begin.event,b.fftEnd.event));
        check(cudaEventElapsedTime(&b.stats.tessellationMs,b.fftEnd.event,b.tessellationEnd.event));
        check(cudaEventElapsedTime(&b.stats.clasMs,b.clasBegin.event,b.clasEnd.event));
        const auto t=b.tessellationResult.data[0];
        if(!t.clusters || t.clusters>b.reservedClusters)throw std::runtime_error("Invalid GPU water tessellation count");
        b.stats.clusters=t.clusters;b.stats.triangles=t.clusters*GridSegments*GridSegments*2;
        b.stats.minDepth=t.minDepth;b.stats.maxDepth=t.maxDepth;b.stats.qualityLimited=t.limited!=0;
        b.stats.effectiveEdgePixels=t.effectivePixels;
        check(cudaEventElapsedTime(&b.stats.gasMs,b.clasEnd.event,b.gasEnd.event));
    }
};
Runtime::Runtime():impl(std::make_unique<Impl>()){}
Runtime::~Runtime()=default;
bool Runtime::Impl::finishSelection(OptixDeviceContext ctx,bool wait) {
    auto& p=*this;
    const int next=p.selection.bank;auto& b=p.banks[next];
    if(p.selection.readCount) {
        const auto status=cudaEventQuery(b.selected.event);
        if(status==cudaErrorNotReady && !wait)return false;
        if(status==cudaErrorNotReady)check(cudaEventSynchronize(b.selected.event));else check(status);
        if(p.selection.canReuseCut && !b.tessellationResult.data[0].cutChanged) {
            // Compare complete sets, including stitched edges, rather than a
            // hash or array order. Selection may emit the same cut in any order.
            p.plannedView=p.selection.view;p.plannedSettings=b.settings;p.havePlan=true;
            auto& front=p.banks[p.active].stats;const auto& selected=b.tessellationResult.data[0];
            front.qualityLimited=selected.limited!=0;front.effectiveEdgePixels=selected.effectivePixels;
            p.staging.release(p.stream);
            p.selection.bank=-1;return true;
        }
    }
    const auto submitStart=Clock::now();
    const std::lock_guard<std::recursive_mutex> submission(zeno::cluster::renderSubmissionMutex());
    const auto& settings=b.settings;
    const auto selectionCapacity=p.selection.capacity;
    const auto maxSbt=p.selection.maxSbt;
    const bool reuseTopology=p.selection.reuseTopology,sbtChanged=p.selection.sbtChanged;
    // A reused cut or a completed selection gives an exact upper bound.
    // Keep indirect builds fully GPU-driven on the asynchronous animation path.
    const unsigned fillClusters=reuseTopology?p.banks[p.active].stats.clusters:
        p.selection.readCount?b.tessellationResult.data[0].clusters:unsigned(selectionCapacity);
    if(!fillClusters || fillClusters>selectionCapacity)throw std::runtime_error("Invalid GPU water selection count");
    const size_t capacity=fillClusters;
    const auto positionBytes=capacity*GridVertices*sizeof(float3);
    // packField finishes on the build stream before fill writes the vertices.
    // Neither the published fields nor the motion copy references this storage.
    p.staging.reserve(positionBytes,p.stream);
    b.arguments.reserve(capacity*sizeof(OptixClusterAccelBuildInputTemplatesArgs),p.stream);
    b.clasHandles.reserve(capacity*sizeof(uint64_t),p.stream);b.gasHandle.reserve(sizeof(uint64_t),p.stream);
    b.gasArgs.reserve(sizeof(OptixClusterAccelBuildInputClustersArgs),p.stream);
    b.clas.reserve(capacity*p.templateClasStride,p.stream);
    check(cudaMemcpyAsync(ptr<void>(b.surfaces.p),b.uploadSurfaces.data,settings.size()*sizeof(zeno_water_device::Surface),cudaMemcpyHostToDevice,p.stream));
    fill<<<fillClusters,128,0,p.stream>>>(ptr<const zeno_water_device::Patch>(b.patches.p),ptr<const zeno_water_device::Surface>(b.surfaces.p),ptr<const TessellationStats>(b.tessellationTotal.p),
        ptr<float3>(p.staging.p),ptr<const CUdeviceptr>(p.templateHandle.p),ptr<OptixClusterAccelBuildInputTemplatesArgs>(b.arguments.p),
        b.clas.p,p.templateClasStride,ptr<CUdeviceptr>(b.clasHandles.p));
    check(cudaGetLastError());
    OptixClusterAccelBuildInput input{};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TEMPLATES;
    input.triangles.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;input.triangles.maxArgCount=uint32_t(capacity);input.triangles.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangles.maxSbtIndexValue=maxSbt;input.triangles.maxUniqueSbtIndexCountPerArg=1;
    input.triangles.maxTriangleCountPerArg=GridSegments*GridSegments*2;input.triangles.maxVertexCountPerArg=GridVertices;
    if(capacity!=b.reservedClusters || sbtChanged) {
        check(optixClusterAccelComputeMemoryUsage(ctx,OPTIX_CLUSTER_ACCEL_BUILD_MODE_EXPLICIT_DESTINATIONS,&input,&b.clasSizes));
        OptixClusterAccelBuildInput allocationInput{};allocationInput.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_GASES_FROM_CLUSTERS;
        allocationInput.clusters.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;allocationInput.clusters.maxArgCount=1;
        allocationInput.clusters.maxTotalClusterCount=uint32_t(capacity);allocationInput.clusters.maxClusterCountPerArg=uint32_t(capacity);
        check(optixClusterAccelComputeMemoryUsage(ctx,OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS,&allocationInput,&b.gasSizes));
        b.reservedClusters=capacity;
    }
    p.scratch.reserve(b.clasSizes.tempSizeInBytes,p.stream);
    OptixClusterAccelBuildModeDesc desc{};desc.mode=OPTIX_CLUSTER_ACCEL_BUILD_MODE_EXPLICIT_DESTINATIONS;
    desc.explicitDest.tempBuffer=p.scratch.p;desc.explicitDest.tempBufferSizeInBytes=p.scratch.bytes;
    // OptiX permits the destination and output-handle arrays to alias. The
    // vertex-fill kernel emits all destinations, including after bank growth.
    desc.explicitDest.destAddressesBuffer=b.clasHandles.p;desc.explicitDest.outputHandlesBuffer=b.clasHandles.p;
    // Selection can finish a frame before the host submits this build.
    // Exclude that gap and the vertex fill from the CLAS interval.
    b.clasBegin.record(p.stream);
    check(optixClusterAccelBuild(ctx,p.stream,&desc,&input,b.arguments.p,b.tessellationTotal.p,0));
    b.clasEnd.record(p.stream);
    p.staging.release(p.stream);
    gasArguments<<<1,1,0,p.stream>>>(ptr<const TessellationStats>(b.tessellationTotal.p),b.clasHandles.p,ptr<OptixClusterAccelBuildInputClustersArgs>(b.gasArgs.p));
    input={};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_GASES_FROM_CLUSTERS;input.clusters.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
    input.clusters.maxArgCount=1;input.clusters.maxTotalClusterCount=uint32_t(capacity);input.clusters.maxClusterCountPerArg=uint32_t(capacity);
    p.build(ctx,input,b.gasArgs.p,b.gas,b.gasHandle,&b.gasSizes);b.gasEnd.record(p.stream);
    check(cudaMemcpyAsync(b.result.data,ptr<void>(b.gasHandle.p),sizeof(uint64_t),cudaMemcpyDeviceToHost,p.stream));
    if(!p.selection.readCount)
        check(cudaMemcpyAsync(b.tessellationResult.data,ptr<void>(b.tessellationTotal.p),sizeof(TessellationStats),cudaMemcpyDeviceToHost,p.stream));
    b.done.record(p.stream);
    b.stats={};b.stats.pending=true;b.stats.submitMs=p.selection.submitMs+elapsed(submitStart);
    b.stats.reusedTopology=reuseTopology;b.stats.topologyRevision=p.selection.topologyRevision;p.pending=next;
    b.topologyRevision=p.selection.topologyRevision;b.maxSbt=maxSbt;
    p.topologyRevision=p.selection.topologyRevision;
    p.plannedView=p.selection.view;p.plannedSettings=settings;p.havePlan=true;
    p.selection.bank=-1;
    return true;
}
bool Runtime::update(OptixDeviceContext ctx,uint32_t maxSbt,const std::vector<Settings>& inputSettings,View view,
                     bool interactive,Demand demand) {
    auto& p=*impl;bool changed=false;
    auto settings=inputSettings;
    for(auto& s:settings) {
        validate(s);
        if(s.sbt>maxSbt)throw std::runtime_error("Water material binding exceeds the declared SBT range");
        if(s.loopDuration>0.f) {
            s.time=std::fmod(s.time,s.loopDuration);
            if(s.time<0.f)s.time+=s.loopDuration;
        }
    }
    for(auto v:view.eye)if(!std::isfinite(v))throw std::runtime_error("Nonfinite water camera");
    for(const auto& axis:{view.right,view.up,view.front})for(float v:axis)if(!std::isfinite(v))throw std::runtime_error("Nonfinite water camera basis");
    if(!std::isfinite(view.tanX)||!std::isfinite(view.tanY)||view.tanX<0||view.tanY<0)throw std::runtime_error("Invalid water view bounds");
    if(!std::isfinite(view.projection)||view.projection<=0)throw std::runtime_error("Invalid water projection");
    if(settings.empty())return false;
    const size_t budget=std::accumulate(settings.begin(),settings.end(),size_t(0),[](size_t n,const Settings& s){return n+s.maxClusters;});
    if(budget>zeno_water_device::ObjectClusterSpan || settings.size()>zeno_water_device::MaxSceneSurfaces)
        throw std::runtime_error("Water exceeds the combined surface/cluster limit");
    std::array<zeno_water_device::OceanDomain,zeno_water_device::MaxSceneSurfaces> domains{};
    for(size_t i=0;i<settings.size();++i)domains[i]=oceanDomain(settings[i],view);
    const bool sameBindings=p.active>=0 && p.banks[p.active].settings.size()==settings.size() &&
        std::equal(settings.begin(),settings.end(),p.banks[p.active].settings.begin(),[](const auto& a,const auto& b){return a.sbt==b.sbt && a.clusterIdBase==b.clusterIdBase && a.objectToGeometry==b.objectToGeometry && a.infinite==b.infinite;});
    // Do not display an out-of-range bank after a camera cut, including a
    // cut while the next asynchronous build is already in flight.
    auto coversView=[&](int bank) {
        if(bank<0)return true;
        const auto& b=p.banks[bank];
        if(b.settings.size()!=settings.size())return false;
        for(size_t i=0;i<settings.size();++i)if(settings[i].infinite) {
            const auto& d=domains[i];const auto& old=b.uploadSurfaces.data[i].ocean;
            // A teleport can land on the planar outer tiles even though the
            // horizon still covers the viewer. Require nearby waves too.
            if(d.width>old.width*2.f || std::max(std::abs(d.x-old.x),std::abs(d.z-old.z))>old.fadeEnd*.5f)return false;
        }
        return true;
    };
    // Publish a new binding together with its complete CLAS cut, even when the
    // largest SBT index stays the same (for example, swapping two materials).
    const bool blocking=!interactive || !sameBindings || p.banks[p.active].maxSbt!=maxSbt ||
        !coversView(p.active) || !coversView(p.pending) || !coversView(p.selection.bank);
    try {
    if(p.selection.bank>=0 && !p.finishSelection(ctx,blocking))return changed;
    if(p.pending>=0) {
        auto status=cudaEventQuery(p.banks[p.pending].done.event);
        if(status==cudaErrorNotReady && !blocking)return false;
        if(status==cudaErrorNotReady)check(cudaEventSynchronize(p.banks[p.pending].done.event));else check(status);
        p.publish();changed=true;
    }
    bool movedDomain=false;
    if(p.active>=0)for(size_t i=0;i<settings.size();++i)if(settings[i].infinite) {
        if(i>=p.banks[p.active].settings.size()){movedDomain=true;break;}
        const auto& a=domains[i];const auto& b=p.banks[p.active].uploadSurfaces.data[i].ocean;
        movedDomain|=!sameDomain(a,b);
    }
    // Drain existing work first. Always apply edits to placements, wave
    // settings, material bindings and cluster budgets.
    if(!blocking && !movedDomain && demand!=Demand::Detail && p.havePlan && p.banks[p.active].maxSbt==maxSbt &&
       std::equal(settings.begin(),settings.end(),p.banks[p.active].settings.begin(),p.banks[p.active].settings.end(),
        [](Settings requested,const Settings& active) {
            requested.time=active.time;
            return requested==active;
        })) {
        if(demand==Demand::None)return changed;
        // Broad indirect and shadow rays still see the animated waves. Reuse
        // the complete grid and remember which camera it was selected for.
        view=p.plannedView;
    }
    const bool sameView=p.havePlan && p.plannedView.eye==view.eye && p.plannedView.projection==view.projection &&
        p.plannedView.right==view.right && p.plannedView.up==view.up && p.plannedView.front==view.front &&
        p.plannedView.tanX==view.tanX && p.plannedView.tanY==view.tanY;
    if(p.active>=0 && sameView && p.plannedSettings==settings && p.banks[p.active].maxSbt==maxSbt)return changed;
    const bool reuseTopology=sameView && p.plannedSettings.size()==settings.size() &&
        std::equal(settings.begin(),settings.end(),p.plannedSettings.begin(),sameTopology);
    const uint64_t candidateTopologyRevision=p.topologyRevision+(reuseTopology?0:1);
    const bool canReuseCut=!movedDomain && p.active>=0 && p.banks[p.active].settings==settings && p.banks[p.active].maxSbt==maxSbt;
    const auto submitStart=Clock::now();
    const std::lock_guard<std::recursive_mutex> submission(zeno::cluster::renderSubmissionMutex());
    const int next=p.active<0?0:1-p.active;auto& b=p.banks[next];
    if(b.wasRead)check(cudaStreamWaitEvent(p.stream,b.read.event,0));
    if(b.wasAuxiliary)check(cudaStreamWaitEvent(p.stream,b.auxiliary.event,0));
    p.initializeTemplate(ctx,maxSbt);
    while(p.spectra.size()<settings.size()){p.spectra.emplace_back();p.generations.push_back(0);}
    while(b.fields.size()<settings.size()) {
        b.fields.push_back(std::make_unique<Buffer>());
        b.fieldTimes.push_back(std::numeric_limits<float>::quiet_NaN());
        b.fieldLoopDurations.push_back(0);b.fieldFoamLifetimes.push_back(0);b.fieldGenerations.push_back(0);
    }
    for(size_t i=0;i<settings.size();++i) {
        if(!p.spectra[i] || !sameSpectrum(p.spectra[i]->settings,settings[i])) {
            auto spectrum=std::make_unique<Spectrum>();spectrum->initialize(settings[i],p.stream);
            p.spectra[i]=std::move(spectrum);++p.generations[i];
        }
    }
    const bool sbtChanged=b.maxSbt!=maxSbt;b.settings=settings;
    b.surfaces.reserve(settings.size()*sizeof(zeno_water_device::Surface),p.stream);
    b.uploadSurfaces.reserve(settings.size());b.uploadTessellation.reserve(settings.size());b.tessellationResult.reserve(1);b.result.reserve(1);
    const bool selectTopology=!reuseTopology;
    // Selection overwrites this bank's patches before a new build is committed.
    // A later retry must not mistake them for the previous published topology.
    if(selectTopology)b.topologyRevision=~uint64_t(0);
    size_t transformCount=0;
    for(const auto& s:settings)transformCount+=s.instanceTransforms.size();
    if(selectTopology && transformCount) {
        b.uploadTransforms.reserve(transformCount*12);b.instanceTransforms.reserve(transformCount*12*sizeof(float),p.stream);
        size_t at=0;
        for(const auto& s:settings)for(const auto& m:s.instanceTransforms) {
            const auto world=mega::compose(m,s.objectToGeometry);
            std::copy(world.begin(),world.end(),b.uploadTransforms.data+at);at+=12;
        }
        check(cudaMemcpyAsync(ptr<void>(b.instanceTransforms.p),b.uploadTransforms.data,transformCount*12*sizeof(float),cudaMemcpyHostToDevice,p.stream));
    }
    unsigned int offset=0,hashCapacity=0;
    size_t transformOffset=0;
    for(size_t i=0;selectTopology && i<settings.size();++i) {
        const auto& s=settings[i];auto& t=b.uploadTessellation.data[i];t={};
        std::copy(s.center.begin(),s.center.end(),t.center);std::copy(s.size.begin(),s.size.end(),t.size);std::copy(view.eye.begin(),view.eye.end(),t.eye);
        std::copy(view.right.begin(),view.right.end(),t.right);std::copy(view.up.begin(),view.up.end(),t.up);std::copy(view.front.begin(),view.front.end(),t.front);t.tanX=view.tanX;t.tanY=view.tanY;
        t.choppiness=p.spectra[i]->strength(s.choppiness);
        t.projection=view.projection;t.amplitude=s.amplitude;t.edgePixels=s.edgePixels;t.ellipse=s.ellipse;t.capacity=s.maxClusters;t.offset=offset;t.hashOffset=hashCapacity;
        if(s.infinite) {
            t.center[0]=domains[i].x;t.center[2]=domains[i].z;
            t.size[0]=t.size[1]=domains[i].width;t.ellipse=0;
            t.oceanFadeEnd=domains[i].fadeEnd;
            const auto& variance=p.spectra[i]->variance;
            std::copy(variance.begin(),variance.end(),t.variance);
        }
        const auto world=mega::compose(s.poolToWorld,s.objectToGeometry);
        std::copy(world.begin(),world.end(),t.objectToWorld);
        t.transformed=world!=mega::Identity;
        t.instanceCount=unsigned(s.instanceTransforms.size());
        if(t.instanceCount)t.instanceTransforms=ptr<const float>(b.instanceTransforms.p)+transformOffset;
        transformOffset+=s.instanceTransforms.size()*12;
        t.capacity=tessellation::clusterCapacity(t);
        t.hashSize=1;while(t.hashSize<2*t.capacity)t.hashSize*=2;
        offset+=t.capacity;hashCapacity+=t.hashSize;
    }
    const size_t capacity=selectTopology?offset:p.banks[p.active].stats.clusters;
    b.patches.reserve(capacity*sizeof(zeno_water_device::Patch),p.stream);
    b.tessellationTotal.reserve(sizeof(TessellationStats),p.stream);
    if(selectTopology) {
        p.workA.reserve(capacity*sizeof(zeno_water_device::Patch),p.stream);p.workB.reserve(capacity*sizeof(zeno_water_device::Patch),p.stream);
        p.workCut.reserve(capacity*sizeof(zeno_water_device::Patch),p.stream);p.split.reserve(capacity*sizeof(unsigned int),p.stream);
        p.hashKeys.reserve(hashCapacity*sizeof(tessellation::Key),p.stream);p.hashValues.reserve(hashCapacity*sizeof(unsigned int),p.stream);
        b.tessellationInputs.reserve(settings.size()*sizeof(TessellationInput),p.stream);
        b.tessellationStats.reserve(settings.size()*sizeof(TessellationStats),p.stream);
        check(cudaMemcpyAsync(ptr<void>(b.tessellationInputs.p),b.uploadTessellation.data,settings.size()*sizeof(TessellationInput),cudaMemcpyHostToDevice,p.stream));
    }
    b.begin.record(p.stream);
    for(size_t i=0;i<settings.size();++i) {
        const auto& s=settings[i];auto& spectrum=*p.spectra[i];const uint32_t size=s.resolution*s.resolution;
        const uint32_t total=size*s.cascades;
        const float strength=spectrum.strength(s.choppiness);
        const bool horizontal=strength>0.f;
        const float lifetime=horizontal?s.foamLifetime:0.f;
        b.fields[i]->reserve(total*sizeof(float4)*(lifetime>0.f?3:horizontal?2:1),p.stream);
        if(b.fieldTimes[i]!=s.time || b.fieldLoopDurations[i]!=s.loopDuration ||
           b.fieldFoamLifetimes[i]!=lifetime || b.fieldGenerations[i]!=p.generations[i]) {
            // When the fill count is already known, reserve the larger use
            // once. Growing between FFT and fill can pin an extra pool block.
            const size_t vertexBytes=(!selectTopology || !canReuseCut)?capacity*GridVertices*sizeof(float3):0;
            p.staging.reserve(std::max(spectrum.transformBytes,vertexBytes),p.stream);
            evolve<<<dim3((size+255)/256,s.cascades),256,0,p.stream>>>(ptr<const float2>(spectrum.initial.p),ptr<float2>(p.staging.p),s.resolution,s.period,s.depth,s.time,s.loopDuration,horizontal,lifetime);
            fftCheck(cufftExecC2C(spectrum.plan,ptr<cufftComplex>(p.staging.p),ptr<cufftComplex>(p.staging.p),CUFFT_INVERSE));
            packField<<<(total+255)/256,256,0,p.stream>>>(ptr<const float2>(p.staging.p),ptr<float4>(b.fields[i]->p),size,total,horizontal,lifetime>0.f);
            b.fieldFoamLifetimes[i]=lifetime;
            b.fieldTimes[i]=s.time;b.fieldLoopDurations[i]=s.loopDuration;b.fieldGenerations[i]=p.generations[i];
        }
        auto& d=b.uploadSurfaces.data[i];d={};d.field=ptr<const float4>(b.fields[i]->p);d.ocean=domains[i];
        std::copy(s.center.begin(),s.center.end(),d.center);std::copy(s.size.begin(),s.size.end(),d.size);
        d.foamThreshold=s.foamThreshold;d.foamLifetime=lifetime;
        d.choppiness=strength;d.period=s.period;d.amplitude=s.amplitude;d.boundaryWidth=s.boundaryWidth;d.resolution=s.resolution;d.cascades=s.cascades;d.ellipse=s.ellipse;d.sbt=s.sbt;
        std::copy(s.objectToGeometry.begin(),s.objectToGeometry.end(),d.objectToGeometry);
        const auto inverse=mega::inverse(s.objectToGeometry);std::copy(inverse.begin(),inverse.end(),d.geometryToObject);
        d.clusterIdBase=s.clusterIdBase;d.flipWinding=mega::determinant(s.objectToGeometry)<0.;
        d.transformed=s.objectToGeometry!=mega::Identity;
        for(unsigned band=0;band<s.cascades;++band) {
            const auto m=spectrum.variance[band];
            d.slopeMoments[band]={m.y,m.y>0.f?m.z/m.y:0.f};
        }
    }
    b.fftEnd.record(p.stream);
    unsigned int fillClusters=unsigned(capacity);
    if(selectTopology) {
        tessellation::select<<<unsigned(settings.size()),256,0,p.stream>>>(ptr<const TessellationInput>(b.tessellationInputs.p),ptr<zeno_water_device::Patch>(p.workA.p),
            ptr<zeno_water_device::Patch>(p.workB.p),ptr<zeno_water_device::Patch>(p.workCut.p),ptr<tessellation::Key>(p.hashKeys.p),ptr<unsigned int>(p.hashValues.p),ptr<unsigned int>(p.split.p),ptr<TessellationStats>(b.tessellationStats.p));
        tessellation::compact<<<unsigned(settings.size()),256,0,p.stream>>>(ptr<const TessellationInput>(b.tessellationInputs.p),unsigned(settings.size()),ptr<const TessellationStats>(b.tessellationStats.p),
            ptr<const zeno_water_device::Patch>(p.workCut.p),ptr<zeno_water_device::Patch>(b.patches.p),ptr<TessellationStats>(b.tessellationTotal.p));
    } else {
        const auto& source=p.banks[p.active];fillClusters=source.stats.clusters;
        if(b.topologyRevision!=p.topologyRevision) {
            // Only the other bank's first use needs a copy. Thereafter a fixed
            // camera animates without selection, balancing or patch transfers.
            check(cudaMemcpyAsync(ptr<void>(b.patches.p),ptr<const void>(source.patches.p),fillClusters*sizeof(zeno_water_device::Patch),cudaMemcpyDeviceToDevice,p.stream));
            check(cudaMemcpyAsync(ptr<void>(b.tessellationTotal.p),ptr<const void>(source.tessellationTotal.p),sizeof(TessellationStats),cudaMemcpyDeviceToDevice,p.stream));
        }
    }
    if(selectTopology && canReuseCut) {
        const auto& source=p.banks[p.active];
        tessellation::compare<<<(source.stats.clusters+255)/256,256,0,p.stream>>>(
            ptr<const TessellationInput>(b.tessellationInputs.p),ptr<const TessellationStats>(b.tessellationStats.p),
            ptr<const zeno_water_device::Patch>(p.workCut.p),ptr<const tessellation::Key>(p.hashKeys.p),
            ptr<const unsigned int>(p.hashValues.p),ptr<const zeno_water_device::Patch>(source.patches.p),
            source.stats.clusters,ptr<TessellationStats>(b.tessellationTotal.p));
    }
    b.tessellationEnd.record(p.stream);
    // Small finite pools can occupy just a few grids out of a large budget.
    // Only their first, already blocking publication needs an extra count.
    // Later animation and camera moves keep their existing submission path.
    const bool firstPool=p.active<0 && std::any_of(settings.begin(),settings.end(),
        [](const Settings& s){return !s.infinite;});
    const bool readCount=selectTopology && (canReuseCut || firstPool);
    if(readCount) {
        check(cudaMemcpyAsync(b.tessellationResult.data,ptr<void>(b.tessellationTotal.p),sizeof(TessellationStats),cudaMemcpyDeviceToHost,p.stream));
        b.selected.record(p.stream);
    }
    check(cudaGetLastError());
    p.selection={next,view,maxSbt,capacity,candidateTopologyRevision,reuseTopology,canReuseCut,sbtChanged,readCount,elapsed(submitStart)};
    if(!p.finishSelection(ctx,blocking))return changed;
    if(blocking && p.pending>=0){check(cudaEventSynchronize(b.done.event));p.publish();changed=true;}
    return changed;
    } catch(...) {
        // A failed submission owns no publication. Drain its uploads before
        // allowing a retry to overwrite pinned inputs on the same bank.
        cudaStreamSynchronize(p.stream);p.selection.bank=-1;
        for(auto& bank:p.banks)for(auto& t:bank.fieldTimes)t=std::numeric_limits<float>::quiet_NaN();
        throw;
    }
}
void Runtime::rendered(cudaStream_t stream,bool auxiliary) {
    auto& p=*impl;if(p.active<0)return;auto& b=p.banks[p.active];
    if(auxiliary){b.auxiliary.record(stream);b.wasAuxiliary=true;}else{b.read.record(stream);b.wasRead=true;}
}
OptixTraversableHandle Runtime::handle() const {return impl->active<0?0:impl->banks[impl->active].result.data[0];}
void Runtime::resolveMotion(const SurfaceMotionInput& input, Runtime* const* sources, size_t count) {
    if (!input.hits || !count)
        return;
    MotionDirectory directory{};
    for (size_t i = 0; i < count; ++i) {
        auto& p = *sources[i]->impl;
        if (p.active < 0)
            continue;
        p.motionActive = p.active;
        const auto& bank = p.banks[p.active];
        const unsigned slot = bank.settings.front().clusterIdBase / zeno_water_device::ObjectClusterSpan;
        directory.slots[slot] = {ptr<const zeno_water_device::Surface>(bank.surfaces.p),
                                 ptr<const zeno_water_device::Surface>(p.motionSurfaces.p),
                                 unsigned(bank.settings.size()), p.motionCount};
    }
    if (input.historyValid) {
        resolveWaterMotion<<<(input.width * input.height + 127) / 128, 128>>>(input, directory);
        check(cudaGetLastError());
    }
    // All pools use a single screen pass. Keep each bank alive through it.
    for (size_t i = 0; i < count; ++i)
        if (sources[i]->impl->active >= 0)
            sources[i]->rendered(0, true);
}
void Runtime::commitMotion() {
    auto& p=*impl;if(p.motionActive<0)return;
    const auto& bank=p.banks[p.motionActive];
    const bool sameFields=p.motionRevision==bank.stats.contentRevision;
    if(sameFields) {
        // Snapping moves the outer displacement envelope even when wave
        // time is paused. Keep the previous domain without copying the FFT.
        bool moved=false;
        for(size_t i=0;i<bank.settings.size();++i)if(bank.settings[i].infinite)
            moved|=!sameDomain(p.motionUpload.data[i].ocean,bank.uploadSurfaces.data[i].ocean);
        if(!moved)return;
    }
    if(p.haveMotionCopy)check(cudaEventSynchronize(p.motionCopied.event));
    const auto count=unsigned(bank.settings.size());p.motionUpload.reserve(count);
    while(p.motionFields.size()<count)p.motionFields.push_back(std::make_unique<Buffer>());
    for(unsigned i=0;i<count;++i) {
        auto surface=bank.uploadSurfaces.data[i];
        // Motion evaluates positions only. The first plane carries height and
        // both horizontal offsets; normal derivatives and foam stay in the render bank.
        const auto bytes=size_t(surface.resolution)*surface.resolution*surface.cascades*sizeof(float4);
        if(!sameFields) {
            p.motionFields[i]->reserve(bytes,0);
            check(cudaMemcpyAsync(ptr<void>(p.motionFields[i]->p),surface.field,bytes,cudaMemcpyDeviceToDevice,0));
        }
        surface.foamLifetime=0.f; // Previous positions never sample whitecap history.
        surface.field=ptr<const float4>(p.motionFields[i]->p);p.motionUpload.data[i]=surface;
    }
    const auto bytes=size_t(count)*sizeof(zeno_water_device::Surface);
    p.motionSurfaces.reserve(bytes,0);
    if(bytes)check(cudaMemcpyAsync(ptr<void>(p.motionSurfaces.p),p.motionUpload.data,bytes,cudaMemcpyHostToDevice,0));
    p.motionCopied.record(0);p.haveMotionCopy=true;p.motionCount=count;p.motionRevision=bank.stats.contentRevision;
    rendered(0,true);
}
void Runtime::clearMotion() {
    auto& p=*impl;if(p.motionActive<0 && !p.haveMotionCopy)return;
    check(cudaStreamSynchronize(0));p.motionFields.clear();p.motionSurfaces.release(0);
    p.motionCount=0;p.motionActive=-1;p.haveMotionCopy=false;p.motionRevision=~uint64_t(0);
}
zeno_water_device::Launch Runtime::launch() const {
    if(impl->active<0)return {};const auto& b=impl->banks[impl->active];
    return {ptr<const zeno_water_device::Surface>(b.surfaces.p),ptr<const zeno_water_device::Patch>(b.patches.p),uint32_t(b.settings.size()),b.stats.clusters};
}
Statistics Runtime::statistics() const {
    const auto& p=*impl;Statistics s=p.active>=0?p.banks[p.active].stats:Statistics{};s.pending=p.pending>=0 || p.selection.bank>=0;
    s.bytes=p.staging.bytes+p.scratch.bytes+p.templateData.bytes+p.templateHandle.bytes+p.templateArgs.bytes+p.templateClasSize.bytes+
        p.workA.bytes+p.workB.bytes+p.workCut.bytes+p.hashKeys.bytes+p.hashValues.bytes+p.split.bytes;
    for(const auto& b:p.banks) {
        s.bytes+=b.patches.bytes+b.surfaces.bytes+b.arguments.bytes+b.clas.bytes+b.clasHandles.bytes+b.gas.bytes+b.gasHandle.bytes+b.gasArgs.bytes+b.tessellationInputs.bytes+b.tessellationStats.bytes+b.tessellationTotal.bytes+b.instanceTransforms.bytes;
        for(const auto& field:b.fields)s.bytes+=field->bytes;
    }
    for(const auto& spectrum:p.spectra)if(spectrum)s.bytes+=spectrum->initial.bytes+spectrum->workspace.bytes;
    s.bytes+=p.motionSurfaces.bytes;
    for(const auto& field:p.motionFields)s.bytes+=field->bytes;
    return s;
}
}
