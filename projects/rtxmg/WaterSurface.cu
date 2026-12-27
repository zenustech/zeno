#include "WaterSurface.h"
#include "WaterOcean.h"
#include "WaterFFT.cuh"
#include "../../zenovis/xinxinoptix/SurfaceMotion.h"
#include "WaterTessellation.h"
#include "WaterSampling.h"
#include "WaterFoam.cuh"
#include "WaterKelvin.cuh"
#include "WaterWhitewater.cuh"
#include "WaterTimeline.cuh"
#include "WaterSwash.cuh"
#include "WaterIce.cuh"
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
    // Only the deposit changes the ice geometry. The flake clock advances
    // independently even on a fully frozen, stationary sheet.
    if(iceSnow()!=b.iceSnow() || iceExtent()!=b.iceExtent() ||
       (iceSnow()>0.f && (weather.wind!=b.weather.wind || weather.seed!=b.weather.seed)))return false;
    if(planetRadius!=b.planetRadius || rainRate!=b.rainRate || rainDropSize!=b.rainDropSize || (rainRate>0.f &&
       (weather.time!=b.weather.time || weather.seed!=b.weather.seed || weather.loopDuration!=b.weather.loopDuration)) ||
       wakeChop!=b.wakeChop || crestDepth!=b.crestDepth ||
       !(fall==b.fall) || !(shore==b.shore) || !(ice==b.ice) || splashScale!=b.splashScale || localFlip!=b.localFlip ||
       bubbleScattering!=b.bubbleScattering || bubbleFeedback!=b.bubbleFeedback ||
       (!wakes.empty() && !(conditions==b.conditions)) ||
       waterlines!=b.waterlines || profiles!=b.profiles || foamSources!=b.foamSources)return false;
    const auto fields=[](const auto& w){return std::tie(w.x,w.z,w.fx,w.fz,w.speed,w.width,w.length,w.hullLength,w.wavelength,w.amplitude,w.foam,w.phase,w.phaseRate,w.propeller,w.impulseDuration,w.groupSpeed,w.entryAspect,w.iceLoad);};
    if(wakes.size()!=b.wakes.size())return false;
    for(size_t i=0;i<wakes.size();++i)if(fields(wakes[i])!=fields(b.wakes[i]))return false;
    return sea==b.sea && std::tie(center,size,wind,amplitude,choppiness,foamThreshold,foamLifetime,period,windSpeed,depth,time,loopDuration,edgePixels,boundaryWidth,resolution,seed,maxClusters,ellipse,infinite,stabilizeRR,cascades,sbt,clusterIdBase,objectToGeometry,poolToWorld,instanceTransforms)==
        std::tie(b.center,b.size,b.wind,b.amplitude,b.choppiness,b.foamThreshold,b.foamLifetime,b.period,b.windSpeed,b.depth,b.time,b.loopDuration,b.edgePixels,b.boundaryWidth,b.resolution,b.seed,b.maxClusters,b.ellipse,b.infinite,b.stabilizeRR,b.cascades,b.sbt,b.clusterIdBase,b.objectToGeometry,b.poolToWorld,b.instanceTransforms);
}
void validate(const Settings& s) {
    if(!mega::visible(s.objectToGeometry))throw std::runtime_error("Water transform must be nonsingular");
    if(!mega::visible(s.poolToWorld))throw std::runtime_error("Water pool transform must be nonsingular");
    for(const auto& m:s.instanceTransforms)if(!mega::visible(m))throw std::runtime_error("Water instance transform must be nonsingular");
    if(s.clusterIdBase%zeno_water_device::ObjectClusterSpan || s.clusterIdBase/zeno_water_device::ObjectClusterSpan>=zeno_water_device::MaxSceneSurfaces)
        throw std::runtime_error("Invalid water cluster namespace");
    validateField(s);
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
bool sameSpectrum(const Settings& a,const Settings& b) {
    return a.sea==b.sea && a.amplitude==b.amplitude && (a.choppiness>0.f)==(b.choppiness>0.f) &&
        (a.foamLifetime>0.f)==(b.foamLifetime>0.f) && a.period==b.period && a.windSpeed==b.windSpeed && a.wind==b.wind &&
        a.depth==b.depth && a.resolution==b.resolution && a.seed==b.seed && a.cascades==b.cascades;
}
// Bound the whole source cell, allowing ordinary animation to retain
// the cut until the emitter crosses a cell boundary. Surround the two
// wave trains and the propeller trail, including horizontal FFT motion.
std::array<float,4> wakeBounds(const Settings& s,const zeno_water_device::Wake& w) {
    if(!(w.amplitude>0.f || w.iceLoad>=1.f))return {};
    const float cell=std::max(1.f,2.f*w.width);
    const float radius=w.speed>0.f?kelvin::across(w):w.length*std::sqrt(std::max(1.f,w.entryAspect));
    auto axis=[&](float x,float f,float lateral) {
        const float begin=std::floor(x/cell)*cell;
        const float span=w.speed>0.f?-w.length*f:0.f;
        const float bow=w.speed>0.f?kelvin::ahead(w)*f:0.f;
        const float gap=w.iceLoad>=1.f?(w.speed>0.f?1.5f:4.5f)*w.width:0.f;
        const float pad=radius*(w.speed>0.f?std::abs(lateral):1.f)+gap+8.f*s.choppiness*s.rmsHeight();
        return std::make_pair(begin+std::min(bow,span)-pad,begin+cell+std::max(bow,span)+pad);
    };
    const auto x=axis(w.x,w.fx,w.fz),z=axis(w.z,w.fz,w.fx);
    return {x.first,z.first,x.second,z.second};
}
bool sameTopology(const Settings& a,const Settings& b) {
    if(a.fall.active() && (a.ice.amount>0.f)!=(b.ice.amount>0.f))return false;
    if((a.ice.amount>0.f && a.ice.resistance>0.f)!=(b.ice.amount>0.f && b.ice.resistance>0.f))return false;
    if(a.iceExtent()!=b.iceExtent())return false;
    if(a.planetRadius!=b.planetRadius || !(a.fall==b.fall) || !(a.shore==b.shore) || a.rainExtent()!=b.rainExtent() || a.rainRate!=b.rainRate)return false;
    // The ocean selector uses the spectrum's slope and curvature. Advancing
    // wave time alone still allows both kinds of water to reuse the cut.
    if(a.wakes.size()!=b.wakes.size())return false;
    for(size_t i=0;i<a.wakes.size();++i) {
        const auto& x=a.wakes[i];const auto& y=b.wakes[i];
        if(x.amplitude!=y.amplitude || x.wavelength!=y.wavelength || x.width!=y.width ||
           x.length!=y.length || x.entryAspect!=y.entryAspect || x.hullLength!=y.hullLength ||
           (a.infinite && wakeBounds(a,x)!=wakeBounds(b,y)))return false;
    }
    return a.choppiness==b.choppiness && a.infinite==b.infinite && (!a.infinite || sameSpectrum(a,b)) &&
        a.sea.swellHeight==b.sea.swellHeight &&
        std::tie(a.center,a.size,a.amplitude,a.edgePixels,a.maxClusters,a.ellipse,a.objectToGeometry,a.poolToWorld,a.instanceTransforms)==
        std::tie(b.center,b.size,b.amplitude,b.edgePixels,b.maxClusters,b.ellipse,b.objectToGeometry,b.poolToWorld,b.instanceTransforms);
}
struct Spectrum {
    Settings settings;
    std::array<float3,MaxCascades> variance{};
    spectrum::DirectionalMoments direction{};
    float strength(float requested) const {return fft::strength(variance,requested);}
    Buffer initial,workspace;
    size_t transformBytes=0;
    Pinned<cufftComplex> source;
    cufftHandle plan=0;
    ~Spectrum(){if(plan)cufftDestroy(plan);}
    void initialize(const Settings& s,cudaStream_t stream) {
        settings=s;const uint32_t n=s.resolution;const size_t count=size_t(n)*n;
        const size_t total=count*s.cascades;
        source.reserve(total);
        spectrum::generate(s,source.data,variance,&direction);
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
__global__ void fill(const Patch* patches,const Surface* surfaces,const TessellationStats* stats,float3* vertices,
                     const CUdeviceptr* templates,const CUdeviceptr* plates,OptixClusterAccelBuildInputTemplatesArgs* arguments,
                     CUdeviceptr output,uint32_t stride,CUdeviceptr* handles) {
    const auto id=blockIdx.x;if(id>=stats->clusters)return;const auto p=patches[id];const auto& s=surfaces[p.surface];
    const bool plate=p.coarseEdges==PlatePatch;
    for(unsigned v=threadIdx.x;v<(plate?PlateVertices:GridVertices);v+=blockDim.x)
        vertices[id*GridVertices+v]=plate?platePoint(s,p,v):position(s,p,v%(GridSegments+1),v/(GridSegments+1));
    if(!threadIdx.x) {
        OptixClusterAccelBuildInputTemplatesArgs a{};a.clusterIdOffset=s.clusterIdBase+id;a.sbtIndexOffset=s.sbt;
        a.clusterTemplate=plate?plates[0]:templates[0];a.vertexBuffer=reinterpret_cast<CUdeviceptr>(vertices+id*GridVertices);a.vertexStrideInBytes=sizeof(float3);arguments[id]=a;
        handles[id]=output+size_t(id)*stride;
    }
}
__global__ void templateSizeArguments(const CUdeviceptr* handle,OptixClusterAccelBuildInputTemplatesArgs* arguments) {
    if(!threadIdx.x){OptixClusterAccelBuildInputTemplatesArgs a{};a.clusterTemplate=*handle;*arguments=a;}
}
// Rebuild only when the guide or discharge changes. All pool, spray and
// haze queries share this bounded map, including secondary pool hits.
__global__ void bakeLanding(FallField f,float* dst) {
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    const float x=f.mapX+(index%FallMapSize)/f.mapScale,z=f.mapZ+(index/FallMapSize)/f.mapScale;
    const float d=f.speed*f.flight;
    float best=FLT_MAX;
    float ax=f.stations[0].x+f.stations[0].z*d,az=f.stations[0].y+f.stations[0].w*d;
    for(unsigned j=1;j<f.count;++j) {
        const auto b=f.stations[j];
        const float bx=b.x+d*b.z,bz=b.y+d*b.w;
        const float dx=bx-ax,dz=bz-az;
        const float t=fallSat(((x-ax)*dx+(z-az)*dz)/fmaxf(1.e-8f,dx*dx+dz*dz));
        const float u=x-ax-t*dx,v=z-az-t*dz;
        best=fminf(best,u*u+v*v);
        ax=bx;az=bz;
    }
    dst[index]=sqrtf(best);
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

// Only read vectors written by the completed trace or MegaSurface pass.
// Neighboring water pixels are being resolved concurrently.
__device__ bool neighboringRefraction(const SurfaceMotionInput& input,unsigned pixel,
                                      unsigned waterTransform) {
    const unsigned x=pixel%input.width, y=pixel/input.width;
    if (!x || !y || x+1>=input.width || y+1>=input.height) return false;
    const auto& tiles=input.refraction;
    if (!tiles.current || tiles.current[tiles.index(x,input.height-1-y)]<2u) return false;
    float2 sum={0,0};
    unsigned valid=0, source=SurfaceMotionInvalid;
    #pragma unroll
    for (int j=0;j<9;++j) {
        if (j==4) continue;
        const unsigned k=pixel+input.width*(j/3-1)+(j%3-1);
        const auto& h=input.hits[k];
        if (h.object==SurfaceMotionInvalid || !(h.object&SurfaceMotionRefracted) ||
            h.instance!=waterTransform) continue;
        const float2 v=input.output[k];
        if (!(fabsf(v.x)<256.f && fabsf(v.y)<256.f)) continue;
        if (valid && (source!=h.transform || fabsf(sum.x-valid*v.x)>2.f*valid ||
                      fabsf(sum.y-valid*v.y)>2.f*valid)) return false;
        source=h.transform;
        sum.x+=v.x;sum.y+=v.y;
        ++valid;
    }
    if (valid<2) return false;
    input.output[pixel]={sum.x/valid,sum.y/valid};
    return true;
}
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
    const auto face=hit.face&~PlateMotion;
    if (face >= entry.count || face >= entry.previousCount || hit.transform == SurfaceMotionInvalid) {
        input.output[pixel]=make_float2(1.e9f,1.e9f);return;
    }
    if (hit.instance>zeno_water_device::OceanGlassHit && neighboringRefraction(input,pixel,hit.transform))
        return;
    // With identical waves and coverage, the two displacement samples
    // cancel. The placement and camera may still have moved.
    if (entry.current==entry.previous) {
        surfaceMotionWrite(input,pixel,hit,hit.point);
        return;
    }
    const auto& a = entry.current[face];
    const auto& b = entry.previous[face];
    const auto point=a.transformed?zeno_water_device::transformPoint(a.geometryToObject,hit.point):hit.point;
    if(hit.face&PlateMotion) {
        const unsigned k=unsigned(hit.uv.x),j=unsigned(hit.uv.y);
        input.output[pixel]=make_float2(1.e9f,1.e9f);
        if(!b.ice.detached || k>=b.wakeCount)return;
        const auto& p=a.ice.breaks[k].plates[j];
        const auto& old=b.ice.breaks[k];
        if(!old.life)return;
        const auto& w=a.wakes[k].wake;
        int index=int(j);
        if(w.impulseDuration<=0.f)index+=2*int(a.ice.breaks[k].firstRow-old.firstRow);
        if(index<0 || index>=int(2*IceRows))return;
        const auto& q=old.plates[index];
        if(!q.radius || q.seed!=p.seed)return;
        const float x=point.x-w.x-p.x,z=point.z-w.z-p.z;
        const float c=p.c*q.c+p.s*q.s,r=p.c*q.s-p.s*q.c;
        const float u=(c*x-r*z)*q.radius/p.radius,v=(r*x+c*z)*q.radius/p.radius;
        auto prev=make_float3(b.wakes[k].wake.x+q.x+u,point.y+b.center[1]-a.center[1]+q.top-p.top+
            q.dx*u+q.dz*v-p.dx*x-p.dz*z,b.wakes[k].wake.z+q.z+v);
        if(b.transformed)prev=zeno_water_device::transformPoint(b.objectToGeometry,prev);
        surfaceMotionWrite(input,pixel,hit,prev);
        return;
    }
    if(a.fall.stations && !a.fall.impact) {
        if(!b.fall.stations || b.fall.impact)return;
        const float u=hit.uv.x+.5f,v=hit.uv.y+.5f;
        const float dt=a.fall.time-b.fall.time;
        const bool trail=fallTrailUV(u);
        const float oldV=previousFallV(b.fall,u,v,fabsf(dt)<.2f?dt:0.f);
        if(trail && v>FallTubePatches) {
            const unsigned id=fallSource(u);
            const float elapsed=packetAge(a.fall,id,v,a.fall.time)-packetAge(b.fall,id,v,b.fall.time);
            if(fabsf(elapsed-dt)>.01f) {
                input.output[pixel]=make_float2(1.e9f,1.e9f);
                return;
            }
        }
        const auto p=trail?fallTrailPoint(a.fall,u,v):fallPoint(a.fall,u,v);
        const auto q=trail?fallTrailPoint(b.fall,u,oldV):fallPoint(b.fall,u,oldV);
        auto prev=make_float3(point.x+q.x-p.x,point.y+q.y-p.y,point.z+q.z-p.z);
        if(b.transformed)prev=zeno_water_device::transformPoint(b.objectToGeometry,prev);
        surfaceMotionWrite(input,pixel,hit,prev);
        return;
    }
    const float x=b.center[0]+hit.uv.x*b.size[0],z=b.center[2]+hit.uv.y*b.size[1];
    // Follow one material point in all three axes. Preserve the residual
    // between its sampled wave and the actual tessellated intersection.
    const float u=a.choppiness>0.f?a.center[0]+hit.uv.x*a.size[0]:point.x;
    const float v=a.choppiness>0.f?a.center[2]+hit.uv.y*a.size[1]:point.z;
    const auto currentPoint=zeno_water_device::displaced(a,u,v);
    float dx=0.f,dz=0.f;
    if(a.ice.pack && b.ice.pack) {
        IceSample layer{};Sample wave{};
        freezeWater(a,u,v,wave,nullptr,nullptr,nullptr,nullptr,&layer);
        dx=(b.ice.drift.x-a.ice.drift.x)*layer.solid;
        dz=(b.ice.drift.y-a.ice.drift.y)*layer.solid;
    }
    auto previousPoint=zeno_water_device::displaced(b,x+dx,z+dz);
    if(a.ocean.radius>0.f && a.ocean.radius==b.ocean.radius) {
        const auto delta=zeno_water_device::planetFrame(zeno_water_device::radial(a,point),
            make_float3(previousPoint.x-currentPoint.x,previousPoint.y-currentPoint.y,previousPoint.z-currentPoint.z));
        previousPoint=make_float3(point.x+delta.x,point.y+delta.y,point.z+delta.z);
    } else {
        previousPoint.x+=point.x-currentPoint.x;
        previousPoint.y+=point.y-currentPoint.y;
        previousPoint.z+=point.z-currentPoint.z;
    }
    if(b.transformed)previousPoint=zeno_water_device::transformPoint(b.objectToGeometry,previousPoint);
    surfaceMotionWrite(input,pixel,hit,previousPoint);
}

}

struct Runtime::Impl {
    struct Bank {
        struct ShipWave { Buffer heights,whitewater;kelvin::Cache cache; };
        Buffer patches,surfaces,arguments,clas,clasHandles,gas,gasHandle,gasArgs,tessellationInputs,tessellationStats,tessellationTotal,instanceTransforms;
        std::vector<std::unique_ptr<Buffer>> fields;
        std::vector<std::unique_ptr<Buffer>> surf,flowFields,iceFields;
        std::vector<FallSettings> fallCache;
        std::vector<std::array<std::unique_ptr<ShipWave>,zeno_water_device::MaxWakes>> shipWaves;
        std::vector<float> fieldTimes,fieldLoopDurations,fieldFoamLifetimes;
        std::vector<float2> fieldFoamShapes;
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
    bool matchesMotionHistory(const Bank& bank) const {
        if (motionRevision!=bank.stats.contentRevision || motionCount!=bank.settings.size())
            return false;
        // Ocean snapping can move the displacement envelope at fixed time.
        for (size_t i=0;i<bank.settings.size();++i)
            if (bank.settings[i].infinite &&
                !sameDomain(motionUpload.data[i].ocean,bank.uploadSurfaces.data[i].ocean))
                return false;
        return true;
    }
    Buffer staging,scratch{true},templateData,templateHandle,templateArgs,templateClasSize;
    Buffer plateData,plateHandle,plateIndices;
    Pinned<unsigned char> plateUpload;
    Pinned<OptixClusterAccelBuildInputTrianglesArgs> plateArgs;
    Buffer counters,workCut,hashKeys,hashValues,split;
    unsigned cooperativeBlocks=0;
    uint32_t templateSbtLimit=0,templateClasStride=0;
    Pinned<uint32_t> templateSizeResult;
    bool templateReady=false;
    Pinned<OptixClusterAccelBuildInputGridsArgs> templateUpload;
    foam::Atlas foamAtlas;
    std::vector<std::unique_ptr<Spectrum>> spectra;
    struct ShoreMap { shore::Swash solver; Buffer cells; };
    std::vector<std::unique_ptr<ShoreMap>> shores;
    struct Interaction { flow::Timeline solver; Buffer cells; };
    std::vector<std::unique_ptr<Interaction>> flows;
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
    Impl(){
        int device=0,cooperative=0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&cooperative,cudaDevAttrCooperativeLaunch,device));
        if(cooperative) {
            // Grid barriers require every block to be resident simultaneously.
            int sms=0,blocks=0;
            check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,tessellation::selectOcean,256,0));
            cooperativeBlocks=unsigned(std::min(64,sms*blocks));
        }
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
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
    void initializeTemplate(OptixDeviceContext ctx,uint32_t sbt,bool detached) {
        if(templateReady && sbt<=templateSbtLimit && (!detached || plateHandle.p))return;
        detached=detached || plateHandle.p;
        templateReady=false;
        unsigned int limit=0;check(optixDeviceContextGetProperty(ctx,OPTIX_DEVICE_PROPERTY_LIMIT_MAX_STRUCTURED_GRID_RESOLUTION,&limit,sizeof(limit)));
        if(limit<GridSegments)throw std::runtime_error("The GPU does not support the required 8x8 structured cluster grid");
        templateUpload.reserve(1);auto& a=templateUpload.data[0];a={};a.dimensions[0]=GridSegments;a.dimensions[1]=GridSegments;
        a.basePrimitiveInfo.primitiveFlags=OPTIX_CLUSTER_ACCEL_PRIMITIVE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
        templateArgs.reserve(std::max({sizeof(a),sizeof(OptixClusterAccelBuildInputTemplatesArgs),sizeof(OptixClusterAccelBuildInputTrianglesArgs)}),stream);templateHandle.reserve(sizeof(uint64_t),stream);
        check(cudaMemcpyAsync(ptr<void>(templateArgs.p),&a,sizeof(a),cudaMemcpyHostToDevice,stream));
        OptixClusterAccelBuildInput input{};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_TEMPLATES_FROM_GRIDS;
        input.grids.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;input.grids.maxArgCount=1;
        input.grids.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;input.grids.maxWidth=GridSegments;input.grids.maxHeight=GridSegments;
        // Template limits include the material offset applied at instantiation.
        input.grids.maxSbtIndexValue=sbt;
        build(ctx,input,templateArgs.p,templateData,templateHandle);
        if(detached) {
            static_assert(PlateVertices<=GridVertices && PlateTriangles<=GridSegments*GridSegments*2);
            plateUpload.reserve(3*PlateTriangles);
            auto* index=plateUpload.data;
            auto tri=[&](unsigned u,unsigned v,unsigned w){*index++=u;*index++=v;*index++=w;};
            constexpr unsigned n=PlateSides;
            for(unsigned i=0;i<n;++i) {
                const unsigned j=(i+1)%n;
                tri(4*n,i,j);tri(4*n+1,3*n+j,3*n+i);
                for(unsigned k=0;k<3*n;k+=n) {
                    tri(i+k,i+k+n,j+k);tri(j+k,i+k+n,j+k+n);
                }
            }
            plateIndices.reserve(3*PlateTriangles,stream);
            check(cudaMemcpyAsync(ptr<void>(plateIndices.p),plateUpload.data,3*PlateTriangles,cudaMemcpyHostToDevice,stream));
            plateArgs.reserve(1);
            auto& arg=plateArgs.data[0];arg={};
            arg.basePrimitiveInfo.primitiveFlags=OPTIX_CLUSTER_ACCEL_PRIMITIVE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
            arg.triangleCount=PlateTriangles;arg.vertexCount=PlateVertices;
            arg.indexFormat=OPTIX_CLUSTER_ACCEL_INDICES_FORMAT_8BIT;
            arg.indexBuffer=plateIndices.p;arg.vertexBufferStrideInBytes=sizeof(float3);
            check(cudaMemcpyAsync(ptr<void>(templateArgs.p),&arg,sizeof(arg),cudaMemcpyHostToDevice,stream));
            plateHandle.reserve(sizeof(uint64_t),stream);
            input={};input.type=OPTIX_CLUSTER_ACCEL_BUILD_TYPE_TEMPLATES_FROM_TRIANGLES;
            auto& t=input.triangles;t.flags=OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
            t.maxArgCount=1;t.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
            t.maxSbtIndexValue=sbt;t.maxUniqueSbtIndexCountPerArg=1;
            t.maxTotalTriangleCount=t.maxTriangleCountPerArg=PlateTriangles;
            t.maxTotalVertexCount=t.maxVertexCountPerArg=PlateVertices;
            build(ctx,input,templateArgs.p,plateData,plateHandle);
        }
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
        scratch.reserve(sizes.tempSizeInBytes,stream);templateClasSize.reserve(sizeof(uint32_t),stream);templateSizeResult.reserve(2);
        OptixClusterAccelBuildModeDesc desc{};desc.mode=OPTIX_CLUSTER_ACCEL_BUILD_MODE_GET_SIZES;
        desc.getSize.outputSizesBuffer=templateClasSize.p;desc.getSize.tempBuffer=scratch.p;desc.getSize.tempBufferSizeInBytes=scratch.bytes;
        check(optixClusterAccelBuild(ctx,stream,&desc,&input,templateArgs.p,0,0));
        check(cudaMemcpyAsync(templateSizeResult.data,ptr<void>(templateClasSize.p),sizeof(uint32_t),cudaMemcpyDeviceToHost,stream));
        if(detached) {
            templateSizeArguments<<<1,1,0,stream>>>(ptr<const CUdeviceptr>(plateHandle.p),ptr<OptixClusterAccelBuildInputTemplatesArgs>(templateArgs.p));
            check(cudaGetLastError());
            check(optixClusterAccelBuild(ctx,stream,&desc,&input,templateArgs.p,0,0));
            check(cudaMemcpyAsync(templateSizeResult.data+1,ptr<void>(templateClasSize.p),sizeof(uint32_t),cudaMemcpyDeviceToHost,stream));
        }
        // Initialization (or an increased SBT limit) only; normal selection,
        // animation and publication retain their asynchronous build chain.
        check(cudaStreamSynchronize(stream));
        templateClasStride=templateSizeResult.data[0];
        if(detached)templateClasStride=std::max(templateClasStride,templateSizeResult.data[1]);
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
        for(size_t i=0;i<b.settings.size();++i)
            b.stats.triangles-=b.uploadSurfaces.data[i].ice.detached*(GridSegments*GridSegments*2-PlateTriangles);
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
        ptr<float3>(p.staging.p),ptr<const CUdeviceptr>(p.templateHandle.p),ptr<const CUdeviceptr>(p.plateHandle.p),ptr<OptixClusterAccelBuildInputTemplatesArgs>(b.arguments.p),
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
        s.wrapTime();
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
            if(d.radius!=old.radius || d.width>old.width*2.f || std::max(std::abs(d.x-old.x),std::abs(d.z-old.z))>old.fadeEnd*.5f)return false;
        }
        return true;
    };
    // Publish a new binding together with its complete CLAS cut, even when the
    // largest SBT index stays the same (for example, swapping two materials).
    // Keep the falling object and its impact on the same frame.
    const bool paired=std::any_of(settings.begin(),settings.end(),[](const auto& s){
        return std::any_of(s.wakes.begin(),s.wakes.end(),[](const auto& w){
            return w.entryAspect>0.f && w.amplitude>0.f;
        });
    });
    const bool blocking=!interactive || paired || !sameBindings || p.banks[p.active].maxSbt!=maxSbt ||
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
            requested.weather.time=active.weather.time;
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
    p.initializeTemplate(ctx,maxSbt,std::any_of(settings.begin(),settings.end(),[](const Settings& s){
        return s.ice.amount>0.f && s.ice.resistance>0.f && !s.wakes.empty() && !s.fall.active();
    }));
    while(p.spectra.size()<settings.size()){p.spectra.emplace_back();p.generations.push_back(0);}
    if(p.shores.size()<settings.size())p.shores.resize(settings.size());
    for(size_t i=settings.size();i<p.flows.size();++i)
        if(p.flows[i])p.flows[i]->cells.release(p.stream);
    p.flows.resize(settings.size());
    while(b.fields.size()<settings.size()) {
        b.fields.push_back(std::make_unique<Buffer>());
        b.shipWaves.emplace_back();
        b.surf.emplace_back();b.flowFields.emplace_back();b.iceFields.emplace_back();b.fallCache.emplace_back();
        b.fieldTimes.push_back(std::numeric_limits<float>::quiet_NaN());
        b.fieldLoopDurations.push_back(0);b.fieldFoamLifetimes.push_back(0);b.fieldGenerations.push_back(0);
        b.fieldFoamShapes.push_back({});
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
        t.projection=view.projection;t.amplitude=s.rmsHeight()+.125f*s.wakeAmplitude();t.edgePixels=s.edgePixels;t.ellipse=s.ellipse;t.capacity=s.maxClusters;t.offset=offset;t.hashOffset=hashCapacity;
        t.amplitude+=s.rainExtent()+s.iceExtent();
        // The planar selector bounds displacement by eight amplitudes.
        // A sloping feeder can still rise metres above a glassy receiver.
        if(s.shore.outlet)t.amplitude+=.125f*s.shore.relief;
        if(s.shore.bounded())t.amplitude+=.25f*s.shore.height;
        if(s.infinite) {
            if(s.rainRate>0.f) {
                // A separate band keeps the tiny impact radius from driving
                // tessellation of the long waves, even on a still ocean.
                auto& rain=t.wakes[t.wakeCount++];
                const auto field=s.rainField();
                const float v=field.slopeVariance,k2=field.waveNumber2;
                rain.variance=make_float3(v/k2,v,v*k2);
                rain.bounds=make_float4(-FLT_MAX,-FLT_MAX,FLT_MAX,FLT_MAX);
            }
            t.planetRadius=s.planetRadius;
            if(!s.planetRadius) {t.center[0]=domains[i].x;t.center[2]=domains[i].z;}
            t.size[0]=t.size[1]=domains[i].width;t.ellipse=0;
            t.oceanFadeEnd=domains[i].fadeEnd;
            const auto& variance=p.spectra[i]->variance;
            std::copy(variance.begin(),variance.end(),t.variance);
            if(!s.shore.file.empty()) {
                const auto& coast=s.shore;
                const float radius=.5f*coast.width;
                const float grade=coast.outlet?.125f*coast.relief:0.f;
                const float h2=.09f*coast.height*coast.height;
                auto& region=t.wakes[t.wakeCount++];
                region.variance=make_float3(h2+grade*grade,h2*2.f+grade*grade,h2*12.f+grade*grade);
                region.bounds=make_float4(coast.center[0]-radius,coast.center[1]-radius,
                                          coast.center[0]+radius,coast.center[1]+radius);
                t.amplitude+=.25f*coast.height;
            }
            // Continue to refine the old track behind a turn. The region is
            // deliberately coarser than the active bow and stern envelopes.
            const auto interaction=p.flows[i]?p.flows[i]->solver.plan(s):flow::Solver{}.plan(s);
            if(interaction.mask) {
                auto& region=t.wakes[t.wakeCount++];
                const float span=interaction.cell*FlowSize;
                const float h2=.01f*s.wakeAmplitude()*s.wakeAmplitude();
                region.variance=make_float3(h2,12.f*h2,144.f*h2);
                region.bounds=make_float4(interaction.x,interaction.z,interaction.x+span,interaction.z+span);
            }
            for(const auto& w:s.wakes)if(w.amplitude>0.f || w.iceLoad>=1.f) {
                // A camera-independent bound also works on an otherwise flat ocean.
                // An impact's radius controls its envelope, not its wavelength.
                const float k=w.impulseDuration>0.f?
                    std::sqrt(std::max(1.f,w.entryAspect))*std::hypot(6.2831853f/w.wavelength,1.f/(.86f*w.width)):
                    6.2831853f/std::min(w.width,w.wavelength);
                const float h2=std::max(w.amplitude*w.amplitude,w.iceLoad>=1.f?.0004f:0.f);
                auto& region=t.wakes[t.wakeCount++];
                region.variance=make_float3(h2,h2*k*k,h2*k*k*k*k);
                const auto box=wakeBounds(s,w);
                region.bounds=make_float4(box[0],box[1],box[2],box[3]);
            }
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
    const bool cooperative=selectTopology && settings.size()==1 && settings.front().infinite &&
                           capacity>=4096 && p.cooperativeBlocks>1;
    if(selectTopology) {
        if(cooperative)p.counters.reserve(sizeof(tessellation::Counters),p.stream);
        p.workCut.reserve(capacity*sizeof(zeno_water_device::Patch),p.stream);p.split.reserve(capacity*sizeof(unsigned int),p.stream);
        p.hashKeys.reserve(hashCapacity*sizeof(tessellation::Key),p.stream);p.hashValues.reserve(hashCapacity*sizeof(unsigned int),p.stream);
        b.tessellationInputs.reserve(settings.size()*sizeof(TessellationInput),p.stream);
        b.tessellationStats.reserve(settings.size()*sizeof(TessellationStats),p.stream);
    }
    b.begin.record(p.stream);
    for(size_t i=0;i<settings.size();++i) {
        const auto& s=settings[i];auto& spectrum=*p.spectra[i];const uint32_t size=s.resolution*s.resolution;
        const uint32_t total=size*s.cascades;
        const float strength=spectrum.strength(s.choppiness);
        const bool horizontal=strength>0.f;
        const float lifetime=horizontal?s.foamLifetime:0.f;
        const bool loft=s.infinite && horizontal && s.foamThreshold<1.f;
        const auto shape=loft?make_float2(strength,s.foamThreshold):float2{};
        b.fields[i]->reserve(total*sizeof(float4)*(lifetime>0.f?3:horizontal?2:1),p.stream);
        const bool sheet=s.fall.active() && !s.fall.pool;
        if((!sheet && b.fieldTimes[i]!=s.time) || b.fieldLoopDurations[i]!=s.loopDuration ||
           shape.x!=b.fieldFoamShapes[i].x || shape.y!=b.fieldFoamShapes[i].y ||
           b.fieldFoamLifetimes[i]!=lifetime || b.fieldGenerations[i]!=p.generations[i]) {
            // When the fill count is already known, reserve the larger use
            // once. Growing between FFT and fill can pin an extra pool block.
            const size_t vertexBytes=(!selectTopology || !canReuseCut)?capacity*GridVertices*sizeof(float3):0;
            p.staging.reserve(std::max(spectrum.transformBytes,vertexBytes),p.stream);
            fft::evolve<<<dim3((size+255)/256,s.cascades),256,0,p.stream>>>(ptr<const float2>(spectrum.initial.p),ptr<float2>(p.staging.p),s.resolution,s.period,s.depth,s.time,s.loopDuration,horizontal,lifetime);
            fftCheck(cufftExecC2C(spectrum.plan,ptr<cufftComplex>(p.staging.p),ptr<cufftComplex>(p.staging.p),CUFFT_INVERSE));
            fft::packField<<<(total+255)/256,256,0,p.stream>>>(ptr<const float2>(p.staging.p),ptr<float4>(b.fields[i]->p),size,total,horizontal,lifetime>0.f);
            if(loft) {
                // The displacement plane also drives shadow, reflection
                // and previous-frame queries. Buoyancy samples liquid only.
                auto* h=ptr<float>(p.staging.p);
                auto* field=ptr<float4>(b.fields[i]->p);
                foam::loft<<<(total+255)/256,256,0,p.stream>>>(field,h,s.resolution,total,s.period,s.rmsHeight(),strength,s.foamThreshold,lifetime>0.f);
                foam::raiseField<<<(total+255)/256,256,0,p.stream>>>(field,h,s.resolution,total,s.period);
                check(cudaGetLastError());
            }
            b.fieldFoamShapes[i]=shape;
            b.fieldFoamLifetimes[i]=lifetime;
            b.fieldTimes[i]=s.time;b.fieldLoopDurations[i]=s.loopDuration;b.fieldGenerations[i]=p.generations[i];
        }
        auto& d=b.uploadSurfaces.data[i];d={};d.field=ptr<const float4>(b.fields[i]->p);d.ocean=domains[i];
        d.crestDepth=s.crestDepth;
        d.rain=s.rainField();
        std::copy(s.center.begin(),s.center.end(),d.center);std::copy(s.size.begin(),s.size.end(),d.size);
        d.foamThreshold=s.foamThreshold;d.foamLifetime=lifetime;
        if((horizontal && s.foamThreshold<1.f) || !s.shore.file.empty() ||
           std::any_of(s.wakes.begin(),s.wakes.end(),[](const auto& w){return w.foam>0.f && w.amplitude>0.f;})) {
            p.foamAtlas.prepare(p.stream,p.staging);
            d.foamTexture=p.foamAtlas.texture;
            const float cycles=s.loopDuration>0.f?std::max(1.f,std::round(s.loopDuration*.67f))/s.loopDuration:.67f;
            const float phase=6.283185307f*cycles*s.time;
            d.foamPulse=make_float2(std::cos(phase),std::sin(phase));
            d.bubbleTexture=p.foamAtlas.bubbles;
            d.bubblePhase=cycles*s.time-std::floor(cycles*s.time);
        }
        auto& map=p.shores[i];
        auto& surf=b.surf[i];
        if(!s.fall.active())b.fallCache[i]={};
        if(s.fall.active()) {
            if(map){map->cells.release(p.stream);map.reset();}
            const auto& in=b.settings[i].fall;
            auto& f=d.fall;
            f.count=unsigned(in.stations.size());f.length=in.length;f.level=in.level;f.height=in.height;
            f.speed=in.speed;f.thickness=in.thickness;f.approach=in.approach;
            f.turbulence=in.turbulence;f.breakup=in.breakup;f.aeration=in.aeration;
            f.mist=in.mist;f.spray=in.spray;f.foam=in.foam;f.time=s.time;
            f.freeze=s.ice.amount;f.iceDepth=s.ice.thickness;
            if(in.pool) {
                const float flow=1.f-f.freeze*f.freeze;
                f.mist*=flow;f.foam*=flow;f.spray*=flow;
            }
            f.flight=std::sqrt(2.f*f.height/9.81f);
            const float drop=f.height+std::max({.2f,2.f*f.thickness,.06f*f.height});
            f.scale=std::clamp(f.height*.02f,.05f,2.f);
            f.travel=std::min(f.approach,96.f*f.scale)/f.speed+std::sqrt(2.f*drop/9.81f);
            // Unwrap the crest's turn. Converging backwards rays become a
            // parallel reach along the mean heading, diverging ones fan out.
            if(!in.pool && f.approach>64.f*f.scale) {
                const auto& first=in.stations.front();
                float turn=0.f;
                for(size_t k=1;k<in.stations.size();++k) {
                    const auto& a=in.stations[k-1];
                    const auto& b=in.stations[k];
                    turn+=std::atan2(a[2]*b[3]-a[3]*b[2],a[2]*b[2]+a[3]*b[3]);
                }
                f.inletAngle=std::atan2(first[3],first[2])+.5f*std::max(0.f,turn);
                f.inletTurn=std::min(0.f,turn);
            }
            const auto inverse=mega::inverse(mega::compose(s.poolToWorld,s.objectToGeometry));
            std::copy(inverse.begin(),inverse.end(),f.worldToLocal);
            if(!surf)surf=std::make_unique<Buffer>();
            const size_t bytes=f.count*sizeof(float4);
            surf->reserve(bytes+(in.pool?FallMapSize*FallMapSize*sizeof(float):0),p.stream);
            f.stations=ptr<const float4>(surf->p);
            if(in.pool) {
                float x0=FLT_MAX,x1=-FLT_MAX,z0=FLT_MAX,z1=-FLT_MAX;
                for(const auto& q:in.stations) {
                    x0=std::min(x0,q[0]);x1=std::max(x1,q[0]);z0=std::min(z0,q[1]);z1=std::max(z1,q[1]);
                }
                const float margin=f.speed*f.flight+std::max(6.f,2.f*f.height+12.f*f.thickness);
                f.mapX=x0-margin;f.mapZ=z0-margin;
                f.mapScale=(FallMapSize-1)/(std::max(x1-x0,z1-z0)+2.f*margin);
                f.impact=ptr<const float>(surf->p+bytes);
            } else if(selectTopology) {
                auto& input=b.uploadTessellation.data[i];
                input.fall=f;input.riverAcross=f.length*1.3f;
                input.riverAlong=2.f*f.travel*std::sqrt(f.speed*f.speed+19.62f*drop);
                input.amplitude+=.45f*f.scale+.18f*f.thickness;
            }
            const auto& old=b.fallCache[i];
            if(old.stations!=in.stations || old.pool!=in.pool || old.speed!=in.speed ||
               old.thickness!=in.thickness || old.height!=in.height || old.length!=in.length) {
                check(cudaMemcpyAsync(ptr<void>(surf->p),in.stations.data(),bytes,cudaMemcpyHostToDevice,p.stream));
                if(in.pool) {
                    bakeLanding<<<FallMapSize*FallMapSize/128,128,0,p.stream>>>(f,ptr<float>(surf->p+bytes));
                    check(cudaGetLastError());
                }
                b.fallCache[i]=in;
            }
        } else if(!s.shore.file.empty()) {
            if(!map)map=std::make_unique<Impl::ShoreMap>();
            map->solver.prepare(s,[&](size_t count) {
                map->cells.reserve(count*sizeof(float4),p.stream);
                return ptr<float4>(map->cells.p);
            },p.stream);
            if(!surf)surf=std::make_unique<Buffer>();
            const size_t pixels=map->solver.pixels();
            if(s.shore.bounded() && selectTopology) {
                auto& input=b.uploadTessellation.data[i];
                input.lakeCount=unsigned(map->solver.map.roots.size());
                if(input.lakeCount>input.capacity)
                    throw std::runtime_error("Water surface needs "+std::to_string(input.lakeCount)+
                        " clusters. Increase maxClusters for this water surface");
                input.lakeRoots=map->solver.roots;
            }
            const auto guideBytes=s.shore.riverBlocks?2*map->solver.map.size*sizeof(float4):0;
            const size_t detailBytes=map->solver.bank.samples()*sizeof(uint2);
            surf->reserve(guideBytes+detailBytes+pixels*(sizeof(float4)+sizeof(uint2)+(s.shore.bounded()?sizeof(float):0)),p.stream);
            auto* waves=ptr<float4>(surf->p+guideBytes);
            d.shore=map->solver.update(s,waves,reinterpret_cast<uint2*>(waves+pixels),p.stream);
            if(guideBytes) {
                // The solver can change its inputs while rays still use the previous bank.
                check(cudaMemcpyAsync(ptr<void>(surf->p),d.shore.river.banks,guideBytes,cudaMemcpyDeviceToDevice,p.stream));
                d.shore.river.banks=ptr<const float4>(surf->p);
                if(selectTopology) {
                    auto& input=b.uploadTessellation.data[i];
                    input.river=d.shore.river;
                    input.riverAcross=map->solver.map.across;input.riverAlong=map->solver.map.along;
                }
            }
            check(cudaGetLastError());
        } else {
            if(surf){surf->release(p.stream);surf.reset();}
            if(map){map->cells.release(p.stream);map.reset();}
        }
        auto& ice=b.iceFields[i];
        const auto iceSize=shore::iceBytes(s,d.shore.size);
        if(iceSize) {
            if(!ice)ice=std::make_unique<Buffer>();
            ice->reserve(iceSize,p.stream);
        } else if(ice) {
            ice->release(p.stream);ice.reset();
        }
        d.wakeCount=unsigned(s.wakes.size());
        auto& interaction=p.flows[i];
        auto& output=b.flowFields[i];
        const auto frame=interaction?interaction->solver.plan(s):flow::Solver{}.plan(s);
        if(frame.mask) {
            if(!interaction)interaction=std::make_unique<Impl::Interaction>();
            if(!output)output=std::make_unique<Buffer>();
            interaction->cells.reserve(flow::workspaceBytes(true,s.localFlip),p.stream);
            const size_t liquidBytes=flow::outputBytes;
            const bool aerated=frame.scattering>0.f;
            const bool fineFilm=std::any_of(s.wakes.begin(),s.wakes.end(),[](const auto& w) {
                return w.impulseDuration==0.f && w.foam>0.f && w.amplitude>0.f;
            });
            const size_t filmOffset=liquidBytes+(aerated?flow::profileBytes:0);
            output->reserve(filmOffset+(fineFilm?flow::filmPixels:0),p.stream);
            auto* store=ptr<flow::Storage>(interaction->cells.p);
            d.flow=interaction->solver.update(frame,store,ptr<float4>(output->p),p.stream);
            if(aerated) {
                // The FFT, histogram and tessellator use the staging buffer
                // successively on the same stream. Only the packed bank survives.
                constexpr size_t bytes=flow::pixels*BubbleLayers*sizeof(unsigned);
                p.staging.reserve(bytes,p.stream);
                auto* bins=ptr<unsigned>(p.staging.p);
                auto* layers=ptr<unsigned>(output->p+liquidBytes);
                check(cudaMemsetAsync(bins,0,bytes,p.stream));
                flow::depositBubbles<<<flow::capacity/256,256,0,p.stream>>>(store->white.drops,bins,d.flow);
                flow::bubbleProfile<<<flow::pixels/256,256,0,p.stream>>>(d.flow.cells,bins,layers);
                check(cudaGetLastError());
                d.flow.bubbleLayers=layers;
            }
            if(fineFilm) {
                // Reuse the bubble histogram workspace after its last read.
                constexpr size_t bytes=flow::filmPixels*sizeof(unsigned);
                p.staging.reserve(bytes,p.stream);
                auto* bins=ptr<unsigned>(p.staging.p);
                auto* film=ptr<unsigned char>(output->p+filmOffset);
                check(cudaMemsetAsync(bins,0,bytes,p.stream));
                flow::depositFilm<<<flow::capacity/256,256,0,p.stream>>>(store->white.drops,bins,d.flow);
                flow::filterFilm<<<dim3(FilmSize/32,FilmSize/8),dim3(32,8),0,p.stream>>>(
                    bins,film,d.flow.scale*FilmScale);
                check(cudaGetLastError());
                d.flow.film=film;
            }
        } else {
            if(output){output->release(p.stream);output.reset();}
            if(interaction){interaction->cells.release(p.stream);interaction.reset();}
        }
        auto& ships=b.shipWaves[i];
        for(unsigned j=0;j<ships.size();++j) {
            auto& ship=ships[j];
            auto& source=d.wakes[j];
            if(j<d.wakeCount)source.wake=s.wakes[j];
            if(j>=d.wakeCount || !kelvin::moving(source.wake)) {
                if(ship) {
                    ship->heights.release(p.stream);ship->whitewater.release(p.stream);
                    ship.reset();
                }
                continue;
            }
            if(!ship)ship=std::make_unique<Impl::Bank::ShipWave>();
            ship->heights.reserve(kelvin::gridBytes,p.stream);
            source.grid=ship->cache.update(s,source.wake,ptr<float>(ship->heights.p),p.stream);
            if(source.wake.foam>0.f && d.flow.blend[j]<1.f) {
                ship->whitewater.reserve(whitewater::bytes,p.stream);
                whitewater::evaluate(source.grid,source.wake,s.foamSources[j],s.conditions,ptr<unsigned>(ship->whitewater.p),p.stream);
            } else ship->whitewater.release(p.stream);
        }
        d.choppiness=strength;d.period=s.period;d.amplitude=s.rmsHeight();d.boundaryWidth=s.boundaryWidth;d.resolution=s.resolution;d.cascades=s.cascades;d.ellipse=s.ellipse;d.sbt=s.sbt;
        std::copy(s.objectToGeometry.begin(),s.objectToGeometry.end(),d.objectToGeometry);
        const auto inverse=mega::inverse(s.objectToGeometry);std::copy(inverse.begin(),inverse.end(),d.geometryToObject);
        d.clusterIdBase=s.clusterIdBase;d.flipWinding=mega::determinant(s.objectToGeometry)<0.;
        d.transformed=s.objectToGeometry!=mega::Identity;
        for(unsigned band=0;band<s.cascades;++band) {
            const auto m=spectrum.variance[band];
            const auto axis=spectrum.direction[band];
            d.slopeMoments[band]={m.y,m.y>0.f?m.z/m.y:0.f,axis.x,axis.y};
        }
        shore::prepareIce(d,b.settings[i],map?&map->solver:nullptr,
                          ice?ptr<unsigned char>(ice->p):nullptr,p.stream);
        if(d.ice.breaks && !s.fall.active()) {
            const unsigned count=d.wakeCount*2*zeno_water_device::IceRows;
            if(selectTopology) {
                auto& input=b.uploadTessellation.data[i];
                if(input.capacity>=count+std::max(64u,input.lakeCount))input.plates=count;
                d.ice.detached=input.plates;
            } else d.ice.detached=p.banks[p.active].uploadSurfaces.data[i].ice.detached;
        }
    }
    b.fftEnd.record(p.stream);
    unsigned int fillClusters=unsigned(capacity);
    if(selectTopology) {
        auto* inputs=ptr<TessellationInput>(b.tessellationInputs.p);
        check(cudaMemcpyAsync(inputs,b.uploadTessellation.data,settings.size()*sizeof(TessellationInput),cudaMemcpyHostToDevice,p.stream));
        auto* cut=ptr<zeno_water_device::Patch>(p.workCut.p);
        auto* keys=ptr<tessellation::Key>(p.hashKeys.p);
        auto* values=ptr<unsigned>(p.hashValues.p);
        auto* split=ptr<unsigned>(p.split.p);
        auto* stats=ptr<TessellationStats>(b.tessellationStats.p);
        if(cooperative) {
            auto* counters=ptr<tessellation::Counters>(p.counters.p);
            void* args[]={&inputs,&cut,&keys,&values,&split,&stats,&counters};
            check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(tessellation::selectOcean),
                                              p.cooperativeBlocks,256,args,0,p.stream));
        } else {
            tessellation::select<<<unsigned(settings.size()),256,0,p.stream>>>(inputs,cut,keys,values,split,stats);
        }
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
        const auto* current=ptr<const zeno_water_device::Surface>(bank.surfaces.p);
        directory.slots[slot] = {current,
                                 p.matchesMotionHistory(bank)?current:ptr<const zeno_water_device::Surface>(p.motionSurfaces.p),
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
    if(p.matchesMotionHistory(bank))return;
    if(p.haveMotionCopy)check(cudaEventSynchronize(p.motionCopied.event));
    const auto count=unsigned(bank.settings.size());p.motionUpload.reserve(count);
    while(p.motionFields.size()<count)p.motionFields.push_back(std::make_unique<Buffer>());
    for(unsigned i=0;i<count;++i) {
        auto surface=bank.uploadSurfaces.data[i];
        // Motion evaluates positions only. The first plane carries height and
        // both horizontal offsets; normal derivatives and foam stay in the render bank.
        const auto bytes=size_t(surface.resolution)*surface.resolution*surface.cascades*sizeof(float4);
        const auto profileBytes=surface.fall.count*sizeof(float4);
        const auto fallBytes=profileBytes+(surface.fall.impact?FallMapSize*FallMapSize*sizeof(float):0);
        const auto iceBytes=shore::iceBytes(bank.settings[i],surface.shore.size);
        if(!sameFields) {
            size_t total=bytes+fallBytes+size_t(surface.shore.size)*surface.shore.size*sizeof(float4)+iceBytes;
            if(surface.flow.cells)total+=flow::outputBytes;
            for(unsigned j=0;j<surface.wakeCount;++j)
                if(surface.wakes[j].grid.heights)total+=kelvin::gridBytes;
            p.motionFields[i]->reserve(total,0);
            check(cudaMemcpyAsync(ptr<void>(p.motionFields[i]->p),surface.field,bytes,cudaMemcpyDeviceToDevice,0));
        }
        // Own each moving source's history before either render bank can be reused.
        auto dst=p.motionFields[i]->p+bytes;
        if(fallBytes) {
            if(!sameFields)check(cudaMemcpyAsync(ptr<void>(dst),surface.fall.stations,fallBytes,cudaMemcpyDeviceToDevice,0));
            surface.fall.stations=ptr<const float4>(dst);
            if(surface.fall.impact)surface.fall.impact=ptr<const float>(dst+profileBytes);
            dst+=fallBytes;
        }
        if(surface.shore.cells) {
            const size_t size=size_t(surface.shore.size)*surface.shore.size*sizeof(float4);
            if(!sameFields)check(cudaMemcpyAsync(ptr<void>(dst),surface.shore.cells,size,cudaMemcpyDeviceToDevice,0));
            surface.shore.cells=ptr<const float4>(dst);
            surface.shore.contact=nullptr;
            surface.shore.lakeDepth=nullptr;
            surface.shore.river={}; // Motion samples XZ directly from the previous height field.
            dst+=size;
        }
        if(surface.flow.cells) {
            const auto n=flow::outputBytes;
            if(!sameFields)check(cudaMemcpyAsync(ptr<void>(dst),surface.flow.cells,n,cudaMemcpyDeviceToDevice,0));
            surface.flow.cells=ptr<const float4>(dst);
            surface.flow.bubbleLayers=nullptr;
            surface.flow.film=nullptr;
            dst+=n;
        }
        for(unsigned j=0;j<surface.wakeCount;++j) {
            auto& grid=surface.wakes[j].grid;
            grid.whitewater=nullptr;
            if(!grid.heights)continue;
            if(!sameFields)check(cudaMemcpyAsync(ptr<void>(dst),grid.heights,kelvin::gridBytes,cudaMemcpyDeviceToDevice,0));
            grid.heights=ptr<const float>(dst);
            dst+=kelvin::gridBytes;
        }
        if(iceBytes) {
            if(!sameFields)check(cudaMemcpyAsync(ptr<void>(dst),ptr<void>(bank.iceFields[i]->p),
                                                iceBytes,cudaMemcpyDeviceToDevice,0));
            if(surface.ice.bed)surface.ice.bed=ptr<const float3>(dst);
            dst+=size_t(surface.shore.size)*surface.shore.size*sizeof(float3);
            if(surface.ice.breaks) {
                surface.ice.breaks=ptr<const zeno_water_device::IceBreak>(dst);
                dst+=surface.wakeCount*sizeof(zeno_water_device::IceBreak);
            }
            if(surface.ice.mask)surface.ice.mask=ptr<const unsigned char>(dst);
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
const Settings* Runtime::activeSettings() const {
    const auto& p=*impl;
    return p.active<0 || p.banks[p.active].settings.empty()?nullptr:&p.banks[p.active].settings.front();
}
zeno_water_device::Launch Runtime::launch() const {
    if(impl->active<0)return {};const auto& b=impl->banks[impl->active];
    return {ptr<const zeno_water_device::Surface>(b.surfaces.p),ptr<const zeno_water_device::Patch>(b.patches.p),uint32_t(b.settings.size()),b.stats.clusters};
}
Statistics Runtime::statistics() const {
    const auto& p=*impl;Statistics s=p.active>=0?p.banks[p.active].stats:Statistics{};s.pending=p.pending>=0 || p.selection.bank>=0;
    s.bytes=p.plateData.bytes+p.plateHandle.bytes+p.plateIndices.bytes+
            p.foamAtlas.bytes()+p.staging.bytes+p.scratch.bytes+p.templateData.bytes+p.templateHandle.bytes+p.templateArgs.bytes+p.templateClasSize.bytes+
        p.counters.bytes+p.workCut.bytes+p.hashKeys.bytes+p.hashValues.bytes+p.split.bytes;
    for(const auto& b:p.banks) {
        s.bytes+=b.patches.bytes+b.surfaces.bytes+b.arguments.bytes+b.clas.bytes+b.clasHandles.bytes+b.gas.bytes+b.gasHandle.bytes+b.gasArgs.bytes+b.tessellationInputs.bytes+b.tessellationStats.bytes+b.tessellationTotal.bytes+b.instanceTransforms.bytes;
        for(const auto& field:b.fields)s.bytes+=field->bytes;
        for(const auto& surf:b.surf)if(surf)s.bytes+=surf->bytes;
        for(const auto& output:b.flowFields)if(output)s.bytes+=output->bytes;
        for(const auto& output:b.iceFields)if(output)s.bytes+=output->bytes;
        for(const auto& ships:b.shipWaves)for(const auto& ship:ships)if(ship)s.bytes+=ship->heights.bytes+ship->whitewater.bytes;
    }
    for(const auto& spectrum:p.spectra)if(spectrum)s.bytes+=spectrum->initial.bytes+spectrum->workspace.bytes;
    s.bytes+=p.motionSurfaces.bytes;
    for(const auto& field:p.motionFields)s.bytes+=field->bytes;
    for(const auto& map:p.shores)if(map)s.bytes+=map->cells.bytes;
    for(const auto& interaction:p.flows)if(interaction)s.bytes+=interaction->cells.bytes;
    return s;
}
}
