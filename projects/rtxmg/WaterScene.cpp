#include "WaterScene.h"
#include "WaterReconstruction.h"
#include "ScenePlacements.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace zeno::water {
void projectCaustics(const zeno_water_device::Surface*,zeno_water_device::CausticMap,float,float*,uint2*);
namespace {
void check(cudaError_t error){if(error)throw std::runtime_error(std::string("Water scene CUDA: ")+cudaGetErrorString(error));}
using zeno_water_device::CausticMap;
using zeno_water_device::CausticSize;
constexpr size_t ScratchBytes=sizeof(float4)*CausticSize*CausticSize;
constexpr size_t mapBytes() {
    size_t bytes=0;
    for(unsigned i=0;i<zeno_water_device::CausticLevels;++i)
        bytes+=sizeof(uint2)*(CausticSize>>i)*(CausticSize>>i);
    return bytes;
}
constexpr unsigned MapLimit=4;
static_assert(ScratchBytes+MapLimit*mapBytes()<16u*1024*1024);
bool sameMap(const CausticMap& a,const CausticMap& b) {
    return a.texels==b.texels && a.origin.x==b.origin.x && a.origin.y==b.origin.y && a.pitch==b.pitch &&
           a.sun.x==b.sun.x && a.sun.y==b.sun.y && a.sun.z==b.sun.z && a.ior==b.ior &&
           a.depths.w==b.depths.w;
}
bool equal(const zeno_water_device::Launch& a,const zeno_water_device::Launch& b) {
    return a.surfaces==b.surfaces && a.patches==b.patches && a.surfaceCount==b.surfaceCount &&
           a.patchCount==b.patchCount && sameMap(a.caustics,b.caustics) &&
           std::memcmp(&a.interfaceSun,&b.interfaceSun,sizeof(a.interfaceSun))==0;
}

zeno_water_device::SunInterface sunInterface(const SceneSurface& input) {
    const auto& s=input.settings;
    const auto& o=input.caustics;
    if(!input.visible || o.ior<=1.f || !s.instanceTransforms.empty())return {};
    const auto inv=mega::inverse(mega::compose(s.poolToWorld,s.objectToGeometry));
    const float len=std::hypot(inv[4],inv[5],inv[6]);
    if(!(len>0.f) || !(inv[4]*o.sun.x+inv[5]*o.sun.y+inv[6]*o.sun.z>.02f*len))return {};
    auto row=[&](int axis,float scale) {
        const auto i=axis*4;
        return float4{inv[i]*scale,inv[i+1]*scale,inv[i+2]*scale,(inv[i+3]-s.center[axis])*scale};
    };
    return {row(1,1.f/len),s.infinite?float4{}:row(0,2.f/s.size[0]),
            s.infinite?float4{}:row(2,2.f/s.size[1]),o.sun,o.cosAngle,1.f/o.ior,o.fadeDepth/len,unsigned(s.ellipse)};
}

// Each body has its own fixed lattice. Quantize the pitch and snap the
// window to blocks of eight texels so moving the camera doesn't slide waves.
CausticMap projection(const SceneSurface& input,const View& view) {
    const auto& optics=input.caustics;
    const auto& s=input.settings;
    if(!input.visible || optics.ior<=1.f || !s.instanceTransforms.empty() ||
       (s.amplitude==0.f && s.shore.file.empty() && s.wakes.empty()))return {};
    const auto inv=mega::inverse(mega::compose(s.poolToWorld,s.objectToGeometry));
    auto rotate=[&](int i){return inv[i]*optics.sun.x+inv[i+1]*optics.sun.y+inv[i+2]*optics.sun.z;};
    float3 sun{rotate(0),rotate(4),rotate(8)};
    const float length=std::hypot(sun.x,sun.y,sun.z);
    if(!(sun.y>.02f*length))return {};
    sun={sun.x/length,sun.y/length,sun.z/length};
    const float pitch=std::max(.015625f,std::ceil(optics.spacing*24.f)*.015625f);
    auto eye=mega::point(inv,view.eye);
    // Favor the visible half of the patch. Normalize the view direction in
    // local coordinates so a scaled pool still covers the camera.
    const auto front=[&](int i){return inv[i]*view.front[0]+inv[i+1]*view.front[1]+inv[i+2]*view.front[2];};
    const float advance=.22f*CausticSize*pitch/std::max(1.e-8f,std::hypot(front(0),front(4),front(8)));
    eye[0]+=advance*front(0);
    eye[2]+=advance*front(8);
    auto origin=[&](int axis,int dim) {
        const float center=!s.infinite && s.size[dim]<=.75f*CausticSize*pitch?s.center[axis]:eye[axis];
        return (std::round(center/(8.f*pitch))*8.f-.5f*CausticSize)*pitch;
    };
    const float z=optics.focusDepth;
    return {nullptr,{origin(0,0),origin(2,1)},pitch,sun,optics.ior,
            {std::min(.25f,.125f*z),std::min(1.f,.375f*z),std::min(3.f,.75f*z),z}};
}
}
struct SceneRuntime::Impl {
    struct Source {
        std::unique_ptr<Runtime> runtime;
        unsigned slot=0;
        bool visible=false;
        uint64_t nativeVersion=0,version=0,nativeContentVersion=0,contentVersion=0;
        CausticMap map{};
        zeno_water_device::SunInterface interfaceSun{};
        uint2* texels=nullptr;
        float spacing=0;
        ~Source(){if(texels)cudaFreeAsync(texels,0);}
    };
    float* scratch=nullptr;
    std::map<std::string,Source> sources;
    std::vector<PublishedSurface> published;
    std::vector<zeno_water_device::Launch> directory;
    zeno_water_device::Launch* deviceDirectory=nullptr;
    zeno_water_device::Launch* upload=nullptr;
    cudaEvent_t copied{};
    bool haveCopy=false;
    using HitMask=zeno_water_device::HitMask;
    struct Feedback {
        uint64_t detail=0,waves=0;
        Demand demand(unsigned slot) const {
            const auto bit=1ull<<slot;
            return (detail&bit)?Demand::Detail:(waves&bit)?Demand::Waves:Demand::None;
        }
    };
    Feedback previous{};
    HitMask *deviceHits=nullptr,*hostHits=nullptr;
    cudaEvent_t hitsReady{};
    bool collecting=false,reading=false;
    uint64_t slots=0,nextVersion=0,nextContentVersion=0,sunMask=0;
    Statistics stats;
    uint64_t stabilizedOceans=0,choppyOceans=0;
    WaterReconstruction reconstruction;
    Impl() {
        try {
            check(cudaHostAlloc(reinterpret_cast<void**>(&upload),sizeof(*upload)*zeno_water_device::MaxSceneSurfaces,cudaHostAllocDefault));
            check(cudaMallocAsync(reinterpret_cast<void**>(&deviceDirectory),sizeof(*deviceDirectory)*zeno_water_device::MaxSceneSurfaces,0));
            check(cudaEventCreateWithFlags(&copied,cudaEventDisableTiming));
            check(cudaHostAlloc(reinterpret_cast<void**>(&hostHits),sizeof(HitMask),cudaHostAllocDefault));
            check(cudaMallocAsync(reinterpret_cast<void**>(&deviceHits),sizeof(HitMask),0));
            check(cudaEventCreateWithFlags(&hitsReady,cudaEventDisableTiming));
        } catch(...) {
            if(hostHits)cudaFreeHost(hostHits);
            if(deviceHits)cudaFreeAsync(deviceHits,0);
            if(upload)cudaFreeHost(upload);
            if(deviceDirectory)cudaFreeAsync(deviceDirectory,0);
            if(copied)cudaEventDestroy(copied);
            throw;
        }
    }
    ~Impl() {
        sources.clear();
        if(scratch)cudaFreeAsync(scratch,0);
        if(reading)cudaEventSynchronize(hitsReady);
        if(hostHits)cudaFreeHost(hostHits);
        if(deviceHits)cudaFreeAsync(deviceHits,0);
        if(hitsReady)cudaEventDestroy(hitsReady);
        if(haveCopy)cudaEventSynchronize(copied);
        if(upload)cudaFreeHost(upload);
        if(deviceDirectory)cudaFreeAsync(deviceDirectory,0);
        if(copied)cudaEventDestroy(copied);
    }
    // One asynchronous readback per interactive launch. Missing or late
    // feedback keeps all sources active, without waiting on the render stream.
    Feedback beginFeedback(bool interactive) {
        collecting=false;
        constexpr Feedback full{~uint64_t(0),0};
        Feedback hits=full;
        if(reading) {
            const auto status=cudaEventQuery(hitsReady);
            if(status==cudaErrorNotReady)return full;
            check(status);
            reading=false;
            hits={};
            for(auto word:hostHits->detail)hits.detail|=word;
            for(auto word:hostHits->waves)hits.waves|=word;
        }
        if(!interactive)return full;
        // The renderer orders its ray stream after stream 0's resource updates.
        check(cudaMemsetAsync(deviceHits,0,sizeof(HitMask),0));
        collecting=true;
        // Require two complete misses before lowering demand. A single hit
        // raises it immediately, independently for each surface.
        const Feedback recent{hits.detail|previous.detail,hits.waves|previous.waves};
        previous=hits;
        return recent;
    }
    unsigned allocateSlot() {
        for(unsigned slot=0;slot<zeno_water_device::MaxSceneSurfaces;++slot)if(!(slots&(1ull<<slot))) {
            slots|=1ull<<slot;return slot;
        }
        throw std::runtime_error("Too many independent water surfaces (maximum 64)");
    }
};
SceneRuntime::SceneRuntime():impl(std::make_unique<Impl>()){}
SceneRuntime::~SceneRuntime()=default;
bool SceneRuntime::update(OptixDeviceContext context,uint32_t maxSbt,const std::vector<SceneSurface>& surfaces,View view,bool interactive) {
    const auto begin=std::chrono::steady_clock::now();auto& p=*impl;bool changed=false;
    const auto hits=p.beginFeedback(interactive);
    std::set<std::string> live;
    for(const auto& input:surfaces)if(!live.insert(input.key).second)throw std::runtime_error("Duplicate water resource: "+input.key);
    for(auto it=p.sources.begin();it!=p.sources.end();) {
        if(live.count(it->first)){++it;continue;}
        p.slots&=~(1ull<<it->second.slot);it=p.sources.erase(it);changed=true;
    }
    p.stabilizedOceans=0;
    p.choppyOceans=0;
    Statistics total{};total.minDepth=~0u;total.reusedTopology=true;
    unsigned maps=0;
    for(const auto& input:surfaces) {
        auto inserted=p.sources.try_emplace(input.key);auto& source=inserted.first->second;
        if(inserted.second){source.slot=p.allocateSlot();source.version=++p.nextVersion;changed=true;}
        bool sourceChanged=source.visible!=input.visible,contentChanged=sourceChanged;source.visible=input.visible;
        if(input.visible) {
            if(!source.runtime)source.runtime=std::make_unique<Runtime>();
            auto settings=input.settings;settings.clusterIdBase=source.slot*zeno_water_device::ObjectClusterSpan;
            if(settings.infinite && settings.choppiness>0.f)p.choppyOceans|=1ull<<source.slot;
            if(settings.infinite && settings.stabilizeRR)p.stabilizedOceans|=1ull<<source.slot;
            settings.stabilizeRR=false; // Changing this setting never invalidates geometry.
            source.runtime->update(context,maxSbt,{settings},view,interactive,
                                   sourceChanged?Demand::Detail:hits.demand(source.slot));
            const auto s=source.runtime->statistics();sourceChanged|=source.nativeVersion!=s.revision;
            contentChanged|=source.nativeContentVersion!=s.contentRevision;
            source.nativeContentVersion=s.contentRevision;
            if(source.nativeVersion!=s.revision) {
                total.fftMs+=s.fftMs;total.tessellationMs+=s.tessellationMs;total.clasMs+=s.clasMs;total.gasMs+=s.gasMs;
                total.reusedTopology&=s.reusedTopology;
            }
            source.nativeVersion=s.revision;total.clusters+=s.clusters;total.triangles+=s.triangles;
            total.topologyRevision+=s.topologyRevision;
            total.minDepth=std::min(total.minDepth,s.minDepth);total.maxDepth=std::max(total.maxDepth,s.maxDepth);
            total.effectiveEdgePixels=std::max(total.effectiveEdgePixels,s.effectiveEdgePixels);
            total.pending|=s.pending;total.qualityLimited|=s.qualityLimited;
        }
        if(source.runtime)total.bytes+=source.runtime->statistics().bytes;
        if(sourceChanged){source.version=++p.nextVersion;changed=true;}
        if(contentChanged)source.contentVersion=++p.nextContentVersion;
        source.interfaceSun=sunInterface(input);
        auto map=projection(input,view);
        if(map.pitch>0.f && source.runtime->handle() && maps<MapLimit) {
            ++maps;
            if(!p.scratch)check(cudaMallocAsync(reinterpret_cast<void**>(&p.scratch),ScratchBytes,0));
            if(!source.texels)check(cudaMallocAsync(reinterpret_cast<void**>(&source.texels),mapBytes(),0));
            map.texels=source.texels;
            // Use the published bank even when the next pose is being built.
            // Scene uploads and projection precede the existing ray-stream
            // fence. The end-of-render fence protects reuse on stream zero.
            if(contentChanged || !sameMap(map,source.map) || source.spacing!=input.caustics.spacing) {
                if(!sourceChanged && hits.demand(source.slot)==Demand::None) {
                    map={}; // Cold view reentry uses direct evaluation until the next update.
                } else {
                    projectCaustics(source.runtime->launch().surfaces,map,input.caustics.spacing,p.scratch,source.texels);
                    source.runtime->rendered(0,true);
                    source.spacing=input.caustics.spacing;
                }
            }
            total.bytes+=mapBytes();
        } else {
            map={};
            if(source.texels){check(cudaFreeAsync(source.texels,0));source.texels=nullptr;}
        }
        source.map=map;
    }
    if(!maps && p.scratch){check(cudaFreeAsync(p.scratch,0));p.scratch=nullptr;}
    if(p.scratch)total.bytes+=ScratchBytes;
    if(!p.stabilizedOceans)p.reconstruction.clearGrid();
    if(!p.choppyOceans)p.reconstruction.clearHistory();
    std::vector<zeno_water_device::Launch> directory;
    p.sunMask=0;
    p.published.clear();p.published.reserve(p.sources.size());
    for(const auto& [key,source]:p.sources) {
        if(directory.size()<=source.slot)directory.resize(source.slot+1);
        const auto handle=source.visible && source.runtime?source.runtime->handle():0;
        if(handle) {
            directory[source.slot]=source.runtime->launch();
            directory[source.slot].caustics=source.map;
            directory[source.slot].interfaceSun=source.interfaceSun;
            if(source.interfaceSun.eta>0.f)p.sunMask|=1ull<<source.slot;
        }
        p.published.push_back({key,handle,source.version,source.contentVersion});
    }
    const bool directoryChanged=directory.size()!=p.directory.size() ||
        !std::equal(directory.begin(),directory.end(),p.directory.begin(),equal);
    if(directoryChanged) {
        if(p.haveCopy)check(cudaEventSynchronize(p.copied));
        std::copy(directory.begin(),directory.end(),p.upload);
        if(!directory.empty())check(cudaMemcpyAsync(p.deviceDirectory,p.upload,directory.size()*sizeof(*p.upload),cudaMemcpyHostToDevice,0));
        check(cudaEventRecord(p.copied,0));p.haveCopy=true;p.directory=std::move(directory);
    }
    total.bytes+=sizeof(zeno_water_device::Launch)*zeno_water_device::MaxSceneSurfaces+sizeof(Impl::HitMask);
    total.revision=p.stats.revision+(changed?1:0);if(total.minDepth==~0u)total.minDepth=0;
    total.contentRevision=p.nextContentVersion;
    total.submitMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    p.stats=total;return changed;
}
void SceneRuntime::rendered(cudaStream_t stream,bool auxiliary) {
    if(!auxiliary && impl->collecting) {
        check(cudaMemcpyAsync(impl->hostHits,impl->deviceHits,sizeof(Impl::HitMask),cudaMemcpyDeviceToHost,stream));
        check(cudaEventRecord(impl->hitsReady,stream));
        impl->reading=true;
        impl->collecting=false;
    }
    for(auto& [_,source]:impl->sources)if(source.visible && source.runtime)source.runtime->rendered(stream,auxiliary);
}
zeno_water_device::SceneLaunch SceneRuntime::launch() const {
    return {impl->deviceDirectory,unsigned(impl->directory.size()),impl->collecting?impl->deviceHits:nullptr,impl->sunMask};
}
void SceneRuntime::resolveMotion(const SurfaceMotionInput& input) {
    std::array<Runtime*, zeno_water_device::MaxSceneSurfaces> sources;
    size_t count = 0;
    for (auto& [_, source] : impl->sources)
        if (source.visible && source.runtime)
            sources[count++] = source.runtime.get();
    Runtime::resolveMotion(input, sources.data(), count);
}
bool SceneRuntime::hasChoppyOcean() const { return impl->choppyOceans!=0; }
void SceneRuntime::stabilizeOcean(const SurfaceMotionHit* hits,const float2* motion,const float4* raw,
                                  float3* output,unsigned width,unsigned height,unsigned frame,cudaSurfaceObject_t image) {
    impl->reconstruction.apply(impl->stabilizedOceans,impl->choppyOceans,hits,motion,raw,
                               output,width,height,frame,image);
}
void SceneRuntime::commitMotion() {
    for(auto& [_,source]:impl->sources)if(source.visible && source.runtime)source.runtime->commitMotion();
}
void SceneRuntime::clearMotion() {
    impl->reconstruction.clear();
    for(auto& [_,source]:impl->sources)if(source.runtime)source.runtime->clearMotion();
}
const std::vector<PublishedSurface>& SceneRuntime::publications() const {return impl->published;}
Statistics SceneRuntime::statistics() const {
    auto s=impl->stats;
    s.bytes+=impl->reconstruction.bytes();
    return s;
}
} // namespace zeno::water
