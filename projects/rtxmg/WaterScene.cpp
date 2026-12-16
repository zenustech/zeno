#include "WaterScene.h"
#include "WaterReconstruction.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace zeno::water {
namespace {
void check(cudaError_t error){if(error)throw std::runtime_error(std::string("Water scene CUDA: ")+cudaGetErrorString(error));}
bool equal(const zeno_water_device::Launch& a,const zeno_water_device::Launch& b) {
    return a.surfaces==b.surfaces && a.patches==b.patches && a.surfaceCount==b.surfaceCount && a.patchCount==b.patchCount;
}
}
struct SceneRuntime::Impl {
    struct Source {
        std::unique_ptr<Runtime> runtime;
        unsigned slot=0;
        bool visible=false;
        uint64_t nativeVersion=0,version=0,nativeContentVersion=0,contentVersion=0;
    };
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
    uint64_t slots=0,nextVersion=0,nextContentVersion=0;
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
    }
    if(!p.stabilizedOceans)p.reconstruction.clearGrid();
    if(!p.choppyOceans)p.reconstruction.clearHistory();
    std::vector<zeno_water_device::Launch> directory;
    p.published.clear();p.published.reserve(p.sources.size());
    for(const auto& [key,source]:p.sources) {
        if(directory.size()<=source.slot)directory.resize(source.slot+1);
        const auto handle=source.visible && source.runtime?source.runtime->handle():0;
        if(handle)directory[source.slot]=source.runtime->launch();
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
    return {impl->deviceDirectory,unsigned(impl->directory.size()),impl->collecting?impl->deviceHits:nullptr};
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
                                  float3* output,unsigned width,unsigned height,unsigned frame,bool stationary) {
    if(impl->stabilizedOceans)
        impl->reconstruction.apply(impl->stabilizedOceans,hits,motion,raw,output,width,height);
    if(impl->choppyOceans)
        impl->reconstruction.accumulate(impl->choppyOceans,hits,raw,output,width,height,frame,stationary);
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
