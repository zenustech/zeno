#include "WaterScene.h"
#include "WaterReconstruction.h"
#include "ScenePlacements.h"
#include "../../zenovis/xinxinoptix/RenderCamera.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace zeno::water {
void projectWeather(const Precipitation&,const std::vector<WeatherReceiver>&,const CameraInfo&,const WeatherLight&,
                    unsigned width,unsigned height,unsigned long long* layer,unsigned char*& flakes,
                    OptixDeviceContext,std::shared_ptr<SnowMesh>*,RainWorkspace*&,std::shared_ptr<RainMesh>&,bool,
                    zeno_water_device::WeatherMap,const TraceSnowShadows&);
void projectWaterLight(const zeno_water_device::Surface*,zeno_water_device::CausticMap,float,uint2*,
                       zeno_water_device::ReflectionField,ushort4*,float*,bool);
namespace {
void check(cudaError_t error){if(error)throw std::runtime_error(std::string("Water scene CUDA: ")+cudaGetErrorString(error));}
using zeno_water_device::CausticMap;
using zeno_water_device::ReflectionField;
// Only nearby placements can contribute a visible falling drop or snowflake. A distant
// pool should retain the usual offscreen simulation pause.
template<class Visit>
void nearbyWaterPlacements(const Settings& s,const std::array<float,3>& eye,Visit visit) {
    auto test=[&](const mega::Affine& placement) {
        const auto world=mega::compose(placement,s.objectToGeometry);
        const auto local=mega::point(mega::inverse(world),eye);
        const float x=local[0]-s.center[0],z=local[2]-s.center[2];
        if(!s.infinite && (std::abs(x)>s.size[0]*.5f+16.f || std::abs(z)>s.size[1]*.5f+16.f))return;
        float y=s.center[1];
        if(s.planetRadius>0.f) {
            const float r2=x*x+z*z,h2=s.planetRadius*s.planetRadius-r2;
            if(h2<0.f)return;
            y-=r2/(s.planetRadius+std::sqrt(h2));
        }
        if(std::abs(local[1]-y)<24.f+s.shore.relief)visit(world);
    };
    if(s.instanceTransforms.empty())test(s.poolToWorld);
    else for(const auto& placement:s.instanceTransforms)test(placement);
}
ReflectionField reflectionField(const SceneSurface& input,const View& view) {
    const auto& s=input.settings;
    if(s.fall.active() && !s.fall.pool)return {};
    const auto& o=input.caustics;
    if(!input.visible || !s.instanceTransforms.empty() || o.reflectStrength<=0.f ||
       o.reflectDistance<=0.f || o.reflectSpacing<=0.f || o.ior<=1.f || o.roughness>=.5f ||
       (s.amplitude==0.f && s.rainRate==0.f && s.shore.file.empty() && s.wakes.empty()))return {};
    const auto inv=mega::inverse(mega::compose(s.poolToWorld,s.objectToGeometry));
    ReflectionField f{};
    auto row=[&](int i){return float4{inv[4*i],inv[4*i+1],inv[4*i+2],inv[4*i+3]-s.center[i]};};
    f.x=row(0);f.y=row(1);f.z=row(2);
    auto inner=[](float4 a,float4 b){return a.x*b.x+a.y*b.y+a.z*b.z;};
    // The inverse solve assumes a common unit of length on all axes.
    const float l2=inner(f.y,f.y),tol=l2*.0001f;
    if(!(l2>0.f) || std::abs(inner(f.x,f.x)-l2)>tol || std::abs(inner(f.z,f.z)-l2)>tol ||
       std::abs(inner(f.x,f.y))>tol || std::abs(inner(f.x,f.z))>tol || std::abs(inner(f.y,f.z))>tol)return {};
    f.scale=std::sqrt(l2);
    auto axis=[&](float4 r){return (r.x*o.sun.x+r.y*o.sun.y+r.z*o.sun.z)/f.scale;};
    f.light={axis(f.x),axis(f.y),axis(f.z)};
    if(!(f.light.y>.02f))return {};
    // Use a world-locked grid. Small pools keep a fixed footprint. Large
    // bodies follow the camera in whole blocks so motion cannot slide the FFT.
    constexpr unsigned limit=zeno_water_device::ReflectionResolution;
    const auto eye=mega::point(inv,view.eye);
    const float distance=std::max(0.f,std::abs(eye[1]-s.center[1])-o.reflectDistance);
    const float pixel=distance/std::max(view.projection,1.f);
    const float pitch=std::max(o.reflectSpacing,2.f*pixel);
    const float footprint=std::max(s.size[0],s.size[1]);
    f.movingWindow=s.infinite || footprint>1.5f*limit*o.reflectSpacing;
    // Quantize distant resolution in powers of two and stop at the optical
    // support of this reflection. Never allocate a horizon-sized light field.
    if(pitch>=.45f)return {};
    f.pitch=o.reflectSpacing*std::exp2(std::floor(std::log2(pitch/o.reflectSpacing)));
    if(!f.movingWindow)f.pitch=std::max(f.pitch,footprint/limit);
    auto dim=[&](float width) {
        if(f.movingWindow)return limit;
        return 2u*unsigned(std::clamp(std::ceil(.5f*width/f.pitch),8.f,.5f*limit));
    };
    f.width=dim(s.size[0]);f.height=dim(s.size[1]);
    auto first=[&](unsigned axis,unsigned count) {
        float center=0.f;
        if(f.movingWindow) {
            const auto& v=view.front;
            const auto row=axis*4;
            const float dir=(inv[row]*v[0]+inv[row+1]*v[1]+inv[row+2]*v[2])/f.scale;
            const float stride=8.f*f.pitch;
            const float ahead=.21f*count*f.pitch*dir;
            center=stride*std::round((eye[axis]-s.center[axis]+ahead)/stride);
        }
        return center-.5f*(count-1)*f.pitch;
    };
    f.origin={first(0,f.width),first(2,f.height)};
    // In sheared coordinates only the slope residual moves with height.
    const float top=o.reflectDistance*std::min(1.f,f.light.y+.28f);
    f.layers=unsigned(std::clamp(std::ceil(top/(5.f*f.pitch))+1.f,5.f,
                                 float(zeno_water_device::ReflectionLayers)));
    f.layerStep=top/(f.layers-1);
    const float fresnel=(o.ior-1.f)/(o.ior+1.f);
    f.f0=fresnel*fresnel;f.roughness=o.roughness;
    const float b=1.f-std::min(f.light.y,1.f);
    f.flatFlux=f.light.y*(f.f0+(1.f-f.f0)*b*b*b*b*b);
    f.range=o.reflectDistance;f.angularRadius=o.angularRadius;
    f.irradiance={o.irradiance.x*o.reflectStrength,o.irradiance.y*o.reflectStrength,o.irradiance.z*o.reflectStrength};
    return f;
}
bool sameField(const ReflectionField& a,const ReflectionField& b) {
    return a.width==b.width && a.height==b.height && a.layers==b.layers && a.pitch==b.pitch &&
           a.origin.x==b.origin.x && a.origin.y==b.origin.y && a.layerStep==b.layerStep &&
           a.angularRadius==b.angularRadius && a.roughness==b.roughness &&
           a.light.x==b.light.x && a.light.y==b.light.y && a.light.z==b.light.z && a.f0==b.f0;
}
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
           std::memcmp(&a.reflection,&b.reflection,sizeof(a.reflection))==0 &&
           std::memcmp(&a.interfaceSun,&b.interfaceSun,sizeof(a.interfaceSun))==0;
}

zeno_water_device::SunInterface sunInterface(const SceneSurface& input) {
    const auto& s=input.settings;
    if(s.fall.active() && !s.fall.pool)return {};
    const auto& o=input.caustics;
    if(!input.visible || o.fadeDepth<=0.f || o.ior<=1.f || !s.instanceTransforms.empty())return {};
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
    if(s.fall.active() && !s.fall.pool)return {};
    if(!input.visible || optics.fadeDepth<=0.f || optics.ior<=1.f || !s.instanceTransforms.empty() ||
       (s.amplitude==0.f && s.rainRate==0.f && s.shore.file.empty() && s.wakes.empty()))return {};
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
    // At matching optical widths both projections use cell centers.
    // Keep the phase fixed even if reflection is switched off or culled.
    const float phase=optics.spacing==2.f*pitch ? .5f : 0.f;
    auto origin=[&](int axis,int dim) {
        const float center=!s.infinite && s.size[dim]<=.75f*CausticSize*pitch?s.center[axis]:eye[axis];
        return (std::round(center/(8.f*pitch))*8.f-.5f*CausticSize+phase)*pitch;
    };
    const float z=optics.focusDepth;
    return {nullptr,{origin(0,0),origin(2,1)},pitch,sun,optics.ior,
            {std::min(.25f,.125f*z),std::min(1.f,.375f*z),std::min(3.f,.75f*z),z}};
}
}
struct SceneRuntime::Impl {
    struct Source {
        bool mist=false;
        Precipitation weather;
        std::unique_ptr<Runtime> runtime;
        unsigned slot=0;
        bool visible=false;
        uint64_t nativeVersion=0,version=0,nativeContentVersion=0,contentVersion=0;
        CausticMap map{};
        ReflectionField reflection{};
        ushort4* rays=nullptr;
        zeno_water_device::SunInterface interfaceSun{};
        uint2* texels=nullptr;
        float spacing=0;
        ~Source(){if(rays)cudaFreeAsync(rays,0);if(texels)cudaFreeAsync(texels,0);}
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
    uint64_t slots=0,nextVersion=0,nextContentVersion=0,sunMask=0,reflectionMask=0,mistMask=0;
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
    unsigned maps=0,fields=0;
    for(const auto& input:surfaces) {
        auto inserted=p.sources.try_emplace(input.key);auto& source=inserted.first->second;
        if(inserted.second){source.slot=p.allocateSlot();source.version=++p.nextVersion;changed=true;}
        source.weather=input.settings.weather;
        const auto& fall=input.settings.fall;
        source.mist=fall.pool && (fall.mist>0.f || fall.spray>0.f);
        bool sourceChanged=source.visible!=input.visible,contentChanged=sourceChanged;source.visible=input.visible;
        if(input.visible) {
            if(!source.runtime)source.runtime=std::make_unique<Runtime>();
            auto settings=input.settings;settings.clusterIdBase=source.slot*zeno_water_device::ObjectClusterSpan;
            if(settings.infinite && settings.choppiness>0.f)p.choppyOceans|=1ull<<source.slot;
            if(settings.infinite && settings.stabilizeRR)p.stabilizedOceans|=1ull<<source.slot;
            settings.stabilizeRR=false; // Changing this setting never invalidates geometry.
            auto demand=sourceChanged?Demand::Detail:hits.demand(source.slot);
            if(settings.fall.pool && (settings.fall.mist>0.f || settings.fall.spray>0.f) && demand==Demand::None)
                demand=Demand::Waves;
            // A horizon shot may see falling rain without hitting its pool.
            if(demand==Demand::None && settings.rainRate>0.f && settings.weather.visibility>0.f)
                nearbyWaterPlacements(settings,view.eye,[&](const auto&){demand=Demand::Waves;});
            source.runtime->update(context,maxSbt,{settings},view,interactive,demand);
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
        bool rebuildMap=false,rebuildField=false;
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
                    rebuildMap=true;
                }
            }
            total.bytes+=mapBytes();
        } else {
            map={};
            if(source.texels){check(cudaFreeAsync(source.texels,0));source.texels=nullptr;}
        }
        auto field=reflectionField(input,view);
        if(field.width && source.runtime->handle() && fields<MapLimit) {
            ++fields;
            // Reflection and refraction enqueue sequentially on the same
            // stream. One floating point plane is shared by every surface.
            static_assert(zeno_water_device::ReflectionResolution<=CausticSize);
            if(!p.scratch)check(cudaMallocAsync(reinterpret_cast<void**>(&p.scratch),ScratchBytes,0));
            const auto count=field.texels();
            const auto bytes=sizeof(ushort4)*count;
            if(source.rays && count!=source.reflection.texels()) {
                check(cudaFreeAsync(source.rays,0));source.rays=nullptr;
            }
            if(!source.rays)check(cudaMallocAsync(reinterpret_cast<void**>(&source.rays),bytes,0));
            field.rays=source.rays;
            // Radiometry and receiver distance are uniforms. Only changes to
            // the wave field, grid or local light direction require a new pass.
            rebuildField=contentChanged || !sameField(field,source.reflection);
            total.bytes+=bytes;
        } else {
            field={};
            if(source.rays){check(cudaFreeAsync(source.rays,0));source.rays=nullptr;}
        }
        if(rebuildMap || rebuildField) {
            // Only writable outputs can be used for temporary wave samples.
            // The other map may still hold a valid result for this frame.
            // Shore and wake terms can depend on the reflection foam guide.
            const bool wavesOnly=input.settings.shore.file.empty() && input.settings.wakes.empty() &&
                                 input.settings.ice.amount<=0.f;
            projectWaterLight(source.runtime->launch().surfaces,map,input.caustics.spacing,
                              rebuildMap?source.texels:nullptr,field,rebuildField?source.rays:nullptr,
                              p.scratch,wavesOnly);
            source.runtime->rendered(0,true);
        }
        if(rebuildMap)source.spacing=input.caustics.spacing;
        source.map=map;
        source.reflection=field;
    }
    if(!maps && !fields && p.scratch){check(cudaFreeAsync(p.scratch,0));p.scratch=nullptr;}
    if(p.scratch)total.bytes+=ScratchBytes;
    if(!p.stabilizedOceans)p.reconstruction.clearGrid();
    if(!p.choppyOceans)p.reconstruction.clearHistory();
    std::vector<zeno_water_device::Launch> directory;
    p.sunMask=p.reflectionMask=p.mistMask=0;
    p.published.clear();p.published.reserve(p.sources.size());
    for(const auto& [key,source]:p.sources) {
        if(directory.size()<=source.slot)directory.resize(source.slot+1);
        const auto handle=source.visible && source.runtime?source.runtime->handle():0;
        if(handle) {
            directory[source.slot]=source.runtime->launch();
            directory[source.slot].caustics=source.map;
            directory[source.slot].interfaceSun=source.interfaceSun;
            directory[source.slot].reflection=source.reflection;
            if(source.mist)p.mistMask|=1ull<<source.slot;
            if(source.reflection.rays)p.reflectionMask|=1ull<<source.slot;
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
void PrecipitationRuntime::clear() {
    if(heights)cudaFreeAsync(heights,0);
    heights=nullptr;
    meshes.reset();
    rainMesh.reset();
    if(rainWorkspace)cudaFreeAsync(rainWorkspace,0);
    rainWorkspace=nullptr;
    if(layer)cudaFreeAsync(layer,0);
    if(flakes)cudaFreeAsync(flakes,0);
    layer=nullptr;flakes=nullptr;pixels=0;
}
PrecipitationRuntime::~PrecipitationRuntime(){clear();}
zeno_water_device::WeatherMap PrecipitationRuntime::prepareMeshMap(const CameraInfo& camera) {
    using Map=zeno_water_device::WeatherMap;
    if(!heights) {
        check(cudaMallocAsync(&heights,Map::side*Map::side*sizeof(float),0));
        heightRoot=0;
    }
    const auto origin=[](float v){return (std::floor(v*Map::scale)-Map::side/2)/Map::scale-v;};
    return {heights,origin(camera.eye.x),origin(camera.eye.z)};
}
unsigned long long* PrecipitationRuntime::project(const SceneRuntime* water,
        const std::map<std::string,Precipitation>& standalone,const CameraInfo& camera,const WeatherLight& lighting,
        unsigned width,unsigned height,OptixDeviceContext context,zeno_water_device::MeshWeather* weather,
        const TraceSnowShadows& traceSnow) {
    if(heights && (!weather || !weather->map.heights)) {
        check(cudaFreeAsync(heights,0));
        heights=nullptr;
    }
    if(!water && standalone.empty() && !layer && !heights)return nullptr;
    struct Field {Precipitation settings;std::vector<WeatherReceiver> receivers;};
    std::map<std::string,Field> fields;
    // Register one emitter even if its output also appears in the scene tree.
    for(const auto& [key,value]:standalone)fields[value.name].settings=value;
    if(water)for(const auto& [key,source]:water->impl->sources) {
        const auto& f=source.weather;
        if(!source.visible || f.name.empty() || !source.runtime || !source.runtime->handle())continue;
        const auto* s=source.runtime->activeSettings();
        if(!s)continue;
        auto& field=fields[f.name];
        if(field.receivers.empty())field.settings=f;
        if(!f.airborne() || (f.snow ? f.meltTime==0.f : s->rainRate<=0.f))continue;
        // Only rain synchronizes with the published ripple clock. Snow
        // reads the latest surface without forcing a rebuild or pausing its own clock.
        nearbyWaterPlacements(*s,{camera.eye.x,camera.eye.y,camera.eye.z},[&](const mega::Affine& world) {
            if(!f.snow && field.receivers.empty()) {
                field.settings.time=s->weather.time;
                field.settings.seed=s->weather.seed;
                field.settings.loopDuration=s->weather.loopDuration;
                field.settings.diameter=s->rainDropSize;
                field.settings.rate=s->rainRate;
            }
            float det=world[0]*world[10]-world[2]*world[8];
            if(std::abs(det)<1.e-12f)return;
            const float x=world[3]+s->center[1]*world[1],z=world[11]+s->center[1]*world[9];
            WeatherReceiver r{source.runtime->launch().surfaces,world,
                {world[10]/det,-world[2]/det,(world[2]*z-world[10]*x)/det,
                 -world[8]/det,world[0]/det,(world[8]*x-world[0]*z)/det}};
            field.receivers.push_back(r);
        });
    }
    bool active=false,snow=false,rain=false;
    for(const auto& [key,f]:fields) {
        // Deposits persist after a storm, without a particle buffer or a
        // camera-relative collision map. Rain still follows visible drops.
        const auto& field=f.settings;
        if(weather && field.meshInteraction && field.snow && (field.airborne() || field.accumulating)
           && field.snowCover>weather->snowCover) {
            weather->snowCover=field.snowCover;
            weather->windX=field.wind[0];
            weather->windZ=field.wind[1];
            weather->snowSeed=field.seed;
        }
        if(!field.airborne() || !width || !height)continue;
        if(!active) {
            size_t n=size_t(width)*height;
            if(pixels!=n) {
                if(layer)check(cudaFreeAsync(layer,0));
                layer=nullptr;pixels=0;
                check(cudaMallocAsync(reinterpret_cast<void**>(&layer),n*sizeof(*layer),0));
                pixels=n;
            }
            check(cudaMemsetAsync(layer,0xff,n*sizeof(*layer),0));
            active=true;
        }
        snow|=f.settings.snow;
        zeno_water_device::WeatherMap map{};
        if(weather && f.settings.meshInteraction) {
            map=weather->map;
            if(!f.settings.snow && f.settings.wetness>weather->wetness) {
                // The dominant wet layer uses the same events as the airborne drops.
                weather->wetness=f.settings.wetness;
                weather->filmRain=f.settings.rainField();
            }
        }
        projectWeather(f.settings,f.receivers,camera,lighting,width,height,layer,flakes,context,&meshes,rainWorkspace,rainMesh,!rain,map,traceSnow);
        rain|=!f.settings.snow;
    }
    if(!active) {
        clear();
        if(weather)weather->map={};
    }
    else if(!snow && flakes){meshes.reset();check(cudaFreeAsync(flakes,0));flakes=nullptr;}
    if(!rain && rainWorkspace){rainMesh.reset();check(cudaFreeAsync(rainWorkspace,0));rainWorkspace=nullptr;}
    return layer;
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
    return {impl->deviceDirectory,unsigned(impl->directory.size()),impl->collecting?impl->deviceHits:nullptr,impl->sunMask,impl->reflectionMask,nullptr,nullptr,impl->mistMask};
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
