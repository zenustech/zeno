#pragma once
#include "WaterWake.h"
#include "WaterRain.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

namespace zeno::water {
struct SeaState {
    bool jonswap=false;
    float peakPeriod=0.f, peakEnhancement=3.3f, windSpread=0.f;
    float swellEnhancement=0.f;
    float swellHeight=0.f, swellPeriod=10.f, swellSpread=10.f;
    std::array<float,2> swellDirection{1.f,0.f};
    bool operator==(const SeaState& b) const {
        return swellEnhancement==b.swellEnhancement && jonswap==b.jonswap &&
               peakPeriod==b.peakPeriod && peakEnhancement==b.peakEnhancement &&
               windSpread==b.windSpread && swellHeight==b.swellHeight && swellPeriod==b.swellPeriod &&
               swellSpread==b.swellSpread && swellDirection==b.swellDirection;
    }
};
struct ShoreSettings {
    std::string file;
    bool lake=false,outlet=false;
    unsigned riverBlocks=0;
    float current=0,relief=0;
    bool bounded() const {return lake || riverBlocks;}
    std::array<float,2> center{0,0},direction{0,-1};
    float width=100, height=1, period=5, foam=1;
    bool operator==(const ShoreSettings& b) const {
        return riverBlocks==b.riverBlocks && outlet==b.outlet && current==b.current && relief==b.relief &&
               lake==b.lake && file==b.file && center==b.center && direction==b.direction &&
               width==b.width && height==b.height && period==b.period && foam==b.foam;
    }
};
// Waterline in hull coordinates (+Z forward). Each station records the
// outer port and starboard intersections. Keep this off the ray payload.
struct Waterline {
    static constexpr int stations=24;
    float stern=0.f,bow=0.f;
    float edge[2*stations]{};
    // Projected waterplane and submerged volume in the current pose.
    // A negative volume denotes a legacy profile with no hydrostatics.
    float volume=-1.f,area=0.f,center=0.f,trim=0.f;
    bool operator==(const Waterline& b) const {
        if(stern!=b.stern || bow!=b.bow || volume!=b.volume || area!=b.area ||
           center!=b.center || trim!=b.trim)return false;
        for(int i=0;i<stations*2;++i)if(edge[i]!=b.edge[i])return false;
        return true;
    }
};

// Local cross-sections of an animated control cage. The submerged depth
// changes per frame, independently of the wake strength or propeller.
struct HullProfile {
    static constexpr int count=12;
    float stern=0.f,bow=0.f;
    struct Slice {
        float center,top,radius;
        bool operator==(const Slice& b) const {
            return center==b.center && top==b.top && radius==b.radius;
        }
    };
    std::array<Slice,count> slices{};
    bool operator==(const HullProfile& b) const {
        return stern==b.stern && bow==b.bow && slices==b.slices;
    }
};

struct FoamSources {
    float bow=1.f,hull=1.f,breaker=1.f,propeller=1.f;
    bool operator==(const FoamSources& b) const {
        return bow==b.bow && hull==b.hull && breaker==b.breaker && propeller==b.propeller;
    }
};

// Map water conditions to relative rates once per update. The reference
// sea preserves the original wake calibration. These are visual controls,
// not a chemistry model or a change to the FFT whitecap spectrum.
struct WakeRates {
    float entrainment, radius, surfaceDecay, bubbleDecay;
};
struct WakeConditions {
    std::array<float,2> current{}; // Surface-local XZ, metres per second
    float salinity=35.f,foamPersistence=1.f,bubbleLifetime=1.f;
    bool operator==(const WakeConditions& b) const {
        return current==b.current && salinity==b.salinity &&
               foamPersistence==b.foamPersistence && bubbleLifetime==b.bubbleLifetime;
    }
    WakeRates rates() const {
        // More coalescence in fresh water gives larger, faster-rising
        // bubbles and less stable film. The response tapers in salt water.
        const float merge=(35.f-salinity)/(35.f+2.f*salinity);
        return {1.f-.32f*merge,1.f+.85f*merge,(1.f+.72f*merge)/foamPersistence,1.f/bubbleLifetime};
    }
};

// A named world-space field is shared by all connected water surfaces.
// Its phase, size distribution and wind are independent of the wave spectrum.
struct Precipitation {
    std::string name;
    bool snow=false;
    double time=0.;
    float loopDuration=0.f,rate=0.f,diameter=3.25f,visibility=1.f,groundHeight=0.f;
    float shutter=.00625f,opticalDistance=2.f,speed=1.1f,flutter=1.f,clumping=.68f,meltTime=1.25f;
    float flakeDiversity=1.f;
    int clumpMaxSize=6;
    bool meshInteraction=true;
    bool accumulating=false;
    bool airborne() const { return rate>0.f && visibility>0.f; }
    float wetness=.8f,snowCover=.65f;
    unsigned seed=42;
    std::array<float,2> wind{};
    zeno_water_device::Rain rainField(double offset=0.) const {
        using zeno_water_device::Rain;
        if(snow || rate<=0.f)return {};
        // Fit whole events to the animation loop. Keep the epoch separate
        // from the sub-cycle phase, including for negative time offsets.
        const double count=loopDuration>0.f?std::fmax(1.,std::round(double(loopDuration)/Rain::lifetime)):0.;
        double t=time+offset;
        if(count>0.) {
            t=std::fmod(t,loopDuration);
            if(t<0.)t+=loopDuration;
        }
        const double cycles=count>0.?t*count/loopDuration:t/Rain::lifetime;
        const double epoch=std::floor(cycles);
        const unsigned id=unsigned(int64_t(std::fmod(epoch,4294967296.)));
        const float scale=diameter/3.f;
        // Fits to integrals of |grad h|^2 and |grad h|^2 / h^2 (ratio
        // of integrals) over impact area, age and the drop size distribution.
        const float variance=2.17e-5f*rate*std::pow(scale,3.2f);
        const float k2=47950.f*std::pow(scale,-.55f);
        const auto advance=[count](unsigned i){return count>0. && double(i)+1.>=count?0u:i+1u;};
        return {rate*Rain::cell*Rain::cell*Rain::lifetime,diameter,
                float(cycles-epoch),variance,k2,seed,id,advance(id),advance(advance(id)),
                count>0.?float(loopDuration/count):Rain::lifetime};
    }
};

template<class Json>
Precipitation readPrecipitation(const Json& j) {
    Precipitation p;
    p.name=j.at("name").template get<std::string>();
    const auto type=j.at("type").template get<std::string>();
    p.snow=type=="Snow";
    p.time=j.value("time",0.);
    p.seed=unsigned(j.value("seed",42));
    p.loopDuration=j.value("loopDuration",0.f);
    p.rate=j.value("rate",0.f);
    p.wind=j.at("wind").template get<std::array<float,2>>();
    p.diameter=j.value("diameter",3.25f);
    p.visibility=j.value("visibility",1.f);
    p.groundHeight=j.value("groundHeight",0.f);
    p.meshInteraction=j.value("meshInteraction",true);
    if(p.snow) {
        p.snowCover=j.value("snowCover",.65f);
        p.accumulating=j.contains("snowfallMmPerFrame");
    }
    else p.wetness=j.value("wetness",.8f);
    p.shutter=j.value("shutter",.00625f);
    p.opticalDistance=j.value("opticalDistance",2.f);
    p.speed=j.value("speed",1.1f);
    p.flutter=j.value("flutter",1.f);
    p.clumping=j.value("clumping",.68f);
    if(p.snow) {
        p.flakeDiversity=j.value("flakeDiversity",1.f);
        const double limit=j.value("clumpMaxSize",6.);
        if(!(limit>=1. && limit<=7. && limit==std::floor(limit)))
            throw std::runtime_error("Snow clumpMaxSize must be an integer from 1 to 7");
        p.clumpMaxSize=int(limit);
    }
    p.meltTime=j.value("meltTime",1.25f);
    if(p.name.empty() || (type!="Rain" && !p.snow) ||
       !(std::abs(p.time)<1.e10 && p.loopDuration>=0.f && p.loopDuration<=1.e6f &&
         p.rate>=0.f && p.rate<=100.f && p.visibility>=0.f && p.visibility<=4.f &&
         std::abs(p.wind[0])<=20.f && std::abs(p.wind[1])<=20.f && std::abs(p.groundHeight)<=1.e6f &&
         p.diameter>=1.f && p.diameter<=(p.snow?40.f:5.f) && p.shutter>=0.f &&
         p.shutter<=.05f && p.opticalDistance>=0.f && p.opticalDistance<=16.f &&
         p.wetness>=0.f && p.wetness<=1.f && p.snowCover>=0.f && p.snowCover<=1.f &&
         p.speed>=.1f && p.speed<=4.f && p.flutter>=0.f && p.flutter<=3.f &&
         p.flakeDiversity>=0.f && p.flakeDiversity<=1.f && p.clumping>=0.f && p.clumping<=1.f &&
         p.meltTime>=0.f && p.meltTime<=4.f))
        throw std::runtime_error("Invalid precipitation field");
    return p;
}

struct FallSettings {
    std::vector<std::array<float,4>> stations;
    float length=0,level=0,height=0,speed=0,thickness=0,approach=0;
    float turbulence=0,breakup=0,aeration=0,mist=0,spray=0,foam=0;
    bool pool=false;
    bool active() const { return !stations.empty(); }
    bool operator==(const FallSettings& b) const {
        return pool==b.pool && length==b.length && level==b.level && height==b.height &&
            speed==b.speed && thickness==b.thickness && approach==b.approach &&
            turbulence==b.turbulence && breakup==b.breakup && aeration==b.aeration &&
            mist==b.mist && spray==b.spray && foam==b.foam && stations==b.stations;
    }
};
struct IceSettings {
    bool enabled=false;
    bool pack=false;
    float ridgeHeight=.18f;
    float amount=0.f,thickness=0.f,patchSize=0.f,shore=0.f,flow=0.f,slush=0.f;
    float clarity=.68f,bubbles=.55f,cracks=.55f;
    float snowRetention=1.f;
    float resistance=1.f,refreezeTime=30.f;
    unsigned seed=0,width=0,height=0;
    std::vector<unsigned char> mask;
    bool operator==(const IceSettings& b) const {
        return enabled==b.enabled && amount==b.amount && thickness==b.thickness && patchSize==b.patchSize &&
            shore==b.shore && flow==b.flow && slush==b.slush && seed==b.seed &&
            clarity==b.clarity && bubbles==b.bubbles && cracks==b.cracks && snowRetention==b.snowRetention &&
            resistance==b.resistance && refreezeTime==b.refreezeTime && pack==b.pack && ridgeHeight==b.ridgeHeight &&
            width==b.width && height==b.height && mask==b.mask;
    }
};
struct Settings {
    IceSettings ice;
    FallSettings fall;
    std::array<float,3> center{0,0,0};
    std::array<float,2> size{10,10}, wind{1,0};
    float amplitude=.008f, period=12.f, windSpeed=3.f, depth=1.f;
    SeaState sea;
    ShoreSettings shore;
    std::vector<zeno_water_device::Wake> wakes;
    std::array<FoamSources,zeno_water_device::MaxWakes> foamSources{};
    std::array<Waterline,zeno_water_device::MaxWakes> waterlines{};
    std::array<HullProfile,zeno_water_device::MaxWakes> profiles{};
    WakeConditions conditions;
    float bubbleFeedback=0.f;
    float wakeAmplitude() const {
        float total=0.f;
        for(const auto& w:wakes)total+=w.amplitude;
        return total;
    }
    Precipitation weather;
    float rainRate=0.f, rainDropSize=3.f;
    // Eight times the extent scale bounds the short-lived central rebound.
    float rainExtent() const { return rainRate>0.f?.0004f*rainDropSize:0.f; }
    float iceSnow() const {
        return ice.amount>0.f && weather.snow ? ice.snowRetention*weather.snowCover : 0.f;
    }
    // Powder only rests where the waves have stopped. Bound the larger of
    // these displacements, keeping the river grade outside the comparison.
    float iceExtent() const {
        const float pad=.02f*ice.thickness;
        float top=iceSnow()>0.f?.064f:0.f;
        if(ice.pack && ice.amount>0.f)top+=ice.ridgeHeight;
        // Free plates have bounded heave and tilt, even on still water
        // after the impulse has decayed. Reserve this throughout the shot.
        for(const auto& w:wakes)if(w.iceLoad>=1.f){top+=.22f;break;}
        if(top==0.f)return pad;
        const float waves=rmsHeight()+(shore.bounded()?.25f*shore.height:0.f);
        return std::fmax(pad,.125f*(.095f*ice.thickness+top)-waves);
    }
    float extentScale() const {
        return rmsHeight()+wakeAmplitude()+rainExtent()+iceExtent()+(shore.file.empty()?0.f:shore.height)+
               (shore.outlet?.125f*shore.relief:0.f);
    }
    zeno_water_device::Rain rainField(double offset=0.) const {
        auto r=weather.rainField(offset);
        if(r.density>0.f) {
            // Map rest-plane coordinates to the same world XZ cells as the airborne drops.
            for(int j=0;j<2;++j) {
                const float* a=poolToWorld.data()+j*8;
                auto row=[&](int i){return a[0]*objectToGeometry[i]+a[1]*objectToGeometry[4+i]+a[2]*objectToGeometry[8+i];};
                auto w=j?r.z:r.x;
                w[0]=row(0);w[1]=row(2);w[2]=row(1)*center[1]+row(3)+a[3];
            }
        }
        return r;
    }
    void wrapTime() {
        if(loopDuration>0.f) {
            time=std::fmod(time,loopDuration);
            if(time<0.f)time+=loopDuration;
        }
    }
    float rmsHeight() const {
        return sea.swellHeight>0.f?std::hypot(amplitude,.25f*sea.swellHeight):amplitude;
    }
    float time=0, loopDuration=0, edgePixels=2.f, boundaryWidth=.1f;
    uint32_t resolution=256, seed=42, maxClusters=8192, ellipse=0;
    bool infinite=false;
    float planetRadius=0.f;
    float bubbleScattering=1.f,splashScale=1.f;
    float crestDepth=0.f;
    float wakeChop=0.f;
    bool localFlip=false;
    bool stabilizeRR=false; // Scene-level postprocessing, independent of the FFT and GAS.
    float choppiness=0.f, foamThreshold=.24f, foamLifetime=0.f;
    uint32_t cascades=1; // period is the largest domain, resolution is per cascade
    uint32_t sbt=0; // Resolved renderer binding; never part of the node descriptor.
    uint32_t clusterIdBase=0;
    std::array<float,12> objectToGeometry{1,0,0,0,0,1,0,0,0,0,1,0};
    std::array<float,12> poolToWorld{1,0,0,0,0,1,0,0,0,0,1,0};
    // Additional scene placements share one local-space GAS. Tessellation uses
    // the maximum demand of their world-space projections.
    std::vector<std::array<float,12>> instanceTransforms;
    bool operator==(const Settings& b) const;
    bool operator!=(const Settings& b) const { return !(*this==b); }
};

// Graph probes and the renderer cross the same serialized resource boundary.
template<class Json>
Settings readSettings(const Json& json) {
    Settings s;
    s.center=json.at("center").template get<std::array<float,3>>();s.size=json.at("size").template get<std::array<float,2>>();
    s.wind=json.at("wind").template get<std::array<float,2>>();
    s.amplitude=json.at("amplitude");s.period=json.at("period");s.windSpeed=json.at("windSpeed");s.depth=json.at("depth");
    auto& sea=s.sea;
    sea.jonswap=json.value("spectrum",std::string("Phillips"))=="JONSWAP";
    sea.peakPeriod=json.value("peakPeriod",sea.peakPeriod);
    sea.peakEnhancement=json.value("peakEnhancement",sea.peakEnhancement);
    sea.windSpread=json.value("windSpread",sea.windSpread);
    sea.swellEnhancement=json.value("swellEnhancement",0.f);
    sea.swellHeight=json.value("swellHeight",sea.swellHeight);
    sea.swellDirection=json.value("swellDirection",sea.swellDirection);
    sea.swellPeriod=json.value("swellPeriod",sea.swellPeriod);
    sea.swellSpread=json.value("swellSpread",sea.swellSpread);
    if(sea.jonswap && sea.peakPeriod==0.f && s.windSpeed==0.f)s.amplitude=0.f;
    s.time=json.at("time");s.edgePixels=json.at("edgePixels");
    s.loopDuration=json.value("loopDuration",0.f);
    s.infinite=json.value("infinite",false);
    s.ellipse=json.at("ellipse");
    if(s.infinite)s.planetRadius=json.value("planetRadius",0.f);
    s.stabilizeRR=json.value("stabilizeRR",false);
    if(json.contains("fall")) {
        auto& f=s.fall;
        const auto& a=json.at("fall");
        f.stations=a.at("stations").template get<std::vector<std::array<float,4>>>();
        f.pool=a.at("pool");f.length=a.at("length");f.level=a.at("level");f.height=a.at("height");
        f.speed=a.at("speed");f.thickness=a.at("thickness");f.approach=a.at("approach");
        f.turbulence=a.at("turbulence");f.breakup=a.at("breakup");f.aeration=a.at("aeration");
        f.mist=a.at("mist");f.spray=a.at("spray");f.foam=a.at("foam");
        if(s.infinite || json.contains("shore") || f.stations.size()<2 || f.stations.size()>513 ||
           !(f.length>0 && f.length<=100000 && f.height>.05f && f.height<=5000 && std::isfinite(f.level) &&
             f.speed>.01f && f.speed<=100 && f.thickness>0 && f.thickness<=100 &&
             f.approach>=0 && f.approach<=10000 && f.turbulence>=0 && f.turbulence<=2 &&
             f.breakup>=0 && f.breakup<=1 && f.aeration>=0 && f.aeration<=2 && f.mist>=0 && f.mist<=2 &&
             f.spray>=0 && f.spray<=2 && f.foam>=0 && f.foam<=10))
            throw std::runtime_error("Invalid Waterfall profile or parameter outside supported range");
        for(const auto& p:f.stations)
            if(!std::isfinite(p[0]+p[1]) || !(std::abs(std::hypot(p[2],p[3])-1.f)<.01f))
                throw std::runtime_error("Invalid Waterfall station");
    }
    if(json.contains("shore")) {
        const auto& a=json.at("shore");
        auto& b=s.shore;
        b.lake=a.value("lake",false);
        b.outlet=a.value("outlet",false);
        b.riverBlocks=a.value("riverBlocks",0u);
        if(b.outlet && (b.riverBlocks || b.lake==s.infinite || s.planetRadius>0.f))
            throw std::runtime_error("Invalid WaterRiver outlet surface");
        if(b.riverBlocks || b.outlet) {
            b.current=a.at("current");b.relief=a.at("relief");
            if((b.lake && b.riverBlocks) || b.riverBlocks>1024 || (b.riverBlocks&(b.riverBlocks-1)) ||
               !(b.current>=0 && b.current<=100 && b.relief>=0 && b.relief<=100000))
                throw std::runtime_error("Invalid WaterRiver guide or current");
        }
        b.file=a.at("file").template get<std::string>();
        b.center=a.at("center").template get<std::array<float,2>>();
        b.direction=a.at("direction").template get<std::array<float,2>>();
        b.width=a.at("width");b.height=a.at("height");b.period=a.at("period");b.foam=a.at("foam");
        const float length=std::hypot(b.direction[0],b.direction[1]);
        if(b.file.empty() || !std::isfinite(length) || length<1.e-5f ||
           !std::isfinite(b.center[0]) || !std::isfinite(b.center[1]) ||
           (b.bounded() && (s.infinite || s.ellipse || s.size[0]!=b.width || s.size[1]!=b.width ||
                       s.center[0]!=b.center[0] || s.center[2]!=b.center[1])) ||
           !(b.width>=1 && b.width<=100000 && (b.height>0 || ((b.bounded() || b.outlet) && b.height==0)) && b.height<=50 &&
             b.period>=1 && b.period<=60 && b.foam>=0 && b.foam<=2))
            throw std::runtime_error("Invalid WaterShore bathymetry, direction or breaker settings");
        b.direction[0]/=length;b.direction[1]/=length;
    }
    s.choppiness=json.value("choppiness",0.f);
    s.foamThreshold=json.value("foamThreshold",s.foamThreshold);
    s.foamLifetime=json.value("foamLifetime",s.foamLifetime);
    s.bubbleScattering=json.value("bubbleScattering",1.f);
    s.splashScale=json.value("splashScale",1.f);
    auto& c=s.conditions;
    c.salinity=json.value("salinity",c.salinity);
    c.foamPersistence=json.value("foamPersistence",c.foamPersistence);
    c.bubbleLifetime=json.value("bubbleLifetime",c.bubbleLifetime);
    if(json.contains("current")) {
        const auto& v=json.at("current");
        if(!v.is_array() || v.size()!=2 || !v[0].is_number() || !v[1].is_number())
            throw std::runtime_error("Wake current requires X and Z velocities");
        c.current={v[0],v[1]};
    }
    if(!(c.salinity>=0.f && c.salinity<=40.f && c.foamPersistence>=.1f && c.foamPersistence<=4.f &&
         c.bubbleLifetime>=.1f && c.bubbleLifetime<=4.f &&
         std::abs(c.current[0])<=5.f && std::abs(c.current[1])<=5.f))
        throw std::runtime_error("Invalid wake water conditions");
    s.bubbleFeedback=json.value("bubbleFeedback",0.f);
    if(!(s.bubbleFeedback>=0.f && s.bubbleFeedback<=2.f))
        throw std::runtime_error("Water bubble feedback must be in [0,2]");
    s.wakeChop=json.value("wakeChop",0.f);
    if(!(s.wakeChop>=0.f && s.wakeChop<=2.f))throw std::runtime_error("Invalid wake chop");
    s.crestDepth=json.value("crestDepth",0.f);
    if(json.contains("precipitation")) {
        s.weather=readPrecipitation(json.at("precipitation"));
        if(!s.weather.snow) {
            s.rainRate=s.weather.rate;
            s.rainDropSize=s.weather.diameter;
        }
    }
    if(!(s.crestDepth>=0.f && s.crestDepth<=10.f))throw std::runtime_error("Invalid water crest depth");
    s.localFlip=json.value("localFlip",false);
    if(!(s.bubbleScattering>=0.f && s.bubbleScattering<=4.f && s.splashScale>=0.f && s.splashScale<=4.f))
        throw std::runtime_error("Invalid water interaction parameters");
    s.cascades=json.value("cascades",1u);
    s.boundaryWidth=json.at("boundaryWidth");s.resolution=json.at("resolution");s.seed=json.at("seed");
    s.maxClusters=json.at("maxClusters");
    const auto append=[&](const auto& w) {
        if(s.wakes.size()>=zeno_water_device::MaxWakes)
            throw std::runtime_error("Too many WaterWake sources on one surface");
        if(w.contains("foamSources")) {
            const auto& a=w.at("foamSources");
            if(!a.is_array() || a.size()!=4)throw std::runtime_error("Invalid wake foam source count");
            for(const auto& v:a)if(!(v.is_number() && v>=0.f && v<=2.f))
                throw std::runtime_error("Invalid wake foam source gain");
            s.foamSources[s.wakes.size()]={a[0],a[1],a[2],a[3]};
        }
        if(w.contains("waterline")) {
            auto& shape=s.waterlines[s.wakes.size()];
            const auto& a=w.at("waterline");
            const auto bad=[] {throw std::runtime_error("Invalid hull waterline");};
            if(!a.is_array() || a.size()!=2+Waterline::stations*2)bad();
            if(w.contains("hydrostatics")) {
                const auto& h=w.at("hydrostatics");
                if(!h.is_array() || h.size()!=4)bad();
                shape.volume=h[0];shape.area=h[1];shape.center=h[2];shape.trim=h[3];
                if(!(shape.volume>=0.f && shape.area>=0.f && std::abs(shape.trim)<=1.f) ||
                   !std::isfinite(shape.volume+shape.area+shape.center))bad();
            }
            shape.stern=a[0];shape.bow=a[1];
            if(!(shape.bow>shape.stern) || !std::isfinite(shape.bow-shape.stern))bad();
            for(int i=0;i<2*Waterline::stations;++i) {
                shape.edge[i]=a[2+i];
                if(!std::isfinite(shape.edge[i]) || (i%2 && shape.edge[i]<shape.edge[i-1]))bad();
            }
        }
        if(w.contains("profile")) {
            auto& shape=s.profiles[s.wakes.size()];
            const auto& a=w.at("profile");
            if(!a.is_array() || a.size()!=2+3*HullProfile::count)
                throw std::runtime_error("Invalid wake profile size");
            shape.stern=a[0];shape.bow=a[1];
            if(!(shape.bow-shape.stern>.001f) || !std::isfinite(shape.bow-shape.stern))
                throw std::runtime_error("Invalid animated hull length");
            for(int j=0;j<HullProfile::count;++j) {
                auto& q=shape.slices[j];
                q={a[2+3*j],a[3+3*j],a[4+3*j]};
                if(!(q.radius>=0.f) || !std::isfinite(q.center+q.top+q.radius))
                    throw std::runtime_error("Invalid animated hull section");
            }
        }
        s.wakes.push_back({w.at("x"),w.at("z"),w.at("fx"),w.at("fz"),w.at("speed"),w.at("width"),
                w.at("length"),w.at("wavelength"),w.at("amplitude"),w.at("foam"),w.at("phase"),w.at("phaseRate"),
                w.value("hullLength",0.f),w.value("propeller",true),w.value("impulseDuration",0.f),w.value("groupSpeed",0.f),w.value("entryAspect",0.f)});
        auto& wake=s.wakes.back();
        if(s.ice.amount>0.f && s.ice.resistance>0.f) {
            // Artist calibration in equivalent metres of ice. Drops have a
            // separate load from the contact query, including partial ice.
            const float capacity=s.ice.thickness*std::sqrt(s.ice.resistance);
            const float drive=wake.impulseDuration>0.f?w.value("impactStrength",wake.amplitude):
                .17f*std::sqrt(wake.speed*wake.width*wake.amplitude);
            wake.iceLoad=w.value("iceLoad",drive/capacity);
            if(!(wake.iceLoad>=0.f && std::isfinite(wake.iceLoad)))
                throw std::runtime_error("Invalid ice interaction load");
        }
        const auto& g=s.foamSources[s.wakes.size()-1];
        if(g.bow==0.f && g.hull==0.f && g.breaker==0.f && (!wake.propeller || g.propeller==0.f))
            wake.foam=0.f;
    };
    if(json.contains("ice")) {
        const auto& j=json.at("ice");
        auto& i=s.ice;
        i.enabled=true;
        i.pack=j.value("pack",false);
        i.ridgeHeight=j.value("ridgeHeight",i.ridgeHeight);
        i.amount=j.at("freezeAmount");i.thickness=j.at("thickness");i.patchSize=j.at("patchSize");
        i.shore=j.at("shoreInfluence");i.flow=j.at("flowInfluence");i.slush=j.at("slushAmount");
        i.clarity=j.value("clarity",i.clarity);
        i.bubbles=j.value("bubbleDensity",i.bubbles);
        i.cracks=j.value("crackDensity",i.cracks);
        i.snowRetention=j.value("snowRetention",i.snowRetention);
        i.resistance=j.value("fractureResistance",i.resistance);
        i.refreezeTime=j.value("refreezeTime",i.refreezeTime);
        i.seed=unsigned(j.at("seed").template get<int>());
        if(!(i.amount>=0 && i.amount<=1 && i.thickness>=.001f && i.thickness<=2 &&
             i.patchSize>=.25f && i.patchSize<=1000 && i.shore>=0 && i.shore<=1 &&
             i.flow>=0 && i.flow<=1 && i.slush>=0 && i.slush<=1 &&
             i.clarity>=0 && i.clarity<=1 && i.bubbles>=0 && i.bubbles<=1 && i.cracks>=0 && i.cracks<=1 &&
             i.resistance>=0 && i.resistance<=10 && i.refreezeTime>=0 && i.refreezeTime<=86400 &&
             i.ridgeHeight>=0 && i.ridgeHeight<=2 &&
             i.snowRetention>=0 && i.snowRetention<=1))
            throw std::runtime_error("Invalid WaterIce controls");
        if(j.contains("mask")) {
            i.width=j.at("maskWidth");i.height=j.at("maskHeight");
            if(!i.width || !i.height || i.width>128 || i.height>128 ||
               !j.at("mask").is_array() || j.at("mask").size()!=i.width*i.height)
                throw std::runtime_error("Invalid WaterIce mask dimensions");
            i.mask=j.at("mask").template get<std::vector<unsigned char>>();
        }
        if(s.fall.active() && !s.fall.pool && (i.pack || !i.mask.empty()))
            throw std::runtime_error("A waterfall curtain requires Sheet ice without an XZ mask");
    }
    if(json.contains("wake"))append(json.at("wake")); // Single-source descriptors from saved frames.
    if(json.contains("wakes")) {
        const auto& sources=json.at("wakes");
        if(!sources.is_array())throw std::runtime_error("Expected an array of water wake sources");
        for(const auto& w:sources)append(w);
    }
    // A closed sheet without moving sources needs no timeline rebuild.
    if(s.ice.amount==1.f && !s.ice.pack && !s.fall.active() && s.ice.mask.empty() && s.wakes.empty() && !s.rainRate)s.time=0.f;
    return s;
}
} // namespace zeno::water
