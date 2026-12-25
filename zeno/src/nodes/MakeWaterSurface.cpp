#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/ListObject.h>
#include <zeno/funcs/PrimitiveUtils.h>
#include <zeno/types/UserData.h>
#include <zeno/extra/GlobalState.h>
#include <tinygltf/json.hpp>
#include <cmath>
#include <algorithm>

namespace zeno {
struct MakePrecipitation : INode {
    void apply() override {
        auto bounded=[&](const char* name,float low,float high) {
            const auto v=get_input2<float>(name);
            if(!(v>=low && v<=high))throw std::runtime_error(std::string("Invalid precipitation ")+name);
            return v;
        };
        const auto kind=get_input2<std::string>("type");
        if(kind!="Rain" && kind!="Snow")throw std::runtime_error("Expected Rain or Snow");
        const auto name=get_input2<std::string>("objectName");
        if(name.empty())throw std::runtime_error("Precipitation requires a field name");
        const auto wind=get_input2<vec2f>("wind");
        if(!(std::abs(wind[0])<=20.f && std::abs(wind[1])<=20.f))
            throw std::runtime_error("Invalid precipitation wind");
        double time=bounded("time",-1.e8f,1.e8f);
        if(get_input2<bool>("animate")) {
            const auto* state=getGlobalState();
            time+=double(state->frameid)*state->frame_time+state->frame_time_elapsed;
        }
        const float loop=bounded("loopDuration",0.f,1.e6f);
        if(loop>0.f && loop<1.f)throw std::runtime_error("Precipitation loop must be at least one second");
        nlohmann::json settings{
            {"name",name},{"type",kind},{"time",time},{"loopDuration",loop},
            {"rate",bounded("rate",0.f,100.f)},{"wind",{wind[0],wind[1]}},
            {"visibility",bounded("visibility",0.f,4.f)},{"seed",get_input2<int>("seed")},
            {"shutter",bounded("shutter",0.f,.05f)},
            {"groundHeight",bounded("groundHeight",-1.e6f,1.e6f)},
            {"meshInteraction",get_input2<bool>("meshInteraction")}
        };
        if(kind=="Rain") {
            settings["wetness"]=bounded("wetness",0.f,1.f);
            settings["diameter"]=bounded("dropDiameter",1.f,5.f);
            settings["opticalDistance"]=bounded("opticalDistance",0.f,16.f);
        } else {
            settings["snowCover"]=bounded("snowCover",0.f,1.f);
            settings["diameter"]=bounded("flakeDiameter",1.f,40.f);
            settings["flakeDiversity"]=bounded("flakeDiversity",0.f,1.f);
            settings["speed"]=bounded("fallSpeed",.1f,4.f);
            settings["flutter"]=bounded("flutter",0.f,3.f);
            settings["clumping"]=bounded("clumping",0.f,1.f);
            const int limit=get_input2<int>("clumpMaxSize");
            if(limit<1 || limit>7)throw std::runtime_error("Snow clumpMaxSize must be between 1 and 7");
            settings["clumpMaxSize"]=limit;
            settings["meltTime"]=bounded("meltTime",0.f,4.f);
        }
        auto field=std::make_shared<PrimitiveObject>();
        field->userData().set2("ResourceType",std::string("Precipitation"));
        field->userData().set2("ObjectName",name);
        field->userData().set2("precipitationSettings",settings.dump());
        set_output("precipitation",std::move(field));
    }
};
ZENDEFNODE(MakePrecipitation,{
    {{"string","objectName","Weather","Use a unique name for each independent field. Share this output across pools."},
     {"enum Rain Snow","type","Rain"},
     {"float","rate","24","Rain impacts per square metre per second or relative snowfall density, 0 to 100."},
     {"float","visibility","1","Airborne opacity multiplier from 0 to 4. Zero leaves only rain ripples."},
     {"vec2f","wind","0.54,0.43","Horizontal air velocity in world X and Z, metres per second."},
     {"bool","meshInteraction","1","Land on exposed scene geometry near the camera. Overhangs shelter surfaces below."},
     {"float","groundHeight","0","Fallback elevation in metres where no receiving mesh or connected water is present."},
     {"float","shutter","0.00625","Exposure in seconds, up to 0.05. Set to 0 to disable motion blur for rain or snow."},
     {"group-line","Rain"},
     {"float","dropDiameter","3.25","Nominal drop diameter in mm, 1 to 5."},
     {"float","opticalDistance","2","Distance in metres for environment reflection and refraction. Zero disables optics."},
     {"float","wetness","0.8","Wet film on exposed opaque meshes, 0 to 1. Zero keeps the original material."},
     {"group-line","Snow"},
     {"float","flakeDiameter","9","Nominal diameter in mm, 1 to 40."},
     {"float","flakeDiversity","1","Flake shape variety from 0 (one shape chosen by seed) to 1 (all 48 shapes)."},
     {"float","fallSpeed","1.1","Mean descent in metres per second, 0.1 to 4."},
     {"float","flutter","1","Sideways drift and tumbling, 0 to 3."},
     {"float","clumping","0.68","Chance that a flake forms a clump, from 0 (never) to 1 (always) when clumpMaxSize is at least 2."},
     {"int","clumpMaxSize","6","Maximum flakes per clump, including the first (1 to 7). Set 1 to disable clumping. Sizes vary randomly from 2 to the limit."},
     {"float","meltTime","1.25","Seconds for individual flakes to melt after landing, 0 to 4. Zero disables settling."},
     {"float","snowCover","0.65","Existing snow cover on exposed opaque meshes, 0 to 1. Animate to build up or melt the layer."},
     {"group-line","Animation"},
     {"bool","animate","1","Use the timeline clock."},
     {"float","time","0","Seconds or timeline offset."},
     {"float","loopDuration","25","Loop length in seconds. Zero runs continuously."},
     {"int","seed","42","Random locations and sizes."}},
    {"precipitation"},{},{"primitive"},
});



// A snow layer is a separately shaded surface. Keep the original primitives
// intact, including when a receiver also feeds another scene branch.
struct MakeSnowSurface : INode {
    void apply() override {
        const auto name=get_input2<std::string>("objectName");
        const float edge=get_input2<float>("edgePixels");
        const float thickness=get_input2<float>("depthScale");
        const int budget=get_input2<int>("geometryBudgetMiB");
        if(name.empty() || !(edge>=.5f && edge<=256.f) ||
           !(thickness>=0.f && thickness<=10.f) || budget<64)
            throw std::runtime_error("Invalid snow surface name, depth, screen-space error or memory budget");
        auto cover=get_input2<float>("snowCover");
        auto wind=get_input2<vec2f>("wind");
        int seed=get_input2<int>("seed");
        bool coatReceiver=false;
        if(has_input("precipitation")) {
            const auto field=get_input<PrimitiveObject>("precipitation");
            const auto settings=nlohmann::json::parse(field->userData().get2<std::string>("precipitationSettings"));
            if(settings.at("type")!="Snow")throw std::runtime_error("MakeSnowSurface requires a Snow field");
            cover=settings.at("snowCover").get<float>();
            wind={settings.at("wind")[0].get<float>(),settings.at("wind")[1].get<float>()};
            seed=settings.at("seed").get<int>();
            coatReceiver=settings.value("meshInteraction",false) && settings.at("visibility").get<float>()>0.f &&
                         settings.at("rate").get<float>()>0.f;
        }
        if(!(cover>=0.f && cover<=1.f && std::abs(wind[0])<=20.f && std::abs(wind[1])<=20.f))
            throw std::runtime_error("Invalid snow surface cover or wind");
        auto layer=std::make_shared<PrimitiveObject>();
        auto append=[&](const std::shared_ptr<IObject>& object) {
            auto prim=std::dynamic_pointer_cast<PrimitiveObject>(object);
            if(!prim)throw std::runtime_error("Snow receivers must be mesh primitives");
            if(prim->polys.size() || prim->quads.size()) {
                prim=std::make_shared<PrimitiveObject>(*prim);
                if(prim->polys.size())primTriangulate(prim.get(),false,false,false);
                if(prim->quads.size())primTriangulateQuads(prim.get());
            }
            if(layer->size()+prim->size()>size_t(INT_MAX))throw std::runtime_error("Snow receiver vertex limit exceeded");
            const int offset=int(layer->size());
            for(const auto& v:prim->verts)layer->verts.push_back(v);
            for(const auto& tri:prim->tris) {
                for(int k=0;k<3;++k)if(size_t(tri[k])>=prim->size())
                    throw std::runtime_error("Invalid snow receiver triangle");
                layer->tris.push_back(tri+offset);
            }
        };
        auto input=get_input("receivers");
        if(get_input2<bool>("smoothTerrain")) {
            auto prim=std::dynamic_pointer_cast<PrimitiveObject>(input);
            if(!prim)throw std::runtime_error("Smooth terrain needs a single +Y terrain mesh");
            const auto& source=prim->userData();
            auto material=source.get2<std::string>("mtlid","");
            if(material.empty())material=source.get2<std::string>("Material_0","");
            if(material.empty() || source.get2<int>("matNum",0)>1)
                throw std::runtime_error("Bind one terrain material before MakeSnowSurface");
            // Preserve the cage's face-varying UVs. The usual downstream BindMaterial
            // binds the snow independently, without modifying the receiver branch.
            layer=std::make_shared<PrimitiveObject>(*prim);
            if(layer->polys.size())primTriangulate(layer.get(),true,false,false);
            if(layer->quads.size())primTriangulateQuads(layer.get());
            layer->userData().set2("terrainMaterial",material);
            layer->userData().erase("mtlid");
            layer->userData().erase("Material_0");
            layer->userData().set2("matNum",0);
        }else if(auto list=std::dynamic_pointer_cast<ListObject>(input)) {
            for(const auto& item:list->arr)append(item);
        }else append(input);
        if(!layer->tris.size())throw std::runtime_error("Snow requires at least one receiver triangle");
        nlohmann::json settings{{"source",""},{"frame",0},{"edgePixels",edge},{"budgetMiB",budget},
            {"subdivision",true},{"sourceMaterials",false},{"playback","Hold"},
            {"snow",{{"cover",cover},{"wind",{wind[0],wind[1]}},{"seed",seed},{"depthScale",thickness},
                     {"coatReceiver",coatReceiver}}}};
        auto& ud=layer->userData();
        ud.set2("ResourceType",std::string("MegaGeometrySurface"));
        ud.set2("ObjectName",name);
        ud.set2("megaSurfaceSettings",settings.dump());
        set_output("prim",std::move(layer));
    }
};
ZENDEFNODE(MakeSnowSurface,{
    {{"string","objectName","SnowLayer"},
     {"","receivers","","Mesh or list of meshes in a shared local space (+Y up, metres). Include shelter meshes."},
     {"primitive","precipitation","","Optional MakePrecipitation snow field overrides snowCover, wind and seed."},
     {"float","depthScale","1","Multiplier for deposited snow thickness."},
     {"float","edgePixels","10","Target projected edge length of snow triangles."},
     {"int","geometryBudgetMiB","64","Budget for both adaptive grid banks, minimum 64 MiB."},
     {"bool","smoothTerrain","0","Include the smooth +Y terrain in this output. Bind its material before this node and the snow material after it. Do not add the input mesh separately."},
     {"group-line","Standalone snow"},
     {"float","snowCover","0.65"},{"vec2f","wind","0.54,0.43"},{"int","seed","42"}},
    {{"primitive","prim"}},{},{"primitive"},
});

struct MakeWaterSurface : INode {
    void apply() override {
        const auto center=get_input2<vec3f>("center");
        const auto size=get_input2<vec2f>("size");
        const auto wind=get_input2<vec2f>("windDirection");
        nlohmann::json settings{{"center",{center[0],center[1],center[2]}},{"size",{size[0],size[1]}},
            {"wind",{wind[0],wind[1]}}};
        for(const char* name:{"time","amplitude","period","windSpeed","depth","edgePixels","boundaryWidth"}) {
            const auto value=get_input2<float>(name);
            if(!std::isfinite(value))throw std::runtime_error(std::string("Nonfinite water parameter: ")+name);
            settings[name]=value;
        }
        const float choppiness=get_input2<float>("choppiness",0.f);
        if(!std::isfinite(choppiness)||choppiness<0.f||choppiness>2.f)
            throw std::runtime_error("Water choppiness must be between 0 and 2");
        if(choppiness>0.f)settings["choppiness"]=choppiness;
        const float foamThreshold=get_input2<float>("foamThreshold",.24f);
        for(const char* name:{"bubbleScattering","splashScale"}) {
            const float scale=get_input2<float>(name,1.f);
            if(!(scale>=0.f && scale<=4.f))throw std::runtime_error(std::string(name)+" must be between 0 and 4");
            settings[name]=scale;
        }
        const float feedback=get_input2<float>("bubbleFeedback",1.f);
        if(!(feedback>=0.f && feedback<=2.f))throw std::runtime_error("Bubble feedback must be between 0 and 2");
        settings["bubbleFeedback"]=feedback;
        settings["localFlip"]=get_input2<bool>("localFlip",false);
        const float foamLifetime=get_input2<float>("foamLifetime",0.f);
        if(!std::isfinite(foamThreshold)||foamThreshold<0.f||foamThreshold>1.f||
           !std::isfinite(foamLifetime)||foamLifetime<0.f)
            throw std::runtime_error("Water requires a foam threshold in [0,1] and a nonnegative foam lifetime");
        if(foamThreshold!=.24f)settings["foamThreshold"]=foamThreshold;
        if(choppiness>0.f && foamLifetime>0.f)settings["foamLifetime"]=foamLifetime;
        const float loop=get_input2<float>("loopDuration",0.f);
        if(!std::isfinite(loop)||loop<0.f)throw std::runtime_error("Water loop duration must be finite and nonnegative");
        settings["loopDuration"]=loop;
        // Cache only a small descriptor per graph frame. The renderer retains
        // the spectrum, FFT plan and GPU topology across descriptor changes.
        if(get_input2<bool>("animate",false)) {
            const auto* state=getGlobalState();
            const double seconds=double(state->frameid)*state->frame_time+state->frame_time_elapsed;
            settings["time"]=settings["time"].get<double>()+seconds;
        }
        for(const char* name:{"resolution","seed","maxClusters"}) {
            const auto value=get_input2<int>(name);
            if(value<0)throw std::runtime_error(std::string("Negative water parameter: ")+name);
            settings[name]=value;
        }
        if(size[0]<=0||size[1]<=0)throw std::runtime_error("Water dimensions must be positive");
        for(float value:center)if(!std::isfinite(value))throw std::runtime_error("Water center must be finite");
        for(float value:size)if(!std::isfinite(value))throw std::runtime_error("Water size must be finite");
        for(float value:wind)if(!std::isfinite(value))throw std::runtime_error("Water wind must be finite");
        const auto shape=get_input2<std::string>("shape","Rectangle");
        if(shape!="Rectangle" && shape!="Ellipse" && shape!="Infinite")
            throw std::runtime_error("Water shape must be Rectangle, Ellipse or Infinite");
        settings["ellipse"]=shape=="Ellipse"?1:0;
        if(shape=="Infinite") {
            settings["infinite"]=true;
            if(get_input2<bool>("stabilizeRR",false))settings["stabilizeRR"]=true;
        }
        const int cascades=get_input2<int>("cascades",1);
        if(cascades<1 || cascades>4)throw std::runtime_error("Water requires 1 to 4 FFT cascades");
        if(cascades>1)settings["cascades"]=cascades;
        const auto spectrum=get_input2<std::string>("spectrum","Phillips");
        if(spectrum!="Phillips" && spectrum!="JONSWAP")
            throw std::runtime_error("Water spectrum must be Phillips or JONSWAP");
        auto parameter=[&](const char* name,float fallback,float low,float high) {
            const float v=get_input2<float>(name,fallback);
            if(!std::isfinite(v)||v<low||v>high)
                throw std::runtime_error(std::string("Water ")+name+" is out of range");
            return v;
        };
        if(has_input("precipitation")) {
            const auto field=get_input<PrimitiveObject>("precipitation");
            const auto& data=field->userData();
            if(data.get2<std::string>("ResourceType","")!="Precipitation")
                throw std::runtime_error("Connect MakePrecipitation to the precipitation input");
            settings["precipitation"]=nlohmann::json::parse(data.get2<std::string>("precipitationSettings"));
        }
        const float salinity=parameter("salinity",35.f,0.f,40.f);
        const float persistence=parameter("foamPersistence",1.f,.1f,4.f);
        const float lifetime=parameter("bubbleLifetime",1.f,.1f,4.f);
        const auto current=get_input2<vec2f>("current",vec2f(0.f));
        if(!(std::abs(current[0])<=5.f && std::abs(current[1])<=5.f))
            throw std::runtime_error("Wake current must be within +/-5 m/s on each axis");
        if(salinity!=35.f)settings["salinity"]=salinity;
        if(persistence!=1.f)settings["foamPersistence"]=persistence;
        if(lifetime!=1.f)settings["bubbleLifetime"]=lifetime;
        if(current[0]!=0.f || current[1]!=0.f)settings["current"]={current[0],current[1]};
        const float wakeChop=parameter("wakeChop",0.f,0.f,2.f);
        if(wakeChop>0.f)settings["wakeChop"]=wakeChop;
        const float crestDepth=parameter("crestDepth",0.f,0.f,10.f);
        if(crestDepth>0.f)settings["crestDepth"]=crestDepth;
        const float spread=parameter("windSpread",0.f,0.f,90.f);
        if(spread>0.f && spread<1.f)throw std::runtime_error("Water wind spread must be zero or at least one degree");
        if(spread>0.f)settings["windSpread"]=spread;
        if(spectrum=="JONSWAP") {
            settings["spectrum"]=spectrum;
            settings["peakPeriod"]=parameter("peakPeriod",0.f,0.f,100.f);
            settings["peakEnhancement"]=parameter("peakEnhancement",3.3f,1.f,7.f);
            // The renderer measures amplitude as RMS height. Hs is four times RMS.
            settings["amplitude"]=.25f*parameter("significantHeight",1.f,0.f,400.f);
            // Deep-water JONSWAP growth in dimensionless fetch (Apsley,
            // Hydraulics 3, section 3.5.1). Limit the available fetch when
            // the wind has not persisted long enough to develop the sea.
            const double fetch=1000.*parameter("windFetch",0.f,0.f,10000.f);
            if(fetch>0.) {
                constexpr double g=9.81;
                const double u=parameter("windSpeed",3.f,0.f,100.f);
                const double seconds=3600.*parameter("windDuration",0.f,0.f,8760.f);
                if(u>0.) {
                    double x=g*fetch/(u*u);
                    if(seconds>0.)x=std::min(x,std::pow(g*seconds/(68.8*u),1.5));
                    settings["amplitude"]=.25*u*u/g*std::min(.2433,.0016*std::sqrt(x));
                    settings["peakPeriod"]=u/g*std::min(8.134,.286*std::cbrt(x));
                } else {
                    settings["amplitude"]=0.f;
                    settings["peakPeriod"]=0.f;
                }
            }
        }
        const float swell=parameter("swellHeight",0.f,0.f,400.f);
        if(swell>0.f) {
            const auto direction=get_input2<vec2f>("swellDirection",vec2f(1.f,0.f));
            if(!std::isfinite(direction[0])||!std::isfinite(direction[1])||(!direction[0]&&!direction[1]))
                throw std::runtime_error("Water swell requires a finite nonzero direction");
            settings["swellHeight"]=swell;
            const float gamma=parameter("swellEnhancement",0.f,0.f,7.f);
            if(gamma>0.f) {
                if(gamma<1.f)throw std::runtime_error("Swell peak enhancement must be zero or at least one");
                settings["swellEnhancement"]=gamma;
            }
            settings["swellDirection"]={direction[0],direction[1]};
            settings["swellPeriod"]=parameter("swellPeriod",10.f,.1f,100.f);
            settings["swellSpread"]=parameter("swellSpread",10.f,1.f,90.f);
        }
        auto object=std::make_shared<PrimitiveObject>();
        object->userData().set2("ResourceType",std::string("WaterSurface"));
        object->userData().set2("ObjectName",get_input2<std::string>("objectName"));
        object->userData().set2("waterSettings",settings.dump());
        set_output("surface",std::move(object));
    }
};
ZENDEFNODE(MakeWaterSurface,{
    {{"group-line","Surface"},
     {"string","objectName","Water"},
     {"enum Rectangle Ellipse Infinite","shape","Rectangle","Infinite follows the camera. Center Y sets sea level and size controls UV scale."},
     {"vec3f","center","0,0,0"},
     {"vec2f","size","10,10","Surface dimensions in metres. Infinite water uses these for UV scale."},
     {"float","depth","1","Water depth in metres for wave dispersion."},
     {"float","boundaryWidth","0.1","Fade displacement near the edge of a finite surface over this many metres."},

     {"group-line","Animation"},
     {"prim","precipitation","","Optional shared MakePrecipitation field. Rain also generates surface impacts."},
     {"bool","animate","0","Add timeline time to the time offset."},
     {"float","time","0","Simulation time in seconds, or a time offset during playback."},
     {"float","loopDuration","0","Loop length in seconds. Zero uses continuous wave motion."},

     {"group-line","Wind waves"},
     {"enum Phillips JONSWAP","spectrum","Phillips","Wind wave model. Swell can be added to either model."},
     {"vec2f","windDirection","1,0","Local X,Z direction of travel. Symmetric Phillips waves use this as their axis."},
     {"float","windSpeed","3","Wind speed in m/s for Phillips, automatic wind period and fetch."},
     {"float","windSpread","0","Half-power angle in degrees toward windDirection (1 to 90). Zero keeps Phillips symmetric or uses 35 degrees for JONSWAP."},

     {"group-line","Phillips"},
     {"float","amplitude","0.008","Phillips wind waves only. RMS height in metres. Zero disables wind waves."},

     {"group-line","JONSWAP"},
     {"float","significantHeight","1","JONSWAP significant wave height in metres. Zero disables wind waves."},
     {"float","peakPeriod","0","JONSWAP peak period in seconds. Zero estimates it as 0.8 times wind speed in m/s."},
     {"float","windFetch","0","Wind fetch in km. Positive values derive JONSWAP height and period from the wind in deep water."},
     {"float","windDuration","0","Wind duration in hours for positive fetch. Zero assumes steady wind."},
     {"float","peakEnhancement","3.3","JONSWAP peak sharpness from 1 to 7."},

     {"group-line","Swell"},
     {"float","swellHeight","0","Independent swell significant height in metres. Zero disables swell."},
     {"vec2f","swellDirection","1,0","Local X,Z direction the swell travels toward."},
     {"float","swellEnhancement","0","Zero uses narrow Gaussian swell. Values 1..7 select a second JONSWAP peak."},
     {"float","swellPeriod","10","Peak swell period in seconds."},
     {"float","swellSpread","10","Swell half-power angle in degrees from 1 to 90."},

     {"group-line","Crests and foam"},
     {"float","choppiness","0","Move water toward wave crests. 0 disables horizontal motion, 1 is natural and 2 exaggerates crests. Steep spectra are limited."},
     {"float","foamThreshold","0.24","Fractional area compression where whitecaps start. Lower values give more foam. Connect ShaderInputAttr waterFoam to your material."},
     {"float","crestDepth","0","Optical path length at a backlit crest in metres. Zero uses the standard crest lighting."},
     {"float","foamLifetime","0","FFT whitecap lifetime in seconds. Zero uses only current crests. Requires choppiness."},

     {"group-line","Wake conditions"},
     {"vec2f","current","0,0","Current carrying the local wake in water X and Z, in metres per second. Each component ranges from -5 to 5."},
     {"float","salinity","35","Salt concentration in g/kg from 0 to 40. Fresh water is 0, seawater about 35. Controls wake bubble size and foam retention."},
     {"float","foamPersistence","1","Surface wake foam lifetime multiplier, 0.1 to 4. Higher values slow drainage."},
     {"float","bubbleLifetime","1","Submerged wake bubble lifetime multiplier, 0.1 to 4. Higher values retain entrained air longer."},

     {"group-line","Wake interaction"},
     {"float","wakeChop","0","Lateral compression of dispersive ship waves from 0 to 2. Zero preserves the linear wake."},
     {"float","bubbleFeedback","1","Wake bubble drag transferred to the surrounding water, from 0 to 2. Zero disables feedback."},
     {"float","bubbleScattering","1","Submerged bubble scattering strength from 0 to 4. Zero disables the aerated layer."},
     {"float","splashScale","1","WaterSpray particle strength from 0 to 4. Zero disables spray."},
     {"bool","localFlip","0","Offline 3D particle and pressure simulation around the longest moving wake. Extra GPU time and memory."},

     {"group-line","FFT grid"},
     {"float","period","12","Largest FFT tile length in metres. Use a tile longer than the longest peak wavelength."},
     {"int","resolution","256","Grid samples per side of each cascade. Choose a power of two from 32 to 2048."},
     {"int","cascades","1","Use 1 to 4 FFT grids. Period is the largest grid length. Each additional grid covers one eighth of the previous length."},
     {"int","seed","42","Random wave phases. Keep the same seed to compare settings."},

     {"group-line","Rendering"},
     {"float","edgePixels","2","Target tessellation edge length in pixels. Smaller values request finer geometry."},
     {"int","maxClusters","8192","Maximum geometry clusters per surface. The renderer can coarsen tessellation to fit."},
     {"bool","stabilizeRR","0","Experimental. Reduce brightness seams on infinite water during camera movement at native DLSS-RR resolution."}},
    {"surface"},{},{"primitive"},
});
}
