#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/UserData.h>
#include <zeno/extra/GlobalState.h>
#include <tinygltf/json.hpp>
#include <cmath>

namespace zeno {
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
        auto object=std::make_shared<PrimitiveObject>();
        object->userData().set2("ResourceType",std::string("WaterSurface"));
        object->userData().set2("ObjectName",get_input2<std::string>("objectName"));
        object->userData().set2("waterSettings",settings.dump());
        set_output("surface",std::move(object));
    }
};
ZENDEFNODE(MakeWaterSurface,{
    {{"vec3f","center","0,0,0"},{"vec2f","size","10,10"},
     {"enum Rectangle Ellipse Infinite","shape","Rectangle","Infinite follows the camera. Center Y sets sea level and size controls UV scale."},
     {"bool","animate","0"},{"float","time","0"},{"float","loopDuration","0"},
     {"float","amplitude","0.008"},{"float","period","12"},
     {"vec2f","windDirection","1,0"},{"float","windSpeed","3"},{"float","depth","1"},
     {"int","resolution","256"},{"int","seed","42"},{"float","edgePixels","2"},{"int","maxClusters","8192"},
     {"float","boundaryWidth","0.1"},{"string","objectName","Water"},
     {"int","cascades","1","Use 1 to 4 FFT grids. Period is the largest grid length. Each additional grid covers one eighth of the previous length."},
     {"bool","stabilizeRR","0","Experimental. Reduce brightness seams on infinite water during camera movement at native DLSS-RR resolution."},
     {"float","choppiness","0","Move water toward wave crests. 0 disables horizontal motion, 1 is natural and 2 exaggerates crests. Steep spectra are limited."},
     {"float","foamThreshold","0.24","Fractional area compression where whitecaps start. Lower values give more foam. Connect ShaderInputAttr waterFoam to your material."},
     {"float","foamLifetime","0","Trail duration in seconds. Zero uses only current crests. Foam requires choppiness."}},
    {"surface"},{},{"primitive"},
});
}
