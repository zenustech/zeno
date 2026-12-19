#include "WaterQuery.h"
#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/UserData.h>
#include <tinygltf/json.hpp>
#include <algorithm>
#include <cmath>

namespace zeno {
namespace {
constexpr float radians=.01745329252f;
using Json=nlohmann::json;
using Prim=std::shared_ptr<PrimitiveObject>;

Json descriptor(const Prim& surface) {
    const auto& data=surface->userData();
    if(!data.has<std::string>("waterSettings"))throw std::runtime_error("Expected a MakeWaterSurface primitive");
    return Json::parse(data.get2<std::string>("waterSettings"));
}

std::vector<water::Probe> centers(const Prim& points,vec2f fallback) {
    if(!points)return {{fallback[0],fallback[1]}};
    std::vector<water::Probe> result;
    result.reserve(points->size());
    for(const auto& p:points->verts)result.push_back({p[0],p[2]});
    return result;
}
struct Frames {
    Prim prim;
    std::vector<vec3f> &right,&up,&forward;
    explicit Frames(size_t count):prim(std::make_shared<PrimitiveObject>()),
        right(prim->add_attr<vec3f>("r0")),up(prim->add_attr<vec3f>("r1")),forward(prim->add_attr<vec3f>("r2")) {
        prim->resize(count);
    }
};
}

struct QueryWaterSurface : INode {
    water::QueryField field;
    void apply() override {
        const auto settings=water::readSettings(descriptor(get_input<PrimitiveObject>("surface")));
        auto points=has_input("points")?get_input<PrimitiveObject>("points"):nullptr;
        const auto probes=centers(points,get_input2<vec2f>("position"));
        const auto result=field.evaluate(settings,probes,get_input2<std::string>("space")=="Rest");
        auto out=points?std::make_shared<PrimitiveObject>(*points):std::make_shared<PrimitiveObject>();
        out->resize(result.size());
        auto& normals=out->add_attr<vec3f>("nrm");
        auto& velocity=out->add_attr<vec3f>("vel");
        auto& rest=out->add_attr<vec3f>("rest");
        auto& height=out->add_attr<float>("height");
        auto& valid=out->add_attr<int>("valid");
        for(size_t i=0;i<result.size();++i) {
            const auto& c=result[i];
            out->verts[i]={c.x,c.y,c.z};
            normals[i]={c.nx,c.ny,c.nz};
            velocity[i]={c.vx,c.vy,c.vz};
            rest[i]={c.restX,settings.center[1],c.restZ};
            height[i]=c.y;valid[i]=c.valid;
        }
        set_output("samples",std::move(out));
    }
};
ZENDEFNODE(QueryWaterSurface,{
    {{"prim","surface"},{"prim","points","","Optional batch of positions in the water object's local coordinates."},
     {"vec2f","position","0,0","Single X,Z probe in metres when points is disconnected."},
     {"enum Displaced Rest","space","Displaced","Displaced finds water under each X,Z. Rest follows a wave particle."}},
    {{"prim","samples","","Position and height in metres, nrm, vel in m/s, rest position and valid flag."}},
    {},{"water"}
});

struct FloatOnWater : INode {
    water::QueryField field;
    void apply() override {
        const auto s=water::readSettings(descriptor(get_input<PrimitiveObject>("surface")));
        auto points=has_input("points")?get_input<PrimitiveObject>("points"):nullptr;
        const auto origins=centers(points,get_input2<vec2f>("position"));
        const auto size=get_input2<vec2f>("footprint");
        const float draft=get_input2<float>("draft"),heel=get_input2<float>("tilt");
        const float angle=radians*get_input2<float>("heading");
        if(!(size[0]>0.f && size[1]>0.f && heel>=0.f && heel<=1.f && std::isfinite(size[0]+size[1]+angle+draft)))
            throw std::runtime_error("FloatOnWater requires positive hull dimensions, finite pose and tilt in [0,1]");
        const float sn=std::sin(angle),cs=std::cos(angle);
        const vec3f right(cs,0.f,-sn),forward(sn,0.f,cs),up(0.f,1.f,0.f);
        std::vector<water::Probe> probes;probes.reserve(origins.size()*9);
        for(auto p:origins)for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i) {
            const auto r=right*(.5f*i*size[0])+forward*(.5f*j*size[1]);
            probes.push_back({p.x+r[0],p.z+r[2]});
        }
        const auto contacts=field.evaluate(s,probes);
        Frames frames(origins.size());
        auto& velocity=frames.prim->add_attr<vec3f>("vel");
        auto& valid=frames.prim->add_attr<int>("valid");
        for(size_t k=0;k<origins.size();++k) {
            // Least-squares plane over the hull. Short waves average out
            // without a time filter or state that can go stale on seek.
            const auto* c=contacts.data()+9*k;
            float height=0.f,roll=0.f,pitch=0.f;
            vec3f v(0.f);
            bool all=true;
            for(int i=0;i<9;++i) {
                const float relative=c[i].y-c[4].y;
                height+=relative;
                roll+=(i%3-1)*relative;
                pitch+=(i/3-1)*relative;
                v+=vec3f(c[i].vx,c[i].vy,c[i].vz);
                all&=bool(c[i].valid);
            }
            // Keep the instance count stable if a hull crosses the shore.
            // Report incomplete footprints instead of extrapolating the FFT.
            const auto normal=all?normalize(up-right*(heel*roll/(3.f*size[0]))-forward*(heel*pitch/(3.f*size[1]))):up;
            const auto side=normalize(cross(normal,forward));
            frames.right[k]=side;frames.up[k]=normal;frames.forward[k]=cross(side,normal);
            frames.prim->verts[k]={origins[k].x,c[4].y+(all?height/9.f:0.f)-draft,origins[k].z};
            velocity[k]=v/9.f;valid[k]=int(all);
        }
        set_output("xforms",std::move(frames.prim));
    }
};
ZENDEFNODE(FloatOnWater,{
    {{"prim","surface"},{"prim","points","","Optional centre positions. Meshes and water must share a parent coordinate system."},
     {"vec2f","position","0,0","Single X,Z centre in metres when points is disconnected."},
     {"float","heading","0","Degrees from local +Z towards +X."},
     {"vec2f","footprint","1,2","Beam and length of the waterline in metres."},
     {"float","draft","0","Metres to lower the object pivot below the mean waterline."},
     {"float","tilt","1","Fraction of wave slope used for pitch and roll, from 0 to 1."}},
    {{"prim","xforms","","Set matrixMode to TotalChange on MakeSceneNode_v2 and MergeMultiScenes. Includes mean water velocity and valid flag."}},
    {},{"water"}
});

struct WaterShore : INode {
    void apply() override {
        auto water=get_input<PrimitiveObject>("surface");
        auto json=descriptor(water);
        auto c=get_input2<vec2f>("center"),d=get_input2<vec2f>("direction");
        json["shore"]={{"file",get_input2<std::string>("bathymetry")},{"width",get_input2<float>("width")},
                       {"center",{c[0],c[1]}},{"direction",{d[0],d[1]}},{"period",get_input2<float>("period")},
                       {"height",get_input2<float>("height")},{"foam",get_input2<float>("foam")}};
        water::readSettings(json);
        auto out=std::make_shared<PrimitiveObject>(*water);
        out->userData().set2("waterSettings",json.dump());
        set_output("surface",std::move(out));
    }
};
ZENDEFNODE(WaterShore,{
    {{"prim","surface","","Connect MakeWaterSurface before buoyancy or wakes."},
     {"readpath","bathymetry","","Square grayscale PFM. Depth in metres below still water, negative on land. First file row is minimum Z."},
     {"vec2f","center","0,0","Map centre in local X,Z."},
     {"float","width","100","Map width in metres."},
     {"vec2f","direction","0,-1","Direction of incoming swell in local X,Z."},
     {"float","height","1","Incident wave height in metres."},
     {"float","period","5","Seconds between breakers. Rounded to repeat within the water loop."},
     {"float","foam","1","Breaking foam strength from 0 to 2. Use waterFoam in the bound shader."}},
    {{"prim","surface"}},{},{"water"}});

struct WaterWake : INode {
    void apply() override {
        auto water=get_input<PrimitiveObject>("surface");
        auto json=descriptor(water);
        const auto origin=get_input2<vec2f>("origin");
        const float heading=get_input2<float>("heading"),speed=get_input2<float>("speed");
        const float width=get_input2<float>("width"),length=get_input2<float>("length");
        const float hull=get_input2<float>("hullLength");
        const float wavelength=get_input2<float>("wavelength"),amplitude=get_input2<float>("amplitude");
        const float foam=get_input2<float>("foam");
        if(!(speed>=0.f && width>=.01f && length>=width && wavelength>=.01f && amplitude>=0.f &&
             amplitude<=100.f && foam>=0.f && foam<=1.f && hull>=0.f && std::isfinite(speed+length+wavelength+heading+hull)))
            throw std::runtime_error("Invalid water wake dimensions, speed, heading, amplitude or foam");
        const auto s=water::readSettings(json);
        const float fx=std::sin(heading*radians),fz=std::cos(heading*radians);
        if(s.wakes.size()>=zeno_water_device::MaxWakes)
            throw std::runtime_error("WaterWake limit per surface is "+std::to_string(zeno_water_device::MaxWakes));
        const vec2f pos=get_input2<bool>("animatedOrigin")?origin:origin+vec2f(fx,fz)*(speed*s.time);
        if(!std::isfinite(pos[0])||!std::isfinite(pos[1]))throw std::runtime_error("Nonfinite water wake position");
        const float k=6.28318530718f/wavelength;
        float omega=std::sqrt(9.81f*k*std::tanh(k*s.depth));
        if(s.loopDuration>0.f) {
            const float fundamental=6.28318530718f/s.loopDuration;
            omega=std::round(omega/fundamental)*fundamental;
        }
        json["wakes"].push_back({{"x",pos[0]},{"z",pos[1]},{"fx",fx},{"fz",fz},{"speed",speed},{"width",width},
                      {"length",length},{"hullLength",hull},{"wavelength",wavelength},{"amplitude",amplitude},{"foam",foam},
                      {"phase",speed>0.f?0.f:omega*s.time},{"phaseRate",omega},{"propeller",get_input2<bool>("propeller")}});
        auto out=std::make_shared<PrimitiveObject>(*water);
        out->userData().set2("waterSettings",json.dump());
        set_output("surface",std::move(out));
        set_output2("position",pos);
        set_output2("heading",heading);
    }
};
ZENDEFNODE(WaterWake,{
    {{"prim","surface","","Chain WaterWake outputs to combine sources on one water surface."},
     {"vec2f","origin","0,0","Source X,Z in local water coordinates."},
     {"bool","animatedOrigin","0","Use origin as the current position. Otherwise advance it from time zero."},
     {"float","heading","0","Degrees from +Z towards +X."},
     {"float","speed","3","Speed in m/s, also shapes the wake when origin is animated. Set zero for concentric ripples."},
     {"float","width","1","Beam at the waterline in metres."},{"float","length","15","Maximum wake reach behind the centre in metres."},
     {"float","hullLength","0","Waterline length in metres. Zero estimates 2.7 times the beam."},
     {"float","wavelength","1.4","Ripple wavelength or short-wave filtering scale for a moving hull, in metres."},
     {"float","amplitude","0.08","Wave height scale in metres."},
     {"float","foam","0.85","Contribution to the material's waterFoam attribute, from 0 to 1."},
     {"bool","propeller","1","Include a turbulent jet and aerated trail behind powered vessels."}},
    {{"prim","surface"},{"vec2f","position"},{"float","heading"}},{},{"water"}
});

// Droplet instances are emitted on both sides of a moving bow. The current
// waterline and orbital velocity set the launch frame, with deterministic
// age and velocity per drop. No particle cache is needed to scrub the shot.
struct WaterSpray : INode {
    static float random(unsigned i) {
        i^=i>>16;i*=0x7feb352du;i^=i>>15;i*=0x846ca68bu;i^=i>>16;
        return float(i>>8)*(1.f/16777216.f);
    }
    void apply() override {
        const auto s=water::readSettings(descriptor(get_input<PrimitiveObject>("surface")));
        auto bodies=get_input<PrimitiveObject>("xforms");
        if(s.wakes.empty())throw std::runtime_error("WaterSpray requires a WaterWake source");
        const auto& w=s.wakes.back();
        const int count=get_input2<int>("count");
        const float size=get_input2<float>("radius"),lift=get_input2<float>("lift");
        const float offset=get_input2<float>("bowOffset");
        if(!(w.width>0.f && bodies->size()==1 && count>=0 && count<=65536 &&
             std::isfinite(size+lift+offset) && size>0.f && lift>0.f))
            throw std::runtime_error("WaterSpray requires one floating transform, positive radius and lift, and 0..65536 drops");
        if(w.speed==0.f || !count) {
            set_output("xforms",Frames(0).prim);
            return;
        }
        const auto& v=bodies->attr<vec3f>("vel")[0];
        const auto& forward=bodies->attr<vec3f>("r2")[0];
        const auto& right=bodies->attr<vec3f>("r0")[0];
        const auto bow=bodies->verts[0]+forward*offset;
        const float speed=std::max(0.f,w.speed-v[0]*w.fx-v[2]*w.fz);
        // Relative water velocity affects how much spray peels away from
        // the bow, never the clock. Varying a drop's lifetime with the current
        // wave speed would move old drops through several ages in one frame.
        const float strength=std::clamp(speed/std::max(.1f,w.speed),.2f,1.45f);
        const float travel=std::min(1.f,w.speed/3.f);
        const float impact=std::clamp(.83f*strength+.22f*v[1],.20f,1.4f);
        Frames frames(count);
        for(int i=0;i<count;++i) {
            const unsigned id=unsigned(i)*0x9e3779b9u+s.seed;
            const float launch=lift*travel*(.32f+.75f*random(id));
            const float duration=std::max(.05f,2.f*launch/9.81f);
            const float age=s.time/duration+random(id+1);
            const float cycle=std::floor(age),u=age-cycle,t=u*duration;
            const unsigned emit=id+unsigned(int64_t(cycle))*0x85ebca6bu;
            const float sign=i%2?1.f:-1.f;
            const float strip=random(emit+2)-.5f;
            const float spread=launch*(.33f+.56f*random(emit+3));
            const float aft=w.speed*(.50f+.45f*random(emit+4));
            const float side=sign*((.42f+.088f*strip)*w.width+spread*t);
            const float height=t*(launch-4.905f*t);
            // Most of the spray is fine mist. Drops taper out at contact
            // and stretch along their velocity, rather than pointing up.
            const float r=random(emit+5);
            const float radius=size*std::max(.012f,impact*travel*(.22f+.91f*r*r)*4.f*u*(1.f-u));
            const auto velocity=right*(sign*spread)-forward*aft+vec3f(0.f,launch-9.81f*t,0.f);
            const auto axis=normalize(velocity);
            const auto tangent=normalize(cross(right,axis));
            frames.prim->verts[i]=bow+right*side-forward*(.36f*w.width*strip+aft*t)+vec3f(0.f,height,0.f);
            frames.right[i]=tangent*radius;
            frames.up[i]=axis*(radius*(1.f+std::min(1.65f,.42f*length(velocity))));
            frames.forward[i]=cross(tangent,axis)*radius;
        }
        set_output("xforms",std::move(frames.prim));
    }
};
ZENDEFNODE(WaterSpray,{
    {{"prim","surface","","Spray comes from the last WaterWake in the chain."},{"prim","xforms","","One FloatOnWater transform."},
     {"int","count","128"},{"float","bowOffset","0.5","Metres ahead of the floating pivot."},
     {"float","radius","0.012","Droplet radius in metres for a unit sphere."},{"float","lift","2","Launch speed in m/s."}},
    {{"prim","xforms","","Instance a unit sphere with these transforms."}},{},{"water"}
});
} // namespace zeno
