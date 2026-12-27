#include "WaterQuery.h"
#include "WaterLake.h"
#include "WaterRiver.h"
#include <zeno/funcs/PrimitiveUtils.h>
#include "WaterHull.h"
#include "WaterHydrostatics.h"
#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/WaterAuthoring.h>
#include <mutex>
#include <zeno/types/UserData.h>
#include <tinygltf/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>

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
// Clip local mesh edges against the reference free surface. No dependence
// on the emitter's own displacement, and no mesh crosses the cache boundary.
// The envelope approximates a single hull. Separate hulls use separate wakes.
Json waterlineProfile(const PrimitiveObject& hull,float level,const Prim& pose,float seaLevel,Json& wake) {
    // Express the free surface in hull coordinates, including heel and
    // trim. FloatOnWater already supplies the incident level at the boat.
    float roll=0.f,pitch=0.f;
    if(pose) {
        if(pose->size()!=1)throw std::runtime_error("WaterInteraction wake expects one hull transform");
        const float vertical=pose->attr<vec3f>("r1")[0][1];
        if(!(vertical>.1f))throw std::runtime_error("WaterInteraction wake needs an upright hull");
        const float water=pose->has_attr("waterLevel")?pose->attr<float>("waterLevel")[0]:seaLevel;
        level=(water-pose->verts[0][1])/vertical;
        roll=pose->attr<vec3f>("r0")[0][1]/vertical;
        pitch=pose->attr<vec3f>("r2")[0][1]/vertical;
    }
    if(hull.verts.values.empty() || !std::isfinite(level+roll+pitch))
        throw std::runtime_error("Invalid WaterInteraction wake hull or pose");
    auto height=[&](float x,float z){return level-roll*x-pitch*z;};
    float half=0.f,low=std::numeric_limits<float>::max(),high=-low,minGap=low;
    for(const auto& v:hull.verts) {
        half=std::max(half,std::abs(v[0]));low=std::min(low,v[2]);high=std::max(high,v[2]);
        minGap=std::min(minGap,v[1]-height(v[0],v[2]));
    }
    if(!(half>0.f && high>low && std::isfinite(half+high-low)))
        throw std::runtime_error("Invalid WaterInteraction wake hull bounds");
    water::boat::Hull columns(2.f*half,high-low,.5f*(low+high));
    const auto& vertices=hull.verts.values;
    auto triangle=[&](int i,int j,int k){columns.triangle(vertices.at(i),vertices.at(j),vertices.at(k));};
    for(const auto& t:hull.tris)triangle(t[0],t[1],t[2]);
    for(const auto& t:hull.quads){triangle(t[0],t[1],t[2]);triangle(t[0],t[2],t[3]);}
    for(const auto& poly:hull.polys)for(int i=2;i<poly[1];++i) {
        const auto& v=hull.loops.values;
        triangle(v.at(poly[0]),v.at(poly[0]+i-1),v.at(poly[0]+i));
    }
    float volume=0.f,moment=0.f;
    for(const auto& c:columns.cells) {
        const float dv=columns.area*std::max(0.f,height(c.x,c.z)-c.keel);
        volume+=dv;moment+=dv*c.z;
    }
    const float trim=std::clamp(pitch,-1.f,1.f);
    std::vector<vec2f> cuts;
    auto edge=[&](int i,int j) {
        const auto& a=hull.verts.values.at(i);const auto& b=hull.verts.values.at(j);
        const float da=a[1]-height(a[0],a[2]),db=b[1]-height(b[0],b[2]);
        if((da<=0.f)==(db<=0.f))return;
        const auto p=a+(b-a)*(da/(da-db));
        if(!std::isfinite(p[0]+p[2]))throw std::runtime_error("Nonfinite WaterInteraction wake hull");
        cuts.emplace_back(p[0],p[2]);
    };
    for(const auto& t:hull.tris)for(int i=0;i<3;++i)edge(t[i],t[(i+1)%3]);
    for(const auto& t:hull.quads)for(int i=0;i<4;++i)edge(t[i],t[(i+1)%4]);
    for(const auto& p:hull.polys)for(int i=0;i<p[1];++i)
        edge(hull.loops.values.at(p[0]+i),hull.loops.values.at(p[0]+(i+1)%p[1]));
    auto limits=std::minmax_element(cuts.begin(),cuts.end(),[](auto a,auto b){return a[1]<b[1];});
    if(cuts.empty()) {
        if(!pose || minGap<0.f)throw std::runtime_error("WaterInteraction wake hull does not intersect the specified waterline");
        // During a jump, keep the old waves moving without emitting more.
        wake["hydrostatics"]={0.f,0.f,0.f,trim};
        Json empty=Json::array({low,high});
        for(int i=0;i<2*water::Waterline::stations;++i)empty.push_back(0.f);
        return empty;
    }
    const float z0=(*limits.first)[1],z1=(*limits.second)[1];
    if(z1-z0<.001f)throw std::runtime_error("Degenerate WaterInteraction wake hull section");
    Json profile=Json::array({z0,z1});
    constexpr int count=water::Waterline::stations;
    float area=0.f;
    for(int j=0;j<count;++j) {
        const float z=z0+(z1-z0)*(j+.5f)/count;
        float left=0.f,right=0.f;
        bool found=false;
        for(size_t i=1;i<cuts.size();i+=2) {
            const auto& a=cuts[i-1];const auto& b=cuts[i];
            if((a[1]<=z)==(b[1]<=z))continue;
            const float x=a[0]+(z-a[1])*(b[0]-a[0])/(b[1]-a[1]);
            if(!found){left=right=x;found=true;}
            left=std::min(left,x);right=std::max(right,x);
        }
        profile.push_back(left);profile.push_back(right);
        area+=(right-left)*(z1-z0)/count;
    }
    wake["hydrostatics"]={volume,area,volume>0.f?moment/volume:0.f,trim};
    return profile;
}

static_assert(WaterSourceObject::capacity==zeno_water_device::MaxWakes);

size_t sourceIndex(const Json& surface,const WaterSourceObject& source) {
    if(surface.contains("wakes")) {
        const auto& a=surface.at("wakes");
        for(size_t i=0;i<a.size();++i)
            if(a[i].value("sourceId",std::string())==source.id)return i;
    }
    throw std::runtime_error("Water source "+source.id+" is missing from the connected surface");
}

// Wake data has three parallel arrays in the renderer. Keep them aligned
// when removing the driven hull from a physical buoyancy query.
void removeSource(water::Settings& s,size_t i) {
    for(size_t j=i+1;j<s.wakes.size();++j) {
        s.foamSources[j-1]=s.foamSources[j];
        s.waterlines[j-1]=s.waterlines[j];
        s.profiles[j-1]=s.profiles[j];
    }
    s.wakes.erase(s.wakes.begin()+i);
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
            rest[i]={c.restX,c.restY,c.restZ};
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
    water::boat::Response body;

    void physical(const water::Settings& s,float speed,water::Probe center,float heading,vec2f size,float draft,float tilt) {
        if(!has_input("hull"))throw std::runtime_error("Physical FloatOnWater requires a local hull mesh");
        auto mesh=get_input<PrimitiveObject>("hull");
        const float sn=std::sin(heading),cs=std::cos(heading);
        const vec3f right(cs,0,-sn),forward(sn,0,cs),up(0,1,0);
        water::boat::Hull hull(size[0],size[1],0.f);
        auto face=[&](int i,int j,int k) {
            const auto& v=mesh->verts.values;
            hull.triangle(v.at(i),v.at(j),v.at(k));
        };
        for(const auto& f:mesh->tris)face(f[0],f[1],f[2]);
        for(const auto& f:mesh->quads){face(f[0],f[1],f[2]);face(f[0],f[2],f[3]);}
        for(const auto& p:mesh->polys)for(int j=2;j<p[1];++j) {
            const auto& v=mesh->loops.values;
            face(v.at(p[0]),v.at(p[0]+j-1),v.at(p[0]+j));
        }
        const auto cg=get_input2<vec3f>("centerOfGravity",vec3f(0.f,.1f,0.f));
        const auto inertia=get_input2<vec2f>("inertia",vec2f(0.f));
        const water::boat::Body model(hull,draft,get_input2<float>("mass",0.f),inertia[0],inertia[1],
                                       cg[0],cg[1],cg[2],get_input2<float>("drag",1.f));
        std::vector<water::Probe> probes;probes.reserve(hull.cells.size());
        for(auto q:hull.cells)probes.push_back({center.x+cs*q.x+sn*q.z,center.z-sn*q.x+cs*q.z});
        const auto water=field.evaluate(s,probes);
        float level=0.f;
        vec3f flowVelocity(0.f);
        bool all=true;
        // The same timeline time can be revisited with a new mesh or waves.
        uint64_t key=14695981039346656037ull;
        auto hash=[&](const auto& value) {
            const auto* p=reinterpret_cast<const unsigned char*>(&value);
            for(size_t i=0;i<sizeof(value);++i)key=(key^p[i])*1099511628211ull;
        };
        hash(model);hash(hull);hash(center);hash(speed);hash(heading);
        for(const auto& c:water) {
            level+=c.y;flowVelocity+=vec3f(c.vx,c.vy,c.vz);
            all=all && c.valid;hash(c);
        }
        level/=water.size();
        water::boat::Pose p{};
        if(all)p=body.advance(hull,model,{s.time,speed,heading,level,center.x,center.z,key},water.data());
        else {body.clear();p.heave=level-model.line;}
        const auto normal=normalize(up-right*(tilt*p.roll)-forward*(tilt*p.pitch));
        const auto side=normalize(cross(normal,forward));
        const auto bow=cross(side,normal);
        Frames out(1);
        out.right[0]=side;out.up[0]=normal;out.forward[0]=bow;
        // Rotate the mesh about its mass centre, leaving XZ on the track.
        out.prim->verts[0]={center.x,p.heave-model.cx*side[1]-model.cz*bow[1],center.z};
        out.prim->add_attr<vec3f>("vel")[0]=flowVelocity/float(water.size());
        out.prim->add_attr<float>("waterLevel")[0]=level;
        out.prim->add_attr<int>("valid")[0]=int(all);
        vec3f heights{},impact{};
        for(int i=0;i<3;++i) {
            const int j=(hull.rows-2)*hull.cols+1+i*(hull.cols/2-1);
            const auto& q=hull.cells[j];const auto& c=water[j];
            const float relative=c.vy-speed*(sn*c.nx+cs*c.nz)/std::max(.4f,c.ny);
            heights[i]=c.y;
            impact[i]=all?relative-p.v-p.dr*(q.x-model.cx)-p.dp*(q.z-model.cz):0.f;
        }
        out.prim->add_attr<vec3f>("bowWaterline")[0]=heights;
        out.prim->add_attr<vec3f>("bowImpact")[0]=impact;
        set_output("xforms",std::move(out.prim));
    }
    void apply() override {
        const auto json=descriptor(get_input<PrimitiveObject>("surface"));
        auto s=water::readSettings(json);
        const auto points=get_input<PrimitiveObject>("points",nullptr);
        const auto source=get_input<WaterSourceObject>("source",nullptr);
        const bool dynamic=get_input2<std::string>("response","Plane")=="Physical";
        vec2f pos=get_input2<vec2f>("position");
        float heading=get_input2<float>("heading"),speed=0.f;
        if(source) {
            if(points)throw std::runtime_error("FloatOnWater expects points or a single source");
            const auto i=sourceIndex(json,*source);
            const auto& item=json.at("wakes").at(i);
            const auto& w=s.wakes.at(i);
            pos={w.x,w.z};
            heading=item.value("heading",0.f);
            speed=w.speed;
            if(item.contains("drop")) {
                const auto& drop=item.at("drop");
                Frames pose(1);
                pose.right[0]={1,0,0};pose.up[0]={0,1,0};pose.forward[0]={0,0,1};
                pose.prim->verts[0]={drop.at("x"),drop.at("y"),drop.at("z")};
                set_output("xforms",std::move(pose.prim));
                set_output2("position",pos);
                set_output2("heading",heading);
                set_output2("energy",drop.at("energy").get<float>());
                set_output2("impactTime",drop.at("impactTime").get<float>());
                return;
            }
            if(dynamic)removeSource(s,i);
        }
        set_output2("position",pos);
        set_output2("heading",heading);
        set_output2("energy",0.f);
        set_output2("impactTime",0.f);
        const auto origins=centers(points,pos);
        const auto size=get_input2<vec2f>("footprint");
        const float draft=get_input2<float>("draft"),heel=get_input2<float>("tilt");
        const float angle=radians*heading;
        if(!(size[0]>0.f && size[1]>0.f && heel>=0.f && heel<=1.f && std::isfinite(size[0]+size[1]+angle+draft)))
            throw std::runtime_error("FloatOnWater requires positive hull dimensions, finite pose and tilt in [0,1]");
        if(dynamic) {
            if(origins.size()!=1)throw std::runtime_error("Physical FloatOnWater expects one hull per node");
            physical(s,speed,origins.front(),angle,size,draft,heel);return;
        }
        body.clear();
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
        auto& waterline=frames.prim->add_attr<vec3f>("bowWaterline");
        auto& impact=frames.prim->add_attr<vec3f>("bowImpact");
        auto& valid=frames.prim->add_attr<int>("valid");
        auto& level=frames.prim->add_attr<float>("waterLevel");
        for(size_t k=0;k<origins.size();++k) {
            // Least-squares plane over the hull. Short waves average out
            // without a time filter or state that can go stale on seek.
            const auto* c=contacts.data()+9*k;
            level[k]=c[4].y;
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
            // Incoming normal velocity at each shoulder relative to the
            // heaving hull. Preserve the side of impact for WaterSpray.
            auto strike=[&](int n) {
                const auto& q=c[n];
                const float slope=-(q.nx*sn+q.nz*cs);
                return all?q.vy-v[1]/9.f+std::clamp(slope,-1.f,1.f)*speed:0.f;
            };
            waterline[k]={c[6].y,c[7].y,c[8].y};
            impact[k]={strike(6),strike(7),strike(8)};
        }
        set_output("xforms",std::move(frames.prim));
    }
};
ZENDEFNODE(FloatOnWater,{
    {{"prim","surface"},
     {"WaterSource","source","","Optional WaterInteraction on this surface. Supplies position and heading, or the full drop trajectory. Physical excludes its own wake."},
     {"prim","points","","Optional centre positions. Meshes and water must share a parent coordinate system."},
     {"vec2f","position","0,0","Single X,Z centre in metres when points is disconnected."},
     {"float","heading","0","Degrees from local +Z towards +X."},
     {"vec2f","footprint","1,2","Beam and length of the waterline in metres."},
     {"float","draft","0","Metres to lower the object pivot below the mean waterline."},
     {"float","tilt","1","Fraction of wave slope used for pitch and roll, from 0 to 1."},
     {"enum Plane Physical","response","Plane","Plane follows the surface. Physical integrates a single hull on the authored path."},
     {"prim","hull","","Local boat mesh with a keel, +Z forward. Set footprint to cover the submerged hull."},
     {"float","mass","0","Kilograms. Zero balances the submerged volume at the draft line."},
     {"vec3f","centerOfGravity","0,0.1,0","X and Z offsets from the buoyancy centre, Y above waterline in metres."},
     {"vec2f","inertia","0,0","Roll and pitch inertia in kg m². Zero estimates from hull dimensions."},
     {"float","drag","1","Relative water resistance, from 0 to 4."}},
    {{"prim","xforms","","Set matrixMode to TotalChange on MakeSceneNode_v2 and MergeMultiScenes. Includes mean water velocity and valid flag."},
     {"vec2f","position"},{"float","heading"},{"float","impactTime","","Drop contact time in seconds."},
     {"float","energy","","Drop impact energy in joules."}},
    {},{"water"}
});

namespace {
struct ChannelKey {
    uint64_t key=14695981039346656037ULL;
    template<class T> void hash(const T& value) {
        const auto* bytes=reinterpret_cast<const unsigned char*>(&value);
        for(size_t i=0;i<sizeof(value);++i)key=(key^bytes[i])*1099511628211ULL;
    }
    template<class T> void append(const T& data) {
        hash(data.size());
        const auto* bytes=reinterpret_cast<const unsigned char*>(data.data());
        const size_t size=data.size()*sizeof(data[0]);
        size_t i=0;
        for(;i+8<=size;i+=8) {
            uint64_t word;
            std::memcpy(&word,bytes+i,sizeof(word));
            key=(key^word)*1099511628211ULL;
        }
        for(;i<size;++i)hash(bytes[i]);
    }
    void geometry(const PrimitiveObject& p) {
        append(p.verts);append(p.tris);append(p.quads);append(p.polys);append(p.loops);
    }
};
struct BankTerrain {
    std::vector<water::lake::Point> points;
    std::vector<water::lake::Face> faces;
    explicit BankTerrain(Prim mesh) {
        if(!mesh)return;
        if(mesh->polys.size() || mesh->quads.size()) {
            mesh=std::make_shared<PrimitiveObject>(*mesh);
            if(mesh->polys.size())primTriangulate(mesh.get(),false,false,false);
            if(mesh->quads.size())primTriangulateQuads(mesh.get());
        }
        points.reserve(mesh->size());faces.reserve(mesh->tris.size());
        for(const auto& v:mesh->verts)points.push_back({v[0],v[1],v[2]});
        for(const auto& f:mesh->tris)faces.push_back({unsigned(f[0]),unsigned(f[1]),unsigned(f[2])});
    }
};
}


namespace {
struct Bed {
    enum Mode { Lake, River } mode;
    uint64_t key=0;
    std::string file;
    water::lake::Basin basin;
    water::river::Outlet outlet=water::river::Outlet::None;
    float level=0.f,relief=0.f;
    unsigned blocks=0;

    // A shared basin can feed several spectra. Keep the expensive bake
    // independent of time, wind and the requested breaker height.
    unsigned required(float height) const {
        if(mode==River)return outlet==water::river::Outlet::None?blocks:0;
        std::lock_guard<std::mutex> lock(mutex);
        if(height!=lastHeight) {
            count=water::lake::cut(basin.depth,basin.size,height,[](unsigned,unsigned,unsigned){});
            lastHeight=height;
        }
        return count;
    }
private:
    mutable std::mutex mutex;
    mutable float lastHeight=-1.f;
    mutable unsigned count=0;
};

struct TerrainBinding : IObjectClone<TerrainBinding,WaterTerrainObject> {
    std::shared_ptr<const Bed> bed;
    std::string file;
    vec2f center{},direction{};
    float width=0.f,current=0.f,height=0.f,period=0.f,foam=0.f;

    void bind(Json& json) const override {
        using water::river::Outlet;
        const auto s=water::readSettings(json);
        const float h=height==-1.f?std::min(50.f,2.f*s.rmsHeight()):height;
        if(!bed) {
            json["shore"]={{"file",file},{"width",width},{"center",{center[0],center[1]}},
                           {"direction",{direction[0],direction[1]}},{"period",period},{"height",h},{"foam",foam}};
        } else {
            if(s.planetRadius>0.f)throw std::runtime_error("WaterTerrain lakes and rivers need planar water");
            const unsigned required=bed->required(h);
            if(s.maxClusters<required)
                throw std::runtime_error("WaterTerrain needs "+std::to_string(required)+
                    " clusters. Increase maxClusters or lower terrain resolution");
            const auto& b=bed->basin;
            const bool lake=bed->mode==Bed::Lake;
            const bool outlet=bed->outlet!=Outlet::None;
            const auto wind=(lake || outlet) && std::hypot(s.wind[0],s.wind[1])>0.f?
                s.wind:std::array<float,2>{1,0};
            json["center"]={b.x,bed->level,b.z};json["size"]={b.width,b.width};
            json["ellipse"]=0;json["infinite"]=bed->outlet==Outlet::Ocean;json["boundaryWidth"]=0.f;
            auto& a=json["shore"];
            a={{"file",bed->file},{"width",b.width},{"center",{b.x,b.z}},{"direction",wind},
               {"period",period},{"height",h},{"foam",foam}};
            if(lake)a["lake"]=true;
            else {
                a["relief"]=bed->relief;a["current"]=current;
                if(outlet){a["outlet"]=true;a["lake"]=bed->outlet==Outlet::Lake;}
                else a["riverBlocks"]=bed->blocks;
            }
        }
        water::readSettings(json); // Validate the assembled footprint, including the outlet.
    }
};
}

// Crest order defines the discharge normal (dz,-dx). Sample by arc length
// so the renderer can evaluate a point on the curtain in constant time.
struct FallBinding : IObjectClone<FallBinding,WaterTerrainObject> {
    Json profile;
    void bind(Json& j) const override {
        if(j.value("infinite",false))throw std::runtime_error("Waterfalls require a finite surface");
        j["fall"]=profile;
        j["center"][1]=profile.at("level");
        j["ellipse"]=0;
        if(!profile.at("pool").get<bool>()) {
            j["center"]=profile.at("center");
            j["size"]=profile.at("size");
            j["boundaryWidth"]=0;
            // The ballistic branch evaluates all geometry from travel time.
            // Keep only the minimum flat field for generic water queries.
            j["amplitude"]=0.f;
            j["swellHeight"]=0.f;
            j["choppiness"]=0.f;
            j["resolution"]=32;
            j["cascades"]=1;
        }
        water::readSettings(j);
    }
};
static Json waterfallProfile(const PrimitiveObject& path,float level,float speed,float thickness,
        float approach,float turbulence,float breakup,float aeration,float mist,float spray,float foam) {
    const auto& v=path.verts;
    if(v.size()<2)throw std::runtime_error("Waterfall requires an ordered crest with at least two vertices");
    const float top=v[0][1];
    const float height=top-level;
    if(!(height>.05f && height<=5000.f))throw std::runtime_error("Waterfall crest must be above the pool");
    std::vector<double> arc(v.size());
    float xmin=v[0][0],xmax=xmin,zmin=v[0][2],zmax=zmin;
    for(size_t i=0;i<v.size();++i) {
        if(!std::isfinite(v[i][0]+v[i][1]+v[i][2]) || std::abs(v[i][1]-top)>.01f)
            throw std::runtime_error("Waterfall needs a level, finite crest");
        xmin=std::min(xmin,v[i][0]);xmax=std::max(xmax,v[i][0]);
        zmin=std::min(zmin,v[i][2]);zmax=std::max(zmax,v[i][2]);
        if(!i)continue;
        double ds=std::hypot(v[i][0]-v[i-1][0],v[i][2]-v[i-1][2]);
        if(!(ds>1.e-5))throw std::runtime_error("Repeated vertex on waterfall crest");
        arc[i]=arc[i-1]+ds;
    }
    const double length=arc.back();
    if(!(length<=100000.))throw std::runtime_error("Waterfall crest too long");
    const unsigned count=std::clamp(unsigned(std::ceil(length*2.)),32u,512u);
    auto point=[&](double u) {
        double s=std::clamp(u,0.,length);
        size_t i=std::min<size_t>(std::upper_bound(arc.begin(),arc.end(),s)-arc.begin(),arc.size()-1);
        return v[i-1]+(v[i]-v[i-1])*float((s-arc[i-1])/(arc[i]-arc[i-1]));
    };
    std::vector<std::array<float,4>> stations;
    const double radius=std::min(.1*length,std::max(length/count,.18*height));
    for(unsigned i=0;i<=count;++i) {
        const double s=i*length/count;
        const auto q=point(s),t=point(s+radius)-point(s-radius);
        const float len=std::hypot(t[0],t[2]);
        if(!(len>1.e-5f))throw std::runtime_error("Crest reverses direction");
        stations.push_back({q[0],q[2],t[2]/len,-t[0]/len});
    }
    const float pad=std::max(approach,speed*std::sqrt(2.f*height/9.81f))+thickness+height*.3f;
    return {{"pool",false},{"stations",stations},{"length",length},{"level",level},{"height",height},
        {"speed",speed},{"thickness",thickness},{"approach",approach},{"turbulence",turbulence},
        {"breakup",breakup},{"aeration",aeration},{"mist",mist},{"spray",spray},{"foam",foam},
        {"center",{.5f*(xmin+xmax),.5f*(top+level),.5f*(zmin+zmax)}},
        {"size",{xmax-xmin+2.f*pad,zmax-zmin+2.f*pad}}};
}

struct WaterTerrain : INode {
    std::shared_ptr<const Bed> cached;

    void lake() {
        if(!has_input("terrain"))throw std::runtime_error("Lake mode needs a terrain mesh");
        const auto terrain=get_input<PrimitiveObject>("terrain");
        const auto seed=get_input2<vec2f>("seedXZ");
        const float level=get_input2<float>("waterLevel");
        const int cells=get_input2<int>("resolution");
        // Mesh identity alone misses in-place edits. Ignore presentation
        // attributes, changes to wind and the animated surface clock.
        ChannelKey stamp;
        stamp.hash(seed);stamp.hash(level);stamp.hash(cells);stamp.geometry(*terrain);
        const auto key=stamp.key;
        if(!cached || cached->key!=key || cached->mode!=Bed::Lake ||
           !std::filesystem::exists(std::filesystem::u8path(cached->file))) {
            const BankTerrain bank(terrain);
            auto b=water::lake::extract(bank.points,bank.faces,level,seed[0],seed[1],cells);
            auto bed=std::make_shared<Bed>();
            bed->mode=Bed::Lake;bed->key=key;
            bed->file=water::lake::publish(b);
            bed->level=level;bed->basin=std::move(b);
            cached=std::move(bed);
        }
    }

    void river() {
        if(!has_input("guide"))throw std::runtime_error("River mode needs a guide");
        const auto path=get_input<PrimitiveObject>("guide");
        const auto terrain=get_input<PrimitiveObject>("terrain",nullptr);
        const bool pairs=get_input2<std::string>("guideType")=="BankPairs";
        const auto end=get_input2<std::string>("outlet");
        using water::river::Outlet;
        const auto outlet=end=="Lake"?Outlet::Lake:end=="Ocean"?Outlet::Ocean:Outlet::None;
        if(outlet!=Outlet::None && !terrain)
            throw std::runtime_error("WaterTerrain river needs terrain for a lake or ocean outlet");
        const float full=get_input2<float>("width");
        const int cells=get_input2<int>("resolution");
        ChannelKey stamp;
        stamp.hash(pairs);stamp.hash(cells);stamp.hash(outlet);stamp.append(path->verts);
        const auto* widths=!pairs && path->verts.has_attr("width")?&path->verts.attr<float>("width"):nullptr;
        if(widths)stamp.append(*widths);else if(!pairs)stamp.hash(full);
        if(terrain)stamp.geometry(*terrain);
        if(!cached || cached->key!=stamp.key || cached->mode!=Bed::River ||
           !std::filesystem::exists(std::filesystem::u8path(cached->file))) {
            if(pairs && path->size()%2)throw std::runtime_error("WaterTerrain river needs two vertices per bank pair");
            if(widths && widths->size()!=path->size())throw std::runtime_error("Invalid WaterTerrain river width attribute");
            std::vector<water::river::Station> stations;
            for(size_t i=0;i<path->size();i+=pairs?2:1) {
                const auto& a=path->verts[i];
                if(!pairs) {
                    stations.push_back({{a[0],a[1],a[2]},widths?(*widths)[i]:full,{}});
                    continue;
                }
                const auto& b=path->verts[i+1];
                const auto mid=(a+b)*.5f,half=(b-a)*.5f;
                stations.push_back({{mid[0],mid[1],mid[2]},2.f*std::hypot(half[0],half[2]),{half[0],half[2]}});
            }
            const BankTerrain bank(terrain);
            auto g=water::river::bake(stations,pairs,cells,bank.points,bank.faces,outlet);
            auto bed=std::make_shared<Bed>();
            bed->mode=Bed::River;bed->key=stamp.key;bed->outlet=outlet;
            bed->file=water::lake::publish(g.bed,g.channels);
            bed->level=g.level;bed->relief=g.relief;bed->blocks=g.blocks;
            bed->basin.x=g.bed.x;bed->basin.z=g.bed.z;bed->basin.width=g.bed.width;
            cached=std::move(bed);
        }
    }

    void apply() override {
        auto out=std::make_shared<TerrainBinding>();
        const auto mode=get_input2<std::string>("mode");
        out->height=get_input2<float>("shoreHeight");
        out->period=get_input2<float>("shorePeriod");
        out->foam=get_input2<float>("foam");
        if(mode=="Waterfall") {
            cached.reset();
            if(!has_input("guide"))throw std::runtime_error("Connect a level crest to WaterTerrain.guide for Waterfall mode");
            auto lip=std::make_shared<FallBinding>();
            lip->profile=waterfallProfile(*get_input<PrimitiveObject>("guide"),get_input2<float>("waterLevel"),
                get_input2<float>("currentSpeed"),get_input2<float>("flowThickness"),get_input2<float>("approach"),
                get_input2<float>("turbulence"),get_input2<float>("breakup"),get_input2<float>("aeration"),
                get_input2<float>("mist"),get_input2<float>("spray"),out->foam);
            auto pool=std::make_shared<FallBinding>();
            pool->profile=lip->profile;pool->profile["pool"]=true;
            set_output("terrain",std::move(lip));
            set_output("basin",std::move(pool));
            return;
        }
        if(mode=="River") {
            river();
            out->current=get_input2<float>("currentSpeed");
        } else if(mode=="Lake")lake();
        else if(mode=="Bathymetry") {
            cached.reset();
            out->file=get_input2<std::string>("bathymetry");
            out->width=get_input2<float>("mapWidth");
            out->center=get_input2<vec2f>("center");
            out->direction=get_input2<vec2f>("direction");
        } else throw std::runtime_error("Unknown WaterTerrain mode");
        out->bed=cached;
        set_output("terrain",std::move(out));
    }
};

ZENDEFNODE(WaterTerrain,{
    {{"enum Lake River Bathymetry Waterfall","mode","Lake"},
     {"prim","terrain","","Local +Y mesh. Required for lakes and river outlets, optional for channels. Add it to the scene separately."},
     {"int","resolution","256","Depth cells. Power of two from 32 to 1024."},
     {"group-line","Lake"},
     {"float","waterLevel","0","Local still surface or waterfall receiving pool elevation, in metres."},
     {"vec2f","seedXZ","0,0","A submerged point in the desired basin."},
     {"group-line","River"},
     {"prim","guide","","River stations or level waterfall crest vertices. Water falls toward (dz, -dx) in XZ. Reverse crest order to switch sides."},
     {"enum Centerline BankPairs","guideType","Centerline","One point per station or consecutive left/right pairs. Pairs use their mean elevation."},
     {"enum None Lake Ocean","outlet","None","Extend into a lake or open ocean on the same terrain. End the guide in open water at the receiving water level. The last channel width sets the mixing length."},
     {"float","width","6","Full channel width in metres. A float width vertex attribute overrides this on centerlines."},
     {"float","currentSpeed","1.5","Discharge speed in m/s at a waterfall crest (positive), or reference speed in a river (zero disables the current)."},
     {"group-line","Waterfall"},
     {"float","flowThickness","1","Incoming water thickness in metres. The falling sheet thins as it accelerates."},
     {"float","approach","16","Metres of incoming water extending upstream from the crest."},
     {"float","turbulence","0.65","Strength of moving surface ribs, 0 to 2."},
     {"float","breakup","0.75","Fragmentation toward the toe of the fall, 0 to 1."},
     {"float","aeration","1","Entrained air whitening the curtain, 0 to 2."},
     {"float","mist","0.6","Volume density above the plunge pool, 0 to 2."},
     {"float","spray","0.7","Fine water ejected from the impact line, 0 to 2."},
     {"group-line","Bathymetry"},
     {"readpath","bathymetry","","Square grayscale PFM. Depth below still water in metres, negative on land. First row is minimum Z."},
     {"vec2f","center","0,0","Map centre in water X,Z."},
     {"float","mapWidth","100","Map width in metres."},
     {"vec2f","direction","0,-1","Direction of incoming swell in local X,Z."},
     {"group-line","Breakers"},
     {"float","shoreHeight","-1","Incident height in metres. -1 follows the spectrum. Use a positive height for depth maps."},
     {"float","shorePeriod","3","Seconds between breakers, from 1 to 60."},
     {"float","foam","1","Bank, rapid or breaking foam strength from 0 to 2."}},
    {{"WaterTerrain","terrain","","Connect to MakeWaterSurface. Waterfall produces the falling sheet."},
     {"WaterTerrain","basin","","Waterfall only. Connect to a second MakeWaterSurface covering the pool in the same coordinates."}},{},{"water"}});

// Both a hand placed impulse and a falling rigid object feed the same
// transient gravity packet. No history dependency when scrubbing the shot.
static Json impulse(float time,float depth,const vec2f& pos,float start,float duration,
                    float radius,float strength,float foam,float aspect=0.f,vec2f axis=vec2f(0,1)) {
    const float age=time-start;
    if(!(radius>=.02f && radius<=100.f && strength>=0.f && strength<=100.f &&
         duration>=.05f && duration<=60.f && foam>=0.f && foam<=1.f &&
         std::isfinite(age+pos[0]+pos[1]) && depth>0.f))
        throw std::runtime_error("Invalid water impact position, dimensions or timing");
    const bool active=age>0.f && age<duration && strength>0.f;
    const float wavelength=3.f*radius,k=6.28318530718f/wavelength;
    const float kd=std::min(30.f,k*depth),c=std::tanh(kd);
    const float omega=std::sqrt(9.81f*k*c);
    const float group=.5f*9.81f*(c+kd*(1.f-c*c))/omega;
    const float reach=5.f*radius+2.f*duration*group;
    return {{"x",pos[0]},{"z",pos[1]},{"fx",axis[0]},{"fz",axis[1]},
        {"speed",0.f},{"width",radius},{"length",reach},{"wavelength",wavelength},
        {"amplitude",active?strength:0.f},{"foam",active?foam:0.f},{"phase",age},{"phaseRate",omega},
        {"propeller",false},{"groupSpeed",group},{"impulseDuration",duration},{"entryAspect",aspect}};
}

namespace {
struct ImpactSource : IObjectClone<ImpactSource,WaterSourceObject> {
    vec2f pos;
    float start,duration,radius,strength,foam;
    Json evaluate(const Json& surface) const override {
        auto hit=impulse(surface.at("time"),surface.at("depth"),pos,start,duration,radius,strength,foam);
        if(surface.contains("ice"))hit["impactStrength"]=strength;
        return hit;
    }
};

struct EntryCache {
    std::mutex mutex;
    water::QueryField field;
    Json last;
    float flight=0.f,relative=0.f,iceThickness=0.f;
};

struct DropSource : IObjectClone<DropSource,WaterSourceObject> {
    Prim body;
    vec2f pos;
    float release,height,mass,foam,duration;
    std::shared_ptr<EntryCache> cache;

    Json evaluate(const Json& json) const override {
        auto s=water::readSettings(json);
        // readSettings can hold the FFT clock on a completely frozen sheet.
        // The source is evaluated before it is added to the surface.
        const float time=json.at("time");
        if(body->size()<3 || !(mass>0.f && height>0.f && foam>=0.f && foam<=1.f &&
           std::isfinite(release+height+mass+pos[0]+pos[1])))
            throw std::runtime_error("WaterInteraction drop needs a mesh, positive height and mass, and a valid entry position");

        // Take spans of the actual mesh in the principal directions of
        // its XZ projection. Centre the instance even for an offset pivot.
        vec3f lo=body->verts[0],hi=lo;
        for(const auto& v:body->verts) {
            if(!std::isfinite(v[0]+v[1]+v[2]))throw std::runtime_error("Nonfinite WaterInteraction drop vertex");
            for(int j=0;j<3;++j){lo[j]=std::min(lo[j],v[j]);hi[j]=std::max(hi[j],v[j]);}
        }
        const auto center=(hi+lo)*.5f;
        double diff=0,crossTerm=0;
        for(const auto& v:body->verts) {
            const double x=v[0]-center[0],z=v[2]-center[2];
            diff+=x*x-z*z;crossTerm+=2*x*z;
        }
        const float angle=.5f*float(std::atan2(crossTerm,diff));
        vec2f axis(std::cos(angle),std::sin(angle));
        float major=0,minor=0;
        for(const auto& v:body->verts) {
            const float x=v[0]-center[0],z=v[2]-center[2];
            major=std::max(major,std::abs(x*axis[0]+z*axis[1]));
            minor=std::max(minor,std::abs(z*axis[0]-x*axis[1]));
        }
        if(minor>major){std::swap(major,minor);axis=vec2f(-axis[1],axis[0]);}
        if(!(minor>.001f && major<=100.f && major*minor>=.0004f))throw std::runtime_error("Invalid WaterInteraction drop footprint");
        const float radius=std::sqrt(major*minor);
        const float area=3.14159265f*major*minor;
        constexpr float gravity=9.81f;
        // The trajectory starts with its bottom height above mean level.
        // Bracket the intersection with the animated surface, then refine
        // the time using the signed vertical gap. Cache for random seeks.
        std::lock_guard<std::mutex> lock(cache->mutex);
        auto& last=cache->last;
        auto& flight=cache->flight;
        auto& relative=cache->relative;
        auto key=json;
        key["time"]={release,height,pos[0],pos[1]};
        if(last!=key) {
            auto sample=[&](float t) {
                s.time=release+t;
                auto hit=cache->field.evaluate(s,{{pos[0],pos[1]}}).front();
                if(!hit.valid)throw std::runtime_error("WaterInteraction drop is outside the water surface");
                return hit;
            };
            const float y=s.center[1]+height;
            if(sample(0.f).y>=y)throw std::runtime_error("WaterInteraction drop starts below the wave. Increase height.");
            float a=0.f,b=std::sqrt(2.f*(height+6.f*s.rmsHeight())/gravity)+.01f;
            for(int i=0;i<6 && y-.5f*gravity*b*b>sample(b).y;++i)b*=1.5f;
            for(int i=0;i<16;++i) {
                const float t=.5f*(a+b);
                if(y-.5f*gravity*t*t>sample(t).y)a=t;else b=t;
            }
            flight=b;
            const auto hit=sample(flight);
            cache->iceThickness=hit.iceThickness;
            if(y-.5f*gravity*b*b>hit.y)throw std::runtime_error("WaterInteraction drop did not reach water");
            const float rise=hit.vy+(hit.vx*hit.nx+hit.vz*hit.nz)/std::max(.2f,hit.ny);
            relative=std::max(0.f,gravity*flight+rise);
            last=std::move(key);
        }
        const float energy=.5f*mass*relative*relative;
        if(!std::isfinite(energy))throw std::runtime_error("WaterInteraction drop energy is out of range");
        // A finite amount of liquid participates. Limit the transfer for
        // heavy projectiles and the amplitude for steep, breaking waves.
        const float liquid=1000.f*area*radius;
        const float transferred=energy*(liquid/(liquid+mass));
        const float amplitude=std::min(.92f*radius,std::sqrt(.095f*transferred/(1000.f*gravity*area)));
        const float aeration=foam*std::min(1.f,2.2f*amplitude/radius);
        const float start=release+flight;
        // Visual fracture model. Compare impact work with a capacity
        // proportional to sheet thickness squared and contact perimeter.
        const bool onIce=cache->iceThickness>.001f && s.ice.resistance>0.f;
        const float load=onIce?std::sqrt(energy/(300000.f*(radius+.1f)*s.ice.resistance))/cache->iceThickness:0.f;
        const bool supported=onIce && load<1.f;
        auto entry=impulse(time,s.depth,pos,start,duration,radius,
            supported?0.f:amplitude,supported?0.f:aeration,std::min(8.f,major/minor),axis);
        if(s.ice.amount>0.f)entry["iceLoad"]=load;
        // Quadratic drag after contact. Position and speed are continuous.
        const float t=std::clamp(time-release,0.f,flight);
        const float drag=.5f*1000.f*.65f*area/mass;
        const float travel=supported?0.f:gravity*flight*std::max(0.f,time-start);
        const float immersion=drag>0.f?std::log1p(drag*travel)/drag:travel;
        entry["drop"]={{"x",pos[0]-center[0]},{"y",s.center[1]+height-lo[1]-.5f*gravity*t*t-immersion},
                       {"z",pos[1]-center[2]},{"impactTime",start},{"energy",energy}};
        return entry;
    }
};

struct HullSource : IObjectClone<HullSource,WaterSourceObject> {
    Prim mesh,pose;
    water::HullProfile shape;
    vec2f origin;
    float heading,speed,width,length,hull,wavelength,amplitude,foam,line;
    bool animatedOrigin,propeller;
    std::array<float,4> gains;

    Json evaluate(const Json& surface) const override {
        const float time=surface.at("time"),depth=surface.at("depth"),loop=surface.at("loopDuration");
        const float seaLevel=surface.at("center")[1];
        if(!(speed>=0.f && width>=.01f && length>=width && wavelength>=.01f && amplitude>=0.f &&
             amplitude<=100.f && foam>=0.f && foam<=1.f && hull>=0.f && std::isfinite(speed+length+wavelength+heading+hull)))
            throw std::runtime_error("Invalid water wake dimensions, speed, heading, amplitude or foam");
        const float fx=std::sin(heading*radians),fz=std::cos(heading*radians);
        const vec2f pos=animatedOrigin?origin:origin+vec2f(fx,fz)*(speed*time);
        if(!std::isfinite(pos[0])||!std::isfinite(pos[1]))throw std::runtime_error("Nonfinite water wake position");
        const float k=6.28318530718f/wavelength;
        float omega=std::sqrt(9.81f*k*std::tanh(k*depth));
        if(loop>0.f) {
            const float fundamental=6.28318530718f/loop;
            omega=std::round(omega/fundamental)*fundamental;
        }
        Json wake={{"heading",heading},{"x",pos[0]},{"z",pos[1]},{"fx",fx},{"fz",fz},{"speed",speed},{"width",width},
                      {"length",length},{"hullLength",hull},{"wavelength",wavelength},{"amplitude",amplitude},{"foam",foam},
                      {"phase",speed>0.f?0.f:omega*time},{"phaseRate",omega},{"propeller",propeller}};
        for(float gain:gains)if(!(gain>=0.f && gain<=2.f))
            throw std::runtime_error("WaterInteraction wake foam source gains must be between 0 and 2");
        if(gains!=std::array<float,4>{1.f,1.f,1.f,1.f})wake["foamSources"]=gains;
        if(mesh) {
            if(shape.bow>shape.stern) {
                vec3f axisX(fz,0,-fx),axisY(0,1,0),axisZ(fx,0,fz);
                float height=-line;
                if(pose) {
                    if(pose->size()!=1)throw std::runtime_error("WaterInteraction wake expects one animated hull transform");
                    axisX=pose->attr<vec3f>("r0")[0];axisY=pose->attr<vec3f>("r1")[0];axisZ=pose->attr<vec3f>("r2")[0];
                    height=pose->verts[0][1]-(pose->has_attr("waterLevel")?pose->attr<float>("waterLevel")[0]:seaLevel);
                }
                Json a=Json::array({shape.stern,shape.bow});
                for(int i=0;i<water::HullProfile::count;++i) {
                    const auto q=shape.slices[i];
                    const float z=shape.stern+(shape.bow-shape.stern)*(i+.5f)/water::HullProfile::count;
                    const auto ridge=q.center*axisX+q.top*axisY+z*axisZ;
                    a.push_back(ridge[0]*fz-ridge[2]*fx);a.push_back(height+ridge[1]);a.push_back(q.radius);
                }
                wake["profile"]=std::move(a);
            } else {
                auto section=waterlineProfile(*mesh,line,pose,seaLevel,wake);
                wake["waterline"]=std::move(section);
            }
        }
        return wake;
    }
};
}

struct WaterInteraction : INode {
    water::HullSequence sequence;
    std::shared_ptr<EntryCache> cache;
    struct Pose {
        float time,speed,width;
        vec3f bow,right,forward,impact,velocity,waterline;
    };
    std::deque<Pose> poses;
    std::string sprayId;
    static float random(unsigned i) {
        i^=i>>16;i*=0x7feb352du;i^=i>>15;i*=0x846ca68bu;i^=i>>16;
        return float(i>>8)*(1.f/16777216.f);
    }
    void spray() {
        if(!has_input("source") || !has_input("surface") || !has_input("xforms"))
            throw std::runtime_error("Spray needs a surface, wake source and FloatOnWater xforms");
        const auto source=get_input<WaterSourceObject>("source");
        if(!std::dynamic_pointer_cast<HullSource>(source))throw std::runtime_error("Spray requires a wake source");
        const auto json=descriptor(get_input<PrimitiveObject>("surface"));
        const auto s=water::readSettings(json);
        auto bodies=get_input<PrimitiveObject>("xforms");
        const auto& w=s.wakes.at(sourceIndex(json,*source));
        if(sprayId!=source->id){poses.clear();sprayId=source->id;}
        const int count=get_input2<int>("count");
        const float size=get_input2<float>("sprayRadius"),lift=get_input2<float>("lift");
        const float offset=get_input2<float>("bowOffset");
        if(!(w.width>0.f && bodies->size()==1 && count>=0 && count<=65536 &&
             std::isfinite(size+lift+offset) && size>0.f && lift>0.f))
            throw std::runtime_error("WaterInteraction spray requires one floating transform, positive radius and lift, and 0..65536 drops");
        if(!count || s.splashScale<=0.f) {
            poses.clear();
            auto empty=Frames(0).prim;
            empty->userData().set2("omitEmptyInstances",1);
            set_output("xforms",std::move(empty));
            return;
        }
        const auto& v=bodies->attr<vec3f>("vel")[0];
        const auto& forward=bodies->attr<vec3f>("r2")[0];
        const auto& right=bodies->attr<vec3f>("r0")[0];
        const vec3f impact=bodies->has_attr("bowImpact")?bodies->attr<vec3f>("bowImpact")[0]:vec3f(0.f);
        const auto bow=bodies->verts[0]+forward*offset;
        const auto line=bodies->has_attr("bowWaterline")?bodies->attr<vec3f>("bowWaterline")[0]:vec3f(bow[1]);
        Pose pose{s.time,w.speed,w.width,bow,right,forward,impact,v,line};
        auto at=std::lower_bound(poses.begin(),poses.end(),s.time,
            [](const Pose& p,float t){return p.time<t;});
        if(at!=poses.end() && at->time==s.time) {
            *at=pose;
        } else {
            poses.insert(at,pose);
        }
        while(poses.size()>512)poses.pop_front();
        // Launch on a fixed clock. Interpolate the hull pose at birth so
        // airborne drops follow gravity through turns and sudden stops.
        const float duration=std::clamp(.33f*lift,.16f,1.25f);
        Frames frames(count);
        frames.prim->userData().set2("omitEmptyInstances",1);
        frames.prim->userData().set2("packedInstanceTransforms",1);
        size_t active=0;
        for(int i=0;i<count;++i) {
            const unsigned id=unsigned(i)*0x9e3779b9u+s.seed;
            const float age=s.time/duration+random(id+1);
            const float cycle=std::floor(age),t=(age-cycle)*duration;
            const unsigned emit=id+unsigned(int64_t(cycle))*0x85ebca6bu;
            const float birth=s.time-t;
            auto it=std::lower_bound(poses.begin(),poses.end(),birth,
                [](const Pose& p,float time){return p.time<time;});
            auto origin=pose;
            if(it!=poses.end() && it!=poses.begin() && it->time-(it-1)->time<=.25f) {
                const auto& a=*(it-1);const auto& b=*it;
                const float f=(birth-a.time)/(b.time-a.time);
                origin.bow=a.bow+(b.bow-a.bow)*f;
                origin.right=a.right+(b.right-a.right)*f;
                origin.forward=a.forward+(b.forward-a.forward)*f;
                origin.velocity=a.velocity+(b.velocity-a.velocity)*f;
                origin.impact=a.impact+(b.impact-a.impact)*f;
                origin.waterline=a.waterline+(b.waterline-a.waterline)*f;
                origin.speed=a.speed+(b.speed-a.speed)*f;
            } else origin.bow-=origin.forward*(origin.speed*t);
            const float sign=i%2?1.f:-1.f;
            const float speed=std::max(0.f,origin.speed-dot(origin.velocity,origin.forward));
            const float strike=.75f*origin.impact[sign>0?2:0]+.25f*origin.impact[1];
            const float energy=std::clamp((.16f*speed+.44f*std::max(-.09f*speed,strike))*s.splashScale,0.f,1.8f);
            const float launch=std::min(.49f*duration*9.81f,lift*energy*(.35f+.77f*random(emit+1)));
            const float strip=random(emit+2)-.5f;
            const float spread=launch*(.38f+.62f*random(emit+3));
            const float drift=origin.speed*(.22f+.35f*random(emit+4));
            const float side=sign*((.438f+.088f*strip)*origin.width+spread*t);
            origin.bow[1]=.88f*origin.waterline[sign>0?2:0]+.12f*origin.waterline[1];
            const float height=t*(launch-4.905f*t);
            const float r=random(emit+5);
            const float visibility=std::clamp(10.f*height,0.f,1.f);
            // Retire the drop when its ballistic flight returns to the launch waterline.
            if(visibility<=0.f || energy<=0.f)continue;
            const float radius=size*std::max(.002f,visibility*energy*(.16f+.75f*r*r));
            const auto velocity=origin.right*(sign*spread)+origin.forward*drift+vec3f(0.f,launch-9.81f*t,0.f);
            const auto axis=length(velocity)>1.e-6f?normalize(velocity):vec3f(0,1,0);
            const auto tangent=normalize(cross(std::abs(dot(origin.right,axis))<.9f?origin.right:origin.forward,axis));
            frames.prim->verts[active]=origin.bow+origin.right*side+origin.forward*(drift*t-.36f*origin.width*strip);
            frames.prim->verts[active][1]=origin.bow[1]+height;
            frames.right[active]=tangent*radius;
            frames.up[active]=axis*(radius*(1.f+std::min(1.65f,.42f*length(velocity))));
            frames.forward[active++]=cross(tangent,axis)*radius;
        }
        frames.prim->resize(active);
        set_output("xforms",std::move(frames.prim));
    }

    void apply() override {
        const auto mode=get_input2<std::string>("mode");
        if(mode=="Spray"){spray();return;}
        poses.clear();
        std::shared_ptr<WaterSourceObject> src;
        if(mode=="Wake") {
            auto a=std::make_shared<HullSource>();
            a->origin=get_input2<vec2f>("origin");
            a->animatedOrigin=get_input2<bool>("animatedOrigin");
            a->heading=get_input2<float>("heading");
            a->speed=get_input2<float>("speed");
            a->width=get_input2<float>("width");
            a->length=get_input2<float>("length");
            a->hull=get_input2<float>("hullLength");
            a->wavelength=get_input2<float>("wavelength");
            a->amplitude=get_input2<float>("amplitude");
            a->foam=get_input2<float>("foam");
            a->propeller=get_input2<bool>("propeller");
            a->gains={get_input2<float>("bowFoam"),get_input2<float>("hullFoam"),
                      get_input2<float>("breakerFoam"),get_input2<float>("propellerFoam")};
            a->line=get_input2<float>("waterline");
            a->mesh=get_input<PrimitiveObject>("hull",nullptr);
            a->pose=get_input<PrimitiveObject>("hullPose",nullptr);
            if(a->mesh && a->mesh->userData().has<std::string>("megaSurfaceSettings")) {
                const auto asset=Json::parse(a->mesh->userData().get2<std::string>("megaSurfaceSettings"));
                a->shape=sequence.sample(asset.at("source").get<std::string>(),
                    asset.at("frame").get<double>(),mega::playbackMode(asset.value("playback",std::string("Loop"))));
            }
            src=a;
        } else if(mode=="Impulse") {
            auto a=std::make_shared<ImpactSource>();
            a->pos=get_input2<vec2f>("position");a->start=get_input2<float>("startTime");
            a->duration=get_input2<float>("duration");a->radius=get_input2<float>("radius");
            a->strength=get_input2<float>("amplitude");a->foam=get_input2<float>("foam");
            src=a;
        } else if(mode=="Drop") {
            if(!has_input("object"))throw std::runtime_error("Drop requires the local mesh of the falling object");
            auto a=std::make_shared<DropSource>();
            a->body=get_input<PrimitiveObject>("object");a->pos=get_input2<vec2f>("position");
            a->release=get_input2<float>("releaseTime");a->height=get_input2<float>("height");
            a->mass=get_input2<float>("mass");a->foam=get_input2<float>("foam");
            a->duration=get_input2<float>("duration");
            if(!cache)cache=std::make_shared<EntryCache>();
            a->cache=cache;
            src=a;
        } else throw std::runtime_error("Unknown WaterInteraction mode");
        src->id=get_input2<std::string>("sourceId","");
        if(src->id.empty())src->id=myname;
        set_output("source",std::move(src));
    }
};

ZENDEFNODE(WaterInteraction,{
    {{"enum Wake Impulse Drop Spray","mode","Wake","Connect Wake, Impulse and Drop sources to MakeWaterSurface. Spray reads the completed surface."},
     {"string","sourceId","","Unique on this surface. Empty uses the node ID. Use explicit IDs for repeated subgraphs."},
     {"float","foam","0.85","Foam gain from 0 to 1."},
     {"float","amplitude","0.08","Wave height scale in metres."},
     {"group-line","Wake"},
     {"vec2f","origin","0,0","Source X,Z in local water coordinates."},
     {"bool","animatedOrigin","0","Use origin as the current position. Otherwise advance it from time zero."},
     {"float","heading","0","Degrees from +Z towards +X."},
     {"float","speed","3","Speed in m/s, also shapes the wake when origin is animated. Set zero for concentric ripples."},
     {"float","width","1","Beam at the waterline in metres."},{"float","length","15","Maximum wake reach behind the centre in metres."},
     {"float","hullLength","0","Waterline length in metres. Zero estimates 2.7 times the beam."},
     {"float","wavelength","1.4","Ripple wavelength or short-wave filtering scale for a moving hull, in metres."},
     {"bool","propeller","1","Include a turbulent jet and aerated trail behind powered vessels."},
     {"prim","hull","","Local hull mesh or animated MegaGeometryAsset OBJ sequence, bow along +Z."},
     {"prim","hullPose","","FloatOnWater transform for immersion, heel and trim. Without a pose, use the waterline."},
     {"float","waterline","0","Local Y of the resting water plane, normally the FloatOnWater draft."},
     {"float","bowFoam","1","Bow spray and the outward-moving shoulders of a boat wake. Gain 0 to 2."},
     {"float","hullFoam","1","Air entrained at the hull and shed from its sides. Gain 0 to 2."},
     {"float","breakerFoam","1","Air from steep, breaking wake crests. Gain 0 to 2."},
     {"float","propellerFoam","1","Aeration of the propeller wash, independent of its thrust. Gain 0 to 2."},
     {"group-line","Impact"},
     {"vec2f","position","0,0","Horizontal entry point in local X,Z."},
     {"float","duration","4","Lifetime in seconds."},
     {"group-line","Impulse"},
     {"float","startTime","0","Surface time at impact in seconds."},
     {"float","radius","0.5","Initial footprint radius in metres."},
     {"group-line","Drop"},
     {"prim","object","","Falling mesh. Connect this source and the resulting surface to FloatOnWater for the trajectory."},
     {"float","height","2","Bottom clearance above mean water level in metres at release."},
     {"float","mass","150","Mass in kilograms."},
     {"float","releaseTime","0","Surface time at release in seconds."},
     {"group-line","Spray"},
     {"prim","surface","","Surface containing the selected wake."},
     {"WaterSource","source","","Connect the wake that emits this spray."},
     {"prim","xforms","","One FloatOnWater transform for that wake."},
     {"int","count","128"},
     {"float","bowOffset","0.5","Metres ahead of the floating pivot."},
     {"float","sprayRadius","0.012","Droplet radius in metres for a unit sphere."},
     {"float","lift","2","Launch speed in m/s."}},
    {{"WaterSource","source","","Wake, impulse or drop for MakeWaterSurface or MakeList."},
     {"prim","xforms","","Spray mode only. Instance a unit sphere with these transforms."}},{},{"water"}
});
} // namespace zeno
