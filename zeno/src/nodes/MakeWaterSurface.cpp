#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/StringObject.h>
#include <zeno/types/ListObject.h>
#include <zeno/types/WaterAuthoring.h>
#include <zeno/funcs/PrimitiveUtils.h>
#include <zeno/types/UserData.h>
#include <zeno/extra/GlobalState.h>
#include <tinygltf/json.hpp>
#include <cmath>
#include <map>
#include <algorithm>
#include <glm/gtc/quaternion.hpp>
#include "SnowDisturbance.h"
#include "SnowContactMesh.h"
#include "Snowfall.h"

namespace zeno {
struct MakePrecipitation : INode {
    snow::Snowfall snowfall;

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
        const auto* state=getGlobalState();
        const bool animate=get_input2<bool>("animate");
        const float rate=bounded("rate",0.f,100.f);
        double time=bounded("time",-1.e8f,1.e8f);
        if(animate) {
            time+=double(state->frameid)*state->frame_time+state->frame_time_elapsed;
        }
        const float loop=bounded("loopDuration",0.f,1.e6f);
        if(loop>0.f && loop<1.f)throw std::runtime_error("Precipitation loop must be at least one second");
        nlohmann::json settings{
            {"name",name},{"type",kind},{"time",time},{"loopDuration",loop},
            {"rate",rate},{"wind",{wind[0],wind[1]}},
            {"visibility",bounded("visibility",0.f,4.f)},{"seed",get_input2<int>("seed")},
            {"shutter",bounded("shutter",0.f,.05f)},
            {"groundHeight",bounded("groundHeight",-1.e6f,1.e6f)},
            {"meshInteraction",get_input2<bool>("meshInteraction")}
        };
        const float accumulation=kind=="Snow"?get_input2<float>("accumulationRate",0.f):0.f;
        if(!(accumulation>=0.f && std::isfinite(accumulation)))
            throw std::runtime_error("Snow accumulation rate must be finite and nonnegative");
        if(!accumulation)snowfall.clear();
        if(kind=="Rain") {
            settings["wetness"]=bounded("wetness",0.f,1.f);
            settings["diameter"]=bounded("dropDiameter",1.f,5.f);
            settings["opticalDistance"]=bounded("opticalDistance",0.f,16.f);
        } else {
            float cover=bounded("snowCover",0.f,1.f);
            if(accumulation>0.f) {
                const double step=animate?std::max(0.,double(state->frame_time)):0.;
                const double perFrame=step*accumulation*rate/100.;
                const double mm=snowfall.update(state->frameid,perFrame);
                // field::depth uses 64 mm per unit of supply, before local
                // wind, shelter, slope, melt and the receiver's depthScale.
                cover=float(std::min(1.,cover+mm/64.));
                settings["snowfallMmPerFrame"]=perFrame;
            }
            settings["snowCover"]=cover;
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
     {"float","visibility","1","Airborne opacity multiplier from 0 to 4. Zero still allows ripples and automatic snow accumulation."},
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
     {"float","snowCover","0.65","Initial or animated snow cover on exposed ground and connected ice, 0 to 1. Start at zero for a bare surface."},
     {"float","accumulationRate","0","Fresh snow in mm/s at rate 100, before terrain depthScale. Zero uses manual cover only. Animate rate to stop or restart snowfall. The particle loop and time offset do not reset deposits."},
     {"group-line","Animation"},
     {"bool","animate","1","Use the timeline clock."},
     {"float","time","0","Seconds or timeline offset."},
     {"float","loopDuration","25","Loop length in seconds. Zero runs continuously."},
     {"int","seed","42","Random locations and sizes."}},
    {"precipitation"},{},{"primitive"},
});



// Store the sweep with the evaluated graph frame. Playing backwards, skipping
// a viewport frame or rendering the same frame twice then yields the same cut.
struct SnowInteractor : INode {
    using Segment=snow::Sweep;
    struct Pose {
        int frame;
        vec3f point;
        float heading,pitch,compression;
        vec2f size;
        int shape;
        bool engaged;
    };
    std::vector<Pose> history;
    std::vector<vec3f> vertices;
    std::vector<vec3i> triangles;
    vec2f profileSize{};
    bool profileWheel=false;
    std::shared_ptr<StringObject> profile;

    // Use the same tangent for a segment in either direction. Projecting
    // onto the last pose alone offsets the tread on a return through a bend.
    static float wheelHeading(const Pose& a,const Pose& b) {
        if(a.heading==b.heading || (a.point[0]==b.point[0] && a.point[2]==b.point[2]))
            return b.heading;
        const double turn=std::remainder(double(b.heading)-a.heading,360.);
        return float(std::remainder(double(a.heading)+.5*turn,360.));
    }

    std::shared_ptr<StringObject> bake(std::shared_ptr<PrimitiveObject> mesh,vec2f size,bool wheel) {
        if(mesh->polys.size() || mesh->quads.size()) {
            mesh=std::make_shared<PrimitiveObject>(*mesh);
            if(mesh->polys.size())primTriangulate(mesh.get(),false,false,false);
            if(mesh->quads.size())primTriangulateQuads(mesh.get());
        }
        // Mesh nodes can edit a primitive in place. Compare just positions
        // and topology, ignoring material, UV and normal updates.
        auto same=[](const auto& a,const auto& b) {
            return a.size()==b.size() && (a.empty() ||
                std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]))==0);
        };
        if(profile && wheel==profileWheel && size[0]==profileSize[0] && size[1]==profileSize[1] &&
           same(vertices,mesh->verts.values) && same(triangles,mesh->tris.values))return profile;
        auto map=snow::bakeProfile(mesh->verts,mesh->tris,size[0],size[1],wheel);
        vertices=mesh->verts.values;
        triangles=mesh->tris.values;
        profileSize=size;
        profileWheel=wheel;
        profile=std::make_shared<StringObject>(map.encode());
        return profile;
    }

    // The contact and the rigid mesh use the same path, including on a seek.
    // Boot/box pivots are at the sole, round objects pivot about their axle.
    std::shared_ptr<PrimitiveObject> motion(const Pose& pose,const std::string& mode,
                                            PrimitiveObject& contact,int frame,float dt,bool detailed) const {
        const bool rolling=pose.shape==1 || pose.shape==2;
        const bool shed=rolling && mode=="Auto";
        contact.userData().set2("snowSheds",int(shed));
        const float radius=rolling ? .5f*pose.size[pose.shape==1?0:1] : 0.f;
        const glm::vec3 up(0,1,0);
        auto heading=glm::angleAxis(glm::radians(pose.heading),up);
        glm::quat orientation=heading*glm::angleAxis(glm::radians(-pose.pitch),glm::vec3(1,0,0));
        float travel=0;
        snow::Cap coating;
        std::vector<snow::Launch> grains;
        if(rolling) {
            glm::quat roll(1,0,0,0);
            for(size_t i=1;i<history.size();++i) {
                const auto& a=history[i-1];
                const auto& b=history[i];
                if(int64_t(b.frame)!=int64_t(a.frame)+1 || !a.engaged || !b.engaged)continue;
                const auto d=b.point-a.point;
                const float angle=glm::radians(detailed && pose.shape==2?wheelHeading(a,b):b.heading);
                const glm::vec3 forward(sinf(angle),0,cosf(angle));
                glm::vec3 v(d[0],0,d[2]);
                if(pose.shape==2)v=forward*glm::dot(v,forward);
                const float length=glm::length(v);
                if(length<1.e-7f)continue;
                const float arc=length/(.5f*b.size[pose.shape==1?0:1]);
                travel+=arc;
                const glm::vec3 axis=pose.shape==1 ? glm::cross(up,v/length) :
                    glm::vec3(glm::dot(v,forward)>0?1.f:-1.f,0,0);
                if(shed && a.shape==pose.shape && b.shape==pose.shape) {
                    const auto yaw=glm::angleAxis(angle,up);
                    const auto initial=yaw*glm::angleAxis(glm::radians(-b.pitch),glm::vec3(1,0,0));
                    if(pose.shape==1 && travel==arc)
                        coating.orient(glm::conjugate(initial)*(v/length));
                    // The rigid pose holds after the last path sample, but
                    // detached snow continues falling on the scene clock.
                    snow::release(travel-arc,travel,{a.point[0],a.point[1],a.point[2]},
                        {d[0],d[1],d[2]},pose.shape==1?axis:yaw*axis,
                        pose.shape==1?roll*initial:yaw*roll,.5f*b.size[pose.shape==1?0:1],
                        pose.shape==2?.5f*b.size[0]:0.f,dt,float(int64_t(frame)-b.frame)*dt,
                        coating,
                        [&](const snow::Launch& c){grains.push_back(c);});
                }
                roll=glm::normalize(glm::angleAxis(arc,axis)*roll);
            }
            orientation=pose.shape==1?roll*orientation:orientation*roll;
        }
        if(!grains.empty()) {
            contact.userData().set2("snowCap",vec2i(int(coating.x),int(coating.z)));
            contact.resize(grains.size());
            auto& ids=contact.verts.add_attr<int>("id");
            for(size_t k=0;k<grains.size();++k) {
                const auto& g=grains[k];
                contact.verts[k]={g.origin.x,g.origin.y,g.origin.z};
                ids[k]=g.id;
            }
            contact.verts.add_attr<vec3f>("velocity");
            contact.verts.add_attr<vec3f>("axis");
            contact.verts.add_attr<vec3f>("outward");
            contact.verts.add_attr<vec2f>("ageSize");
            auto& velocity=contact.verts.attr<vec3f>("velocity");
            auto& axis=contact.verts.attr<vec3f>("axis");
            auto& outward=contact.verts.attr<vec3f>("outward");
            auto& ageSize=contact.verts.attr<vec2f>("ageSize");
            for(size_t k=0;k<grains.size();++k) {
                const auto& g=grains[k];
                velocity[k]={g.velocity.x,g.velocity.y,g.velocity.z};
                axis[k]={g.side.x,g.side.y,g.side.z};
                outward[k]={g.outward.x,g.outward.y,g.outward.z};
                ageSize[k]={g.age,g.size};
            }
        }
        auto out=std::make_shared<PrimitiveObject>();
        out->resize(1);
        out->verts[0]=pose.point+vec3f(0,radius,0);
        const auto r=glm::mat3_cast(orientation);
        for(int i=0;i<3;++i)
            out->verts.add_attr<vec3f>("r"+std::to_string(i))[0]={r[i].x,r[i].y,r[i].z};
        // Only animated meshes wired to this output opt into attached snow.
        // Encode the retained fraction and the cap axis in object space.
        const bool carry=mode=="Carry" || (mode=="Auto" && pose.shape==3);
        int state=1; // bare, including after the last snow has slid off
        if(shed && pose.shape==1) {
            state=int(coating.state(travel));
        } else if(carry || shed) {
            const float slip=shed?snow::slide(travel):0.f;
            const glm::vec3 down=glm::conjugate(orientation)*(-up);
            const glm::vec3 axis=glm::normalize(up+slip*.85f*glm::vec3(down.x,0,down.z));
            const int remaining=int(127.f*(1.f-slip)+.5f);
            const auto pack=[](float x){return 128+int(std::round(127.f*x));};
            if(remaining)state=(remaining<<24)|(pack(axis.z)<<16)|(pack(axis.y)<<8)|pack(axis.x);
        }
        out->userData().set2("movingSnow",state);
        if(shed)out->userData().set2("animatedMetadata",1);
        return out;
    }

    void apply() override {
        const auto kind=get_input2<std::string>("shape");
        const int shape=kind=="Boot"?0:kind=="Sphere"?1:kind=="Wheel"?2:kind=="Box"?3:-1;
        const auto size=get_input2<vec2f>("size");
        if(shape<0 || !(size[0]>=.01f && size[0]<=20.f && size[1]>=.01f && size[1]<=20.f))
            throw std::runtime_error("Invalid snow contact shape or size");
        const int frame=getGlobalState()->frameid;
        const float heading=get_input2<float>("heading"),pitch=get_input2<float>("pitch");
        const float pressure=get_input2<float>("compression");
        if(!(std::isfinite(heading) && std::abs(pitch)<=80.f && pressure>=0 && pressure<=1))
            throw std::runtime_error("Invalid snow contact orientation or compression");
        const auto position=get_input2<vec3f>("position");
        const bool enabled=get_input2<bool>("enabled");
        Pose pose{frame,position,heading,pitch,enabled?pressure:0.f,size,shape,enabled};
        // An optional baked path also supports cold evaluation at any frame.
        // Live input records only the graph frames that were actually evaluated.
        if(has_input("path")) {
            const auto path=get_input<PrimitiveObject>("path");
            const int first=get_input2<int>("startFrame");
            history.clear();
            const auto* yaw=path->verts.has_attr("heading")?&path->verts.attr<float>("heading"):nullptr;
            const auto* tilt=path->verts.has_attr("pitch")?&path->verts.attr<float>("pitch"):nullptr;
            const auto* load=path->verts.has_attr("compression")?&path->verts.attr<float>("compression"):nullptr;
            for(size_t i=0;i<path->size() && int64_t(first)+int64_t(i)<=frame;++i) {
                pose={int(int64_t(first)+int64_t(i)),position+path->verts[i],yaw?(*yaw)[i]:heading,
                      tilt?(*tilt)[i]:pitch,enabled?pressure*(load?(*load)[i]:1.f):0.f,size,shape,
                      enabled && (!load || (*load)[i]>0.f)};
                history.push_back(pose);
            }
        } else {
            while(!history.empty() && history.back().frame>=frame)history.pop_back();
            history.push_back(pose);
        }
        const bool sweep=get_input2<bool>("sweep");
        const bool detailed=(shape==0 || shape==2) && has_input("contactMesh");
        // Leave a little space outside the actual sole for the snow wall.
        const vec2f footprint=detailed && shape==0?size+vec2f(2.f*snow::soleMargin):size;
        std::vector<Segment> segments;
        std::vector<int> frames;
        // The spray uses first contact. Recovery starts when a stationary
        // sole or wheel lifts, without re-emitting powder while planted.
        std::vector<int> lastPress;
        const Pose* previous=nullptr;
        const Pose* lastPose=nullptr;
        float roll=0.f;
        for(const auto& b:history) {
            if(!(std::isfinite(b.heading) && std::abs(b.pitch)<=80.f && b.compression>=0.f && b.compression<=1.f &&
                 std::abs(b.point[0])<=1.e8f && std::abs(b.point[1])<=1.e8f && std::abs(b.point[2])<=1.e8f))
                throw std::runtime_error("Invalid snow contact pose");
            const float startRoll=roll;
            float tangent=b.heading;
            if(detailed && shape==2 && lastPose && lastPose->engaged && b.engaged &&
               int64_t(lastPose->frame)+1==b.frame) {
                const auto d=b.point-lastPose->point;
                tangent=wheelHeading(*lastPose,b);
                const float yaw=glm::radians(tangent);
                roll+=(d[0]*sinf(yaw)+d[2]*cosf(yaw))/(.5f*b.size[1]);
            }
            lastPose=&b;
            if(!b.compression){ previous=nullptr; continue; }
            const auto& a=previous && sweep && int64_t(previous->frame)+1==b.frame ? *previous:b;
            Segment s{a.point[0],a.point[1],a.point[2],b.point[0],b.point[1],b.point[2],
                      b.size[0],b.size[1],b.heading,b.pitch,b.compression,float(b.shape)};
            const bool connected=&a!=&b;
            if(detailed && b.shape==shape) {
                s[12]=1.f;
                if(shape==2) {
                    // A held wheel must not stamp the endpoint again with
                    // a different tangent from its incoming curved segment.
                    if(connected && a.shape==shape && a.heading==b.heading &&
                       a.pitch==b.pitch && a.compression==b.compression &&
                       a.size[0]==b.size[0] && a.size[1]==b.size[1] &&
                       std::equal(s.begin(),s.begin()+3,s.begin()+3)) {
                        previous=&b;
                        lastPress.back()=b.frame;
                        continue;
                    }
                    if(connected)s[8]=tangent;
                    s[13]=(connected?startRoll:roll)-glm::radians(b.pitch);
                }
                if(shape==0) {
                    // Preserve the intermediate poses for heel and toe contact.
                    s[6]=footprint[0];s[7]=footprint[1];
                }
            }
            previous=&b;
            if(!segments.empty() && segments.back()==s) {
                lastPress.back()=b.frame;
                continue;
            }
            // Keep the emission clock until the receiver has measured the
            // work of each step. Only the persistent map coalesces runs.
            segments.push_back(s);
            frames.push_back(b.frame);
            lastPress.push_back(b.frame);
        }
        auto result=std::make_shared<PrimitiveObject>();
        if(detailed && !segments.empty())
            result->userData().set("snowProfile",bake(get_input<PrimitiveObject>("contactMesh"),footprint,shape==2));
        result->userData().set2("snowContacts",nlohmann::json(segments).dump());
        result->userData().set2("snowFrames",nlohmann::json(frames).dump());
        if(previous)lastPress.back()=frame;
        if(lastPress!=frames)result->userData().set2("snowLastPress",nlohmann::json(lastPress).dump());
        set_output("xform",motion(pose,get_input2<std::string>("snowRetention"),
                                  *result,frame,getGlobalState()->frame_time,detailed));
        set_output("contact",std::move(result));
        set_output2("position",pose.point);
    }
};
ZENDEFNODE(SnowInteractor,{
    {{"enum Boot Sphere Wheel Box","shape","Boot"},
     {"vec3f","position","0,0,0","Bottom centre in receiver space (+Y up, metres). With a path this is an offset."},
     {"vec2f","size","0.115,0.28","Width and length in metres. Sphere uses width as diameter, wheel uses length as diameter."},
     {"float","heading","0","Degrees from +Z toward +X."},
     {"float","pitch","0","Sole or box tilt in degrees. Positive raises the front."},
     {"float","compression","0.85","Fraction of penetration retained in the snow, 0 to 1."},
     {"bool","enabled","1","Disable contact during a jump or to break a track."},
     {"bool","sweep","1","Connect consecutive samples for a continuous track."},
     {"primitive","path","","One bottom position per frame. Optional float attributes heading, pitch (degrees) and compression (0 to 1)."},
     {"int","startFrame","0","Frame of the first path vertex."},
     {"primitive","contactMesh","","Optional local boot or tire mesh before xform, in metres. Centre the sole at the origin or the wheel on its X axle. Use size for the footprint bounds and rolling diameter."},
     {"enum Auto Carry Clear","snowRetention","Auto","For the animated mesh connected via xform. Auto sheds snow on rolling spheres and wheels, keeps it on boxes and leaves boots clear."}},
    {{"primitive","contact"},{"vec3f","position"},{"primitive","xform","","Rigid pose for MakeSceneNode_v2. Center round meshes on their axle and other meshes on their bottom."}},{},{"primitive"},
});

// A snow layer is a separately shaded surface. Keep the original primitives
// intact, including when a receiver also feeds another scene branch.
struct MakeSnowSurface : INode {
    // Track contacts need the amount already settled at each past press.
    // Keep the change points locally instead of serializing a growing history.
    snow::Snowfall snowfall;

    snow::LandingSurface::History landings;
    // A porous aggregate shared by the pieces and the finer powder. Small
    // rounded grains leave real gaps for transmission and partial shadows.
    static void addGrain(PrimitiveObject& mesh,vec3f center,float radius,int sides,int rings) {
        const int first=int(mesh.verts.size());
        mesh.verts.push_back(center+vec3f(0,radius,0));
        auto index=[=](int i,int j){return first+1+i*sides+j%sides;};
        for(int i=0;i<rings;++i) {
            const float a=3.14159265f*(i+1)/(rings+1);
            for(int j=0;j<sides;++j) {
                const float b=6.2831853f*(j+.5f*(i%2))/sides;
                const float scale=radius*(.87f+.24f*snow::random01(index(i,j)));
                mesh.verts.push_back(center+scale*vec3f(sinf(a)*cosf(b),cosf(a),sinf(a)*sinf(b)));
            }
        }
        mesh.verts.push_back(center+vec3f(0,-.83f*radius,0));
        auto& normal=mesh.verts.attr<vec3f>("nrm");
        normal.resize(mesh.verts.size());
        for(size_t i=first;i<mesh.verts.size();++i)normal[i]=normalize(mesh.verts[i]-center);
        for(int j=0;j<sides;++j) {
            mesh.tris.push_back(vec3i(first,index(0,j+1),index(0,j)));
            for(int i=1;i<rings;++i) {
                const int a=index(i-1,j),b=index(i-1,j+1),c=index(i,j),d=index(i,j+1);
                mesh.tris.push_back(vec3i(a,b,c));
                mesh.tris.push_back(vec3i(c,b,d));
            }
            mesh.tris.push_back(vec3i(first+1+rings*sides,index(rings-1,j),index(rings-1,j+1)));
        }
    }
    static std::shared_ptr<PrimitiveObject> clumpMesh() {
        auto mesh=std::make_shared<PrimitiveObject>();
        mesh->verts.add_attr<vec3f>("nrm");
        auto direction=[](unsigned k) {
            const float y=2.f*snow::random01(k)-1.f;
            const float angle=6.283185f*snow::random01(k+1);
            const float r=sqrtf(1.f-y*y);
            return vec3f(r*cosf(angle),y,r*sinf(angle));
        };
        for(unsigned i=0;i<30;++i) {
            const unsigned k=883u+64u*i;
            // The broken core has overlapping grains. Leave open gaps in
            // the outer spray, including when the camera crosses a packet.
            const bool core=i<9;
            const auto center=direction(k)*(core?.19f*snow::random01(k+2):.19f+.82f*snow::random01(k+2));
            for(int j=0;j<6;++j) {
                const unsigned h=k+4+4*j;
                const float spread=snow::random01(h+2);
                const auto point=center+direction(h)*(core?.04f+.16f*spread:.16f+.48f*spread);
                const float r=(.03f+.048f*snow::random01(h+3))*(1.f-.40f*spread);
                addGrain(*mesh,point,core?1.48f*r:r,core?6:5,core?2:1);
            }
        }
        mesh->userData().set2("movingSnow",1);
        return mesh;
    }

    void apply() override {
        const auto name=get_input2<std::string>("objectName");
        const float edge=get_input2<float>("edgePixels");
        const float thickness=get_input2<float>("depthScale");
        const float refillRate=get_input2<float>("refillRate");
        const float meltRate=get_input2<float>("meltRate");
        const int start=get_input2<int>("weatherStartFrame");
        const auto* state=getGlobalState();
        if(!(refillRate>=0.f && std::isfinite(refillRate) && meltRate>=0.f && std::isfinite(meltRate)))
            throw std::runtime_error("Snow weathering rates must be finite and nonnegative");
        // Evaluate the weather clock from the graph frame, not the last
        // displayed frame. Keep slow accumulation below one tile unit.
        const double step=std::max(0.,double(state->frame_time))*.001;
        auto elapsed=[&](int frame){return std::max(0.,double(frame)-start)*step;};
        const float melt=thickness>0.f?float(std::min(.1,elapsed(state->frameid)*meltRate/thickness)):0.f;
        const int budget=get_input2<int>("geometryBudgetMiB");
        if(name.empty() || !(edge>=.5f && edge<=256.f) ||
           !(thickness>=0.f && thickness<=10.f) || budget<64)
            throw std::runtime_error("Invalid snow surface name, depth, screen-space error or memory budget");
        auto cover=get_input2<float>("snowCover");
        auto wind=get_input2<vec2f>("wind");
        int seed=get_input2<int>("seed");
        bool coatReceiver=false;
        double mmPerFrame=-1.;
        if(has_input("precipitation")) {
            const auto field=get_input<PrimitiveObject>("precipitation");
            const auto settings=nlohmann::json::parse(field->userData().get2<std::string>("precipitationSettings"));
            if(settings.at("type")!="Snow")throw std::runtime_error("MakeSnowSurface requires a Snow field");
            cover=settings.at("snowCover").get<float>();
            wind={settings.at("wind")[0].get<float>(),settings.at("wind")[1].get<float>()};
            seed=settings.at("seed").get<int>();
            mmPerFrame=settings.value("snowfallMmPerFrame",-1.);
            coatReceiver=settings.value("meshInteraction",false) && (mmPerFrame>=0. ||
                         (settings.at("visibility").get<float>()>0.f && settings.at("rate").get<float>()>0.f));
        }
        if(mmPerFrame>=0. && has_input("interactors"))snowfall.update(state->frameid,mmPerFrame);
        else snowfall.clear();
        const double initial=snowfall.at(start);
        auto settled=[&](int frame){
            const double fresh=std::max(0.,snowfall.at(frame)-initial)*thickness*.001;
            const double metres=elapsed(frame)*refillRate+fresh;
            return unsigned(std::min(double(UINT_MAX-65536u),metres*snow::field::CutUnits));
        };
        const unsigned refill=settled(state->frameid);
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
        auto clumps=std::make_shared<PrimitiveObject>();
        // A static receiver can have animated precipitation even without
        // contact or melt. Keep the geometry delta, refresh its settings.
        layer->userData().set2("animatedMetadata",1);
        if(meltRate>0.f) {
            settings["snow"]["melt"]=melt;
        }
        // A zero transform is invisible to the scene builder. Keep the shared
        // mesh present on frame zero, and each falling piece at a stable index
        // for motion vectors even as earlier pieces land.
        clumps->resize(1);
        clumps->verts[0]=vec3f(0);
        for(auto key:{"r0","r1","r2"})clumps->verts.add_attr<vec3f>(key)[0]=vec3f(0);
        if(has_input("interactors")) {
            size_t baseId=0,source=0;
            snow::Disturbance disturbed(getGlobalState()->frameid,getGlobalState()->frame_time);
            std::vector<snow::Launch> launches;
            std::vector<std::shared_ptr<StringObject>> profiles;
            auto xyz=[](const vec3f& v){return glm::vec3(v[0],v[1],v[2]);};
            auto add=[&](const std::shared_ptr<IObject>& obj) {
                const auto prim=std::dynamic_pointer_cast<PrimitiveObject>(obj);
                if(!prim || !prim->userData().has("snowContacts"))
                    throw std::runtime_error("Snow interactors must come from SnowInteractor");
                auto spans=nlohmann::json::parse(prim->userData().get2<std::string>("snowContacts"));
                // Share one payload across all placements of the same tread.
                size_t id=0;
                if(prim->userData().has("snowProfile")) {
                    auto profile=prim->userData().get<StringObject>("snowProfile");
                    while(id<profiles.size() && profiles[id]->value!=profile->value)++id;
                    if(id==profiles.size()) {
                        profiles.push_back(profile);
                        layer->userData().set("snowProfile"+std::to_string(id),profile);
                    }
                    ++id;
                }
                std::vector<int> frames;
                if(prim->userData().has("snowFrames"))
                    frames=nlohmann::json::parse(prim->userData().get2<std::string>("snowFrames")).get<std::vector<int>>();
                std::vector<int> last;
                if(refill && prim->userData().has("snowLastPress")) {
                    last=nlohmann::json::parse(prim->userData().get2<std::string>("snowLastPress")).get<std::vector<int>>();
                    if(last.size()!=frames.size() || last.size()!=spans.size())
                        throw std::runtime_error("Invalid snow hold history");
                }
                std::vector<snow::Sweep> path;
                std::vector<int> times;
                for(size_t k=0;k<spans.size();++k) {
                    auto s=spans[k].get<snow::Sweep>();
                    if(s[12]!=0)s[12]=float(id);
                    path.push_back(s);
                    if(!last.empty()) {
                        times.push_back(frames[k]);
                        if(last[k]>frames[k]) {
                            path.push_back(snow::heldEndpoint(s));
                            times.push_back(last[k]);
                        }
                    }
                }
                if(!last.empty())frames.swap(times);
                disturbed.add(path,frames,source++,!refill);
                if(refill && !path.empty()) {
                    settings["snow"]["refill"]=refill;
                    for(size_t k=0;k<path.size();++k)
                        settings["snow"]["pressed"].push_back(frames.empty()?0u:settled(frames[k]));
                }
                for(const auto& span:path)settings["snow"]["contacts"].push_back(span);
                if(coatReceiver && cover>0 && thickness>0 && prim->size()) {
                    const auto& ids=prim->verts.attr<int>("id");
                    const auto& velocity=prim->verts.attr<vec3f>("velocity");
                    const auto& axis=prim->verts.attr<vec3f>("axis");
                    const auto& outward=prim->verts.attr<vec3f>("outward");
                    const auto& ageSize=prim->verts.attr<vec2f>("ageSize");
                    const float scale=std::min(1.f,cover*2.f);
                    const auto cap=prim->userData().get2<vec2i>("snowCap");
                    for(size_t k=0;k<prim->size();++k) {
                        if(ids[k]<0 || ids[k]>=snow::clumpCount || baseId>INT_MAX-snow::clumpCount)
                            throw std::runtime_error("Invalid snow clump index");
                        const auto normal=xyz(outward[k]);
                        const float size=ageSize[k][1]*(glm::dot(normal,normal)>.5f?1.f:scale);
                        launches.push_back({xyz(prim->verts[k]),xyz(velocity[k]),xyz(axis[k]),
                            ageSize[k][0],size,int(baseId)+ids[k],normal,{unsigned(cap[0]),unsigned(cap[1])}});
                    }
                }
                if(prim->size() || prim->userData().get2<int>("snowSheds",0))baseId+=snow::clumpCount;
            };
            auto inputContacts=get_input("interactors");
            if(auto list=std::dynamic_pointer_cast<ListObject>(inputContacts))
                for(const auto& item:list->arr)add(item);
            else add(inputContacts);
            if(!launches.empty() || (cover>0.f && thickness>0.f && disturbed.active())) {
                snow::LandingSurface surface({wind[0],wind[1],cover,unsigned(seed)},thickness,refill,melt);
                for(const auto& profile:profiles)surface.addProfile(profile->value);
                disturbed.prepare(surface,settled);
                surface.project(layer->verts,layer->tris,launches,disturbed.lower,disturbed.upper);
                surface.reuse(landings);
                std::vector<snow::Piece> pieces;
                const size_t fragments=baseId+disturbed.capacity(source);
                for(const auto& launch:launches)surface.scatter(launch,fragments,pieces);
                disturbed.emit(surface,baseId,seed,pieces);
                size_t count=1;
                for(const auto& piece:pieces)count=std::max(count,size_t(piece.id)+1);
                clumps->resize(count);
                for(auto key:{"pos","r0","r1","r2"}) {
                    auto& dst=clumps->attr<vec3f>(key);
                    std::fill(dst.begin(),dst.end(),vec3f(0));
                    for(const auto& piece:pieces) {
                        const auto v=key[0]=='p'?piece.center:piece.basis[key[1]-'0'];
                        dst[piece.id]={v.x,v.y,v.z};
                    }
                }
            }
        }
        auto& ud=layer->userData();
        ud.set2("ResourceType",std::string("MegaGeometrySurface"));
        ud.set2("ObjectName",name);
        ud.set2("megaSurfaceSettings",settings.dump());
        set_output("prim",std::move(layer));
        clumps->userData().set2("packedInstanceTransforms",1);
        if(has_input("interactors")) {
            static const auto prototype=clumpMesh();
            set_output("clumpMesh",std::make_shared<PrimitiveObject>(*prototype));
        } else {
            set_output("clumpMesh",std::make_shared<PrimitiveObject>());
        }
        set_output("clumpXforms",std::move(clumps));
    }
};
ZENDEFNODE(MakeSnowSurface,{
    {{"string","objectName","SnowLayer"},
     {"","receivers","","Mesh or list of meshes in a shared local space (+Y up, metres). Include shelter meshes."},
     {"primitive","precipitation","","Optional MakePrecipitation snow field overrides snowCover, wind and seed."},
     {"","interactors","","SnowInteractor contact or list of contacts in this receiver's coordinates."},
     {"float","depthScale","1","Multiplier for deposited snow thickness."},
     {"float","edgePixels","10","Target projected edge length of snow triangles."},
     {"int","geometryBudgetMiB","64","Budget for both adaptive grid banks, minimum 64 MiB."},
     {"bool","smoothTerrain","0","Include the smooth +Y terrain in this output. Bind its material before this node and the snow material after it. Do not add the input mesh separately."},
     {"group-line","Standalone snow"},
     {"float","snowCover","0.65"},{"vec2f","wind","0.54,0.43"},{"int","seed","42"},
     {"group-line","Weathering"},
     {"float","refillRate","0","Extra track refill in mm/s in addition to automatic snowfall. Zero lets precipitation alone fill tracks and soften ridges."},
     {"float","meltRate","0","Snow depth lost in mm/s across this receiver. Thin deposits disappear first."},
     {"int","weatherStartFrame","0","First frame of track recovery and melt. The connected field controls ground accumulation independently."}},
    {{"primitive","prim"},{"primitive","clumpMesh","","Bind the snow material to this shared mesh for kicked-up powder and snow shed from rolling objects."},
     {"primitive","clumpXforms","","Connect to xforms on the dynamic scene node for clumpMesh. Keep its mesh unchanged and animate the matrices."}},{},{"primitive"},
});

void WaterSpectrumObject::write(nlohmann::json& settings) const {
    auto check=[](const char* name,float v,float low,float high) {
        if(!std::isfinite(v)||v<low||v>high)
            throw std::runtime_error(std::string("Water ")+name+" is out of range");
        return v;
    };
    if(!std::isfinite(windDirection[0]+windDirection[1]) || !std::isfinite(amplitude+period+windSpeed) ||
       resolution<0 || seed<0)throw std::runtime_error("Invalid WaterSpectrum wind or FFT grid");
    settings["wind"]={windDirection[0],windDirection[1]};
    settings["amplitude"]=amplitude;
    settings["period"]=period;
    settings["windSpeed"]=windSpeed;
    settings["resolution"]=resolution;
    settings["seed"]=seed;
    if(!std::isfinite(choppiness)||choppiness<0.f||choppiness>2.f)
        throw std::runtime_error("Water choppiness must be between 0 and 2");
    if(choppiness>0.f)settings["choppiness"]=choppiness;
    settings["bubbleScattering"]=check("bubbleScattering",bubbleScattering,0.f,4.f);
    settings["splashScale"]=check("splashScale",splashScale,0.f,4.f);
    settings["bubbleFeedback"]=check("bubbleFeedback",bubbleFeedback,0.f,2.f);
    settings["localFlip"]=localFlip;
    if(!std::isfinite(foamThreshold)||foamThreshold<0.f||foamThreshold>1.f||
       !std::isfinite(foamLifetime)||foamLifetime<0.f)
        throw std::runtime_error("Water requires a foam threshold in [0,1] and a nonnegative foam lifetime");
    if(foamThreshold!=.24f)settings["foamThreshold"]=foamThreshold;
    if(choppiness>0.f && foamLifetime>0.f)settings["foamLifetime"]=foamLifetime;
    if(cascades<1 || cascades>4)throw std::runtime_error("Water requires 1 to 4 FFT cascades");
    if(cascades>1)settings["cascades"]=cascades;
    if(spectrum!="Phillips" && spectrum!="JONSWAP")
        throw std::runtime_error("Water spectrum must be Phillips or JONSWAP");
    check("salinity",salinity,0.f,40.f);
    const float persistence=check("foamPersistence",foamPersistence,.1f,4.f);
    const float lifetime=check("bubbleLifetime",bubbleLifetime,.1f,4.f);
    if(!(std::abs(current[0])<=5.f && std::abs(current[1])<=5.f))
        throw std::runtime_error("Wake current must be within +/-5 m/s on each axis");
    if(salinity!=35.f)settings["salinity"]=salinity;
    if(persistence!=1.f)settings["foamPersistence"]=persistence;
    if(lifetime!=1.f)settings["bubbleLifetime"]=lifetime;
    if(current[0]!=0.f || current[1]!=0.f)settings["current"]={current[0],current[1]};
    check("wakeChop",wakeChop,0.f,2.f);
    if(wakeChop>0.f)settings["wakeChop"]=wakeChop;
    check("crestDepth",crestDepth,0.f,10.f);
    if(crestDepth>0.f)settings["crestDepth"]=crestDepth;
    const float spread=check("windSpread",windSpread,0.f,90.f);
    if(spread>0.f && spread<1.f)throw std::runtime_error("Water wind spread must be zero or at least one degree");
    if(spread>0.f)settings["windSpread"]=spread;
    if(spectrum=="JONSWAP") {
        settings["spectrum"]=spectrum;
        settings["peakPeriod"]=check("peakPeriod",peakPeriod,0.f,100.f);
        settings["peakEnhancement"]=check("peakEnhancement",peakEnhancement,1.f,7.f);
        // The renderer measures amplitude as RMS height. Hs is four times RMS.
        settings["amplitude"]=.25f*check("significantHeight",significantHeight,0.f,400.f);
        // Deep-water JONSWAP growth in dimensionless fetch (Apsley,
        // Hydraulics 3, section 3.5.1). Limit the available fetch when
        // the wind has not persisted long enough to develop the sea.
        const double fetch=1000.*check("windFetch",windFetch,0.f,10000.f);
        if(fetch>0.) {
            constexpr double g=9.81;
            const double u=check("windSpeed",windSpeed,0.f,100.f);
            const double seconds=3600.*check("windDuration",windDuration,0.f,8760.f);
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
    const float swell=check("swellHeight",swellHeight,0.f,400.f);
    if(swell>0.f) {
        const auto& direction=swellDirection;
        if(!std::isfinite(direction[0])||!std::isfinite(direction[1])||(!direction[0]&&!direction[1]))
            throw std::runtime_error("Water swell requires a finite nonzero direction");
        settings["swellHeight"]=swell;
        const float gamma=check("swellEnhancement",swellEnhancement,0.f,7.f);
        if(gamma>0.f) {
            if(gamma<1.f)throw std::runtime_error("Swell peak enhancement must be zero or at least one");
            settings["swellEnhancement"]=gamma;
        }
        settings["swellDirection"]={direction[0],direction[1]};
        settings["swellPeriod"]=check("swellPeriod",swellPeriod,.1f,100.f);
        settings["swellSpread"]=check("swellSpread",swellSpread,1.f,90.f);
    }
}

struct WaterSpectrum : INode {
    void apply() override {
        auto o=std::make_shared<WaterSpectrumObject>();
        o->spectrum=get_input2<std::string>("spectrum",o->spectrum);
        o->windDirection=get_input2<vec2f>("windDirection",o->windDirection);
        o->windSpeed=get_input2<float>("windSpeed",o->windSpeed);
        o->windSpread=get_input2<float>("windSpread",o->windSpread);
        o->amplitude=get_input2<float>("amplitude",o->amplitude);
        o->significantHeight=get_input2<float>("significantHeight",o->significantHeight);
        o->peakPeriod=get_input2<float>("peakPeriod",o->peakPeriod);
        o->windFetch=get_input2<float>("windFetch",o->windFetch);
        o->windDuration=get_input2<float>("windDuration",o->windDuration);
        o->peakEnhancement=get_input2<float>("peakEnhancement",o->peakEnhancement);
        o->swellHeight=get_input2<float>("swellHeight",o->swellHeight);
        o->swellDirection=get_input2<vec2f>("swellDirection",o->swellDirection);
        o->swellEnhancement=get_input2<float>("swellEnhancement",o->swellEnhancement);
        o->swellPeriod=get_input2<float>("swellPeriod",o->swellPeriod);
        o->swellSpread=get_input2<float>("swellSpread",o->swellSpread);
        o->choppiness=get_input2<float>("choppiness",o->choppiness);
        o->foamThreshold=get_input2<float>("foamThreshold",o->foamThreshold);
        o->crestDepth=get_input2<float>("crestDepth",o->crestDepth);
        o->foamLifetime=get_input2<float>("foamLifetime",o->foamLifetime);
        o->current=get_input2<vec2f>("current",o->current);
        o->salinity=get_input2<float>("salinity",o->salinity);
        o->foamPersistence=get_input2<float>("foamPersistence",o->foamPersistence);
        o->bubbleLifetime=get_input2<float>("bubbleLifetime",o->bubbleLifetime);
        o->wakeChop=get_input2<float>("wakeChop",o->wakeChop);
        o->bubbleFeedback=get_input2<float>("bubbleFeedback",o->bubbleFeedback);
        o->bubbleScattering=get_input2<float>("bubbleScattering",o->bubbleScattering);
        o->splashScale=get_input2<float>("splashScale",o->splashScale);
        o->localFlip=get_input2<bool>("localFlip",o->localFlip);
        o->period=get_input2<float>("period",o->period);
        o->resolution=get_input2<int>("resolution",o->resolution);
        o->cascades=get_input2<int>("cascades",o->cascades);
        o->seed=get_input2<int>("seed",o->seed);
        set_output("spectrum",std::move(o));
    }
};
ZENDEFNODE(WaterSpectrum,{
    {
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
     {"float","foamThreshold","0.24","Fractional area compression where whitecaps start. Lower values give more foam. ShaderWater shades this automatically."},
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
     {"float","splashScale","1","Spray particle strength from 0 to 4. Zero disables spray."},
     {"bool","localFlip","0","Offline 3D particle and pressure simulation around the longest moving wake. Extra GPU time and memory."},

     {"group-line","FFT grid"},
     {"float","period","12","Largest FFT tile length in metres. Use a tile longer than the longest peak wavelength."},
     {"int","resolution","256","Grid samples per side of each cascade. Choose a power of two from 32 to 2048."},
     {"int","cascades","1","Use 1 to 4 FFT grids. Period is the largest grid length. Each additional grid covers one eighth of the previous length."},
     {"int","seed","42","Random wave phases. Keep the same seed to compare settings."}},
    {{"WaterSpectrum","spectrum"}},{},{"water"}
});

namespace {
WaterSpectrumObject waterPreset(const std::string& name) {
    WaterSpectrumObject o;
    if(name=="Pond")return o;
    if(name=="Still"){o.amplitude=0.f;return o;}
    if(name=="Lake"){
        o.salinity=0.f;o.amplitude=.035f;o.period=48.f;o.windSpeed=5.f;o.cascades=2;
        return o;
    }
    if(name!="Coastal" && name!="Ocean" && name!="Storm")
        throw std::runtime_error("Unknown water preset");
    o.spectrum="JONSWAP";
    o.period=512.f;o.cascades=4;o.choppiness=1.f;o.foamLifetime=1.5f;
    o.windSpeed=name=="Storm"?18.f:name=="Ocean"?10.f:6.f;
    o.significantHeight=name=="Storm"?4.f:name=="Ocean"?1.6f:.55f;
    return o;
}

void attachSources(nlohmann::json& settings,const std::shared_ptr<IObject>& input) {
    std::map<std::string,std::shared_ptr<WaterSourceObject>> sources;
    auto add=[&](const std::shared_ptr<IObject>& item) {
        auto src=std::dynamic_pointer_cast<WaterSourceObject>(item);
        if(!src)throw std::runtime_error("Expected WaterInteraction or a list of WaterInteraction sources");
        if(!sources.emplace(src->id,src).second)
            throw std::runtime_error("Duplicate water source ID: "+src->id);
    };
    if(auto list=std::dynamic_pointer_cast<ListObject>(input)) {
        for(const auto& item:list->arr)add(item);
    } else add(input);
    if(sources.size()>WaterSourceObject::capacity)
        throw std::runtime_error("A water surface supports up to eight wakes and impacts combined");
    if(sources.empty())return;
    auto wakes=nlohmann::json::array();
    for(const auto& [id,src]:sources) {
        auto wake=src->evaluate(settings);
        wake["sourceId"]=id;
        wakes.push_back(std::move(wake));
    }
    settings["wakes"]=std::move(wakes);
}
}

struct WaterIceObject : IObjectClone<WaterIceObject> {
    nlohmann::json settings;
};

struct WaterIce : INode {
    void apply() override {
        auto ice=std::make_shared<WaterIceObject>();
        auto& j=ice->settings;
        auto parameter=[&](const char* name,float lo,float hi) {
            const float v=get_input2<float>(name);
            if(!(v>=lo && v<=hi))throw std::runtime_error(std::string("Invalid WaterIce ")+name);
            j[name]=v;
        };
        parameter("freezeAmount",0.f,1.f);
        const auto formation=get_input2<std::string>("formation","Sheet");
        if(formation!="Sheet" && formation!="Pack")throw std::runtime_error("Unknown ice formation");
        j["pack"]=formation=="Pack";
        j["ridgeHeight"]=get_input2<float>("ridgeHeight",.18f);
        parameter("thickness",.001f,2.f);
        parameter("fractureResistance",0.f,10.f);
        parameter("refreezeTime",0.f,86400.f);
        parameter("patchSize",.25f,1000.f);
        for(auto name:{"shoreInfluence","flowInfluence","slushAmount","clarity","bubbleDensity","crackDensity","snowRetention"})
            parameter(name,0.f,1.f);
        j["seed"]=get_input2<int>("seed");
        if(has_input("freezeMask")) {
            // A coarse control map, independent of the procedural edge detail.
            // Bound both the graph cache and the device allocation per frame.
            const auto image=get_input<PrimitiveObject>("freezeMask");
            const int w=image->userData().get2<int>("w",0),h=image->userData().get2<int>("h",0);
            if(w<1 || h<1 || size_t(w)*h!=image->verts.size())
                throw std::runtime_error("WaterIce freezeMask requires an image");
            const int nx=std::min(w,128),ny=std::min(h,128);
            std::vector<unsigned char> mask(nx*ny);
            for(int j=0;j<ny;++j)for(int i=0;i<nx;++i) {
                const size_t x0=size_t(i)*w/nx,x1=size_t(i+1)*w/nx;
                const size_t y0=size_t(j)*h/ny,y1=size_t(j+1)*h/ny;
                double sum=0;
                for(size_t y=y0;y<y1;++y)for(size_t x=x0;x<x1;++x) {
                    const float v=image->verts[y*w+x][0];
                    if(!std::isfinite(v))throw std::runtime_error("Nonfinite WaterIce mask value");
                    sum+=std::clamp(v,0.f,1.f);
                }
                mask[j*nx+i]=static_cast<unsigned char>(std::round(255.*sum/((x1-x0)*(y1-y0))));
            }
            j["maskWidth"]=nx;j["maskHeight"]=ny;j["mask"]=mask;
        }
        set_output("ice",ice);
    }
};
ZENDEFNODE(WaterIce,{
    {{"float","freezeAmount","0.5","Animate from open water (0) to solid ice (1). Decrease to thaw."},
     {"enum Sheet Pack","formation","Sheet","Sheet freezes in place. Pack drifts with the water current. Use patchSize for the spacing of floes."},
     {"float","ridgeHeight","0.18","Maximum height in metres of compressed pack margins [0,2]."},
     {"float","thickness","0.15","Maximum ice thickness in metres [0.001, 2]. Only the freeboard rises above the water."},
     {"prim","freezeMask","","Optional image in surface XZ. Black keeps water open. White allows full freezing."},
     {"float","shoreInfluence","0.8","Earlier freezing in shallow or sheltered water [0,1]."},
     {"float","flowInfluence","0.85","Delay freezing in fast river channels [0,1]."},
     {"float","slushAmount","0.7","Broken slush at the moving ice front [0,1]."},
     {"float","patchSize","6","Typical ice patch size in metres [0.25,1000]."},
     {"float","clarity","0.68","Clear ice at 1, cloudy ice at 0. Thickness controls the optical path."},
     {"float","bubbleDensity","0.55","Trapped air inside the ice [0,1]."},
     {"float","crackDensity","0.55","Stress fractures in solid ice [0,1]."},
     {"float","snowRetention","1","Fraction of snow retained on solid ice [0,1]. Connect MakePrecipitation (Snow) to the water surface. Zero keeps ice bare."},
     {"float","fractureResistance","1","Resistance to WaterInteraction impacts and moving hulls [0,10]. Higher values make ice harder to break. Zero disables interaction."},
     {"float","refreezeTime","30","Seconds for broken ice to close after contact [0,86400]. Zero leaves the opening in the interaction region."},
     {"int","seed","42"}},
    {{"WaterIce","ice"}},{},{"water"}
});

struct MakeWaterSurface : INode {
    void apply() override {
        const auto center=get_input2<vec3f>("center");
        const auto size=get_input2<vec2f>("size");
        nlohmann::json settings{{"center",{center[0],center[1],center[2]}},{"size",{size[0],size[1]}}};
        if(has_input("spectrum"))get_input<WaterSpectrumObject>("spectrum")->write(settings);
        else waterPreset(get_input2<std::string>("preset","Pond")).write(settings);
        for(const char* name:{"time","depth","edgePixels","boundaryWidth"}) {
            const auto value=get_input2<float>(name);
            if(!std::isfinite(value))throw std::runtime_error(std::string("Nonfinite water parameter: ")+name);
            settings[name]=value;
        }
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
        const int limit=get_input2<int>("maxClusters");
        if(limit<0)throw std::runtime_error("Negative water cluster budget");
        settings["maxClusters"]=limit;
        if(size[0]<=0||size[1]<=0)throw std::runtime_error("Water dimensions must be positive");
        for(float value:center)if(!std::isfinite(value))throw std::runtime_error("Water center must be finite");
        for(float value:size)if(!std::isfinite(value))throw std::runtime_error("Water size must be finite");
        const auto shape=get_input2<std::string>("shape","Rectangle");
        if(shape!="Rectangle" && shape!="Ellipse" && shape!="Infinite")
            throw std::runtime_error("Water shape must be Rectangle, Ellipse or Infinite");
        settings["ellipse"]=shape=="Ellipse"?1:0;
        if(shape=="Infinite") {
            settings["infinite"]=true;
            const float radius=get_input2<float>("planetRadius",0.f);
            if(!(radius>=0.f && std::isfinite(radius)))
                throw std::runtime_error("Water planet radius must be finite and nonnegative");
            if(radius>0.f)settings["planetRadius"]=radius;
            if(get_input2<bool>("stabilizeRR",false))settings["stabilizeRR"]=true;
        }
        if(has_input("precipitation")) {
            const auto field=get_input<PrimitiveObject>("precipitation");
            const auto& data=field->userData();
            if(data.get2<std::string>("ResourceType","")!="Precipitation")
                throw std::runtime_error("Connect MakePrecipitation to the precipitation input");
            settings["precipitation"]=nlohmann::json::parse(data.get2<std::string>("precipitationSettings"));
        }
        if(has_input("terrain"))get_input<WaterTerrainObject>("terrain")->bind(settings);
        if(has_input("ice"))settings["ice"]=get_input<WaterIceObject>("ice")->settings;
        if(has_input("interactions"))attachSources(settings,get_input("interactions"));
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
     {"enum Rectangle Ellipse Infinite","shape","Rectangle","Infinite uses a flat or spherical ocean. Detail follows the camera and size controls UV scale."},
     {"vec3f","center","0,0,0"},
     {"vec2f","size","10,10","Surface dimensions in metres. Infinite water uses these for UV scale."},
     {"float","planetRadius","0","Infinite ocean radius in metres. 0 keeps a flat horizon. Use 6371000 for Earth. The surface touches center with local +Y up."},
     {"float","depth","1","Water depth in metres for wave dispersion."},
     {"float","boundaryWidth","0.1","Fade displacement near the edge of a finite surface over this many metres."},

     {"group-line","Environment"},
     {"enum Still Pond Lake Coastal Ocean Storm","preset","Pond","Wave preset when spectrum is disconnected. Select shape and water depth separately."},
     {"WaterSpectrum","spectrum","","Optional WaterSpectrum overrides the preset."},
     {"WaterTerrain","terrain","","Optional lake, river or depth map. Lakes and rivers define the footprint."},
     {"WaterIce","ice","","Optional WaterIce controls freezing and thawing."},
     {"object","interactions","","WaterInteraction source or MakeList of up to eight unique sources."},
     {"prim","precipitation","","Optional shared MakePrecipitation field. Rain also generates surface impacts."},
     {"group-line","Animation"},
     {"bool","animate","0","Add timeline time to the time offset."},
     {"float","time","0","Simulation time in seconds, or a time offset during playback."},
     {"float","loopDuration","0","Loop length in seconds. Zero uses continuous wave motion."},

     {"group-line","Rendering"},
     {"float","edgePixels","2","Target tessellation edge length in pixels. Smaller values request finer geometry."},
     {"int","maxClusters","8192","Maximum geometry clusters per surface. The renderer can coarsen tessellation to fit."},
     {"bool","stabilizeRR","0","Experimental. Reduce brightness seams on infinite water during camera movement at native DLSS-RR resolution."}},
    {{"prim","surface"}},{},{"water"},
});
}
