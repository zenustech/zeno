#include <zeno/zeno.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/NumericObject.h>
#include <zeno/types/UserData.h>
#include <zeno/extra/MegaGeometryAsset.h>
#include <zeno/extra/GlobalState.h>
#include <zeno/extra/assetDir.h>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <array>
#include <tinygltf/json.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace zeno {
struct MegaGeometryAsset : INode {
    void apply() override {
        const auto source=get_input2<std::string>("source",get_input2<std::string>("manifest",""));
        const auto sourcePath=std::filesystem::u8path(source);
        auto representation=get_input2<std::string>("representation","Automatic");
        if(representation!="Automatic"&&representation!="Triangles"&&representation!="Subdivision")throw std::runtime_error("Invalid Mega Geometry representation");
        float sourceFrameRate=24.f;
        bool surface=sourcePath.extension()==".obj" || sourcePath.extension()==".bin";
        if(sourcePath.extension()==".json") {
            std::ifstream file(sourcePath);nlohmann::json json;if(file){file>>json;surface=json.contains("models") && json.contains("graph");if(surface)sourceFrameRate=json.value("settings",nlohmann::json::object()).value("frame rate",24.f);}
        }
        if(surface) {
            // Legacy names remain readable in saved graphs.
            double frame=get_input2<float>("frame",get_input2<float>("frameOffset",0.f));
            const float requestedRate=get_input2<float>("frameRate",get_input2<float>("sourceFps",0.f));
            std::string playback="Loop";
            if(has_input("loop"))playback=get_input2<bool>("loop")?"Loop":"Hold";
            else if(has_input("playback")) {
                // A migrated graph may still drive playback from its old bool socket.
                playback=std::dynamic_pointer_cast<NumericObject>(get_input("playback"))?
                    (get_input2<bool>("playback")?"Loop":"Hold"):get_input2<std::string>("playback");
            }
            if(playback!="Hold"&&playback!="Loop"&&playback!="PingPong")
                throw std::runtime_error("Mega Geometry playback must be Hold, Loop or PingPong");
            const float rate=requestedRate==0.f?sourceFrameRate:requestedRate,edge=get_input2<float>("edgePixels",2.f);
            const int budget=get_input2<int>("geometryBudgetMiB",1024);
            if(!std::isfinite(frame)||!std::isfinite(rate)||rate<=0||!std::isfinite(edge)||edge<=0||budget<64)
                throw std::runtime_error("Invalid Mega Geometry surface animation, tessellation or memory budget");
            if(get_input2<bool>("animate",true)) {
                const auto* state=getGlobalState();frame+=(double(state->frameid)*state->frame_time+state->frame_time_elapsed)*rate;
            }
            auto ref=std::make_shared<PrimitiveObject>();auto& ud=ref->userData();
            nlohmann::json settings{{"source",std::filesystem::absolute(sourcePath).u8string()},
                {"frame",frame},{"edgePixels",edge},{"budgetMiB",budget},
                {"subdivision",representation!="Triangles"},{"sourceMaterials",get_input2<bool>("loadMaterials",true)},
                {"playback",playback}};
            ud.set2("ResourceType",std::string("MegaGeometrySurface"));ud.set2("ObjectName",get_input2<std::string>("objectName"));
            ud.set2("megaSurfaceSettings",settings.dump());set_output("asset",std::move(ref));return;
        }
        const auto jobs=get_input2<int>("bakeJobs",2),bakeRevision=get_input2<int>("bakeRevision",0);
        if(jobs<1 || jobs>64 || bakeRevision<0)throw std::runtime_error("Invalid Mega Geometry bake job count or revision");
        auto baker=std::filesystem::u8path(getExecutableDir())/"zeno_cluster_bake";
#ifdef _WIN32
        baker+=".exe";
#endif
        const auto path=prepareMegaGeometryAsset(std::filesystem::u8path(source),
            std::filesystem::u8path(get_input2<std::string>("cacheDirectory","")),baker,unsigned(jobs),unsigned(bakeRevision));
        std::ifstream stream(path,std::ios::binary);
        if(!stream) throw std::runtime_error("Cannot open Mega Geometry asset manifest: "+path.u8string());
        nlohmann::json meta;stream>>meta;
        if(meta.value("schema","")!="zeno.rtxmg.asset" || meta.value("version",0)!=1 || !meta.value("gray",false))
            throw std::runtime_error("MegaGeometryAsset requires a version-1 cluster bake");
        const int geometry=get_input2<int>("geometryBudgetMiB"),clas=get_input2<int>("clasBudgetMiB"),loads=get_input2<int>("loadsPerFrame");
        const float error=get_input2<float>("lodPixelError");
        if(geometry<=0||clas<=0||loads<=0||!std::isfinite(error)||error<=0)
            throw std::runtime_error("Prebaked asset requires positive streaming budgets, loads and LOD error");
        auto ref=std::make_shared<PrimitiveObject>(); // Descriptor only: no geometry arrays.
        auto& ud=ref->userData();
        ud.set2("ResourceType",std::string("ClusterAsset"));
        ud.set2("ObjectName",get_input2<std::string>("objectName"));
        ud.set2("clusterManifest",path.u8string());
        uint64_t revision=14695981039346656037ull;
        for(unsigned char byte:meta.dump()){revision^=byte;revision*=1099511628211ull;}
        ud.set2("clusterRevision",std::to_string(revision));
        ud.set2("clusterGeometryMiB",geometry);ud.set2("clusterClasMiB",clas);
        ud.set2("clusterLodError",error);ud.set2("clusterLoadsPerFrame",loads);
        const bool materials=get_input2<bool>("loadMaterials",false);
        const int textureMiB=get_input2<int>("textureBudgetMiB",2048),hostMiB=get_input2<int>("textureHostMiB",256);
        if(materials && (textureMiB<64||hostMiB<32))throw std::runtime_error("CLAS material streaming needs at least 64 MiB texture and 32 MiB host budgets");
        ud.set2("clusterMaterials",materials);ud.set2("clusterTextureMiB",textureMiB);ud.set2("clusterTextureHostMiB",hostMiB);
        set_output("asset",std::move(ref));
    }
};
ZENDEFNODE(MegaGeometryAsset, {
    {{"group-line","Asset"},{"readpath","source",""},{"string","objectName","MegaGeometry"},
     {"enum Automatic Triangles Subdivision","representation","Automatic"},
     {"group-line","Animation"},
     {"bool","animate","1","Advance the source clip with the Zeno timeline. Disable to select a fixed source frame."},
     {"float","frameOffset","0","Source frames added to timeline playback; with animate off, selects the source frame directly. Zero is the first file in the sequence."},
     {"float","sourceFps","0","Source clip frames per second, independent of timeline FPS. Zero uses the scene file rate, or 24 for a raw sequence."},
     {"enum Hold Loop PingPong","playback","Loop","Hold stops at the clip ends. Loop wraps last to first. PingPong runs forward then backward without an end-to-start jump."},
     {"group-line","Subdivision"},{"float","edgePixels","2"},
     {"group-line","Streaming"},
     {"int","geometryBudgetMiB","2048"},{"int","clasBudgetMiB","2048"},
     {"float","lodPixelError","2"},{"int","loadsPerFrame","32"},
     {"group-line","Baking"},{"writepath","cacheDirectory",""},{"int","bakeJobs","2"},{"int","bakeRevision","0"},
     {"group-line","Materials"},
     {"bool","loadMaterials","1"},{"int","textureBudgetMiB","2048"},{"int","textureHostMiB","256"}},
    {"asset"},{},{"read"},
});
struct MegaGeometryInstances : INode {
    void apply() override {
        auto input=get_input<PrimitiveObject>("asset");
        if(input->userData().get2<std::string>("ResourceType","")!="MegaGeometrySurface")
            throw std::runtime_error("MegaGeometryInstances requires a structured Mega Geometry asset");
        auto points=get_input<PrimitiveObject>("points");
        if(points->verts.size()==0||points->verts.size()>10000)
            throw std::runtime_error("MegaGeometryInstances requires between 1 and 10000 points");
        const auto offsetName=get_input2<std::string>("frameOffsetAttribute","frameOffset");
        const auto rotationName=get_input2<std::string>("eulerAttribute","eulerXYZ");
        const auto scaleName=get_input2<std::string>("scaleAttribute","scale");
        auto settings=nlohmann::json::parse(input->userData().get2<std::string>("megaSurfaceSettings"));
        if(settings.contains("instances"))
            throw std::runtime_error("Nested MegaGeometryInstances is not supported; combine the point layouts first");
        auto instances=nlohmann::json::array();
        for(size_t i=0;i<points->verts.size();++i) {
            float offset=0;vec3f euler(0),scale(1);
            if(!offsetName.empty()&&points->verts.has_attr(offsetName)) {
                if(points->verts.attr_is<float>(offsetName))offset=points->verts.attr<float>(offsetName)[i];
                else if(points->verts.attr_is<int>(offsetName))offset=float(points->verts.attr<int>(offsetName)[i]);
                else throw std::runtime_error("Instance frame offset attribute must be float or int");
            }
            if(!rotationName.empty()&&points->verts.has_attr(rotationName))euler=points->verts.attr<vec3f>(rotationName)[i];
            if(!scaleName.empty()&&points->verts.has_attr(scaleName)) {
                if(points->verts.attr_is<float>(scaleName))scale=vec3f(points->verts.attr<float>(scaleName)[i]);
                else scale=points->verts.attr<vec3f>(scaleName)[i];
            }
            if(!std::isfinite(offset)||scale[0]==0||scale[1]==0||scale[2]==0)
                throw std::runtime_error("Invalid Mega Geometry instance offset or scale");
            const auto& p=points->verts[i];
            const auto r=glm::radians(glm::vec3(euler[0],euler[1],euler[2]));
            const auto m=glm::translate(glm::mat4(1),glm::vec3(p[0],p[1],p[2]))*
                glm::eulerAngleXYZ(r.x,r.y,r.z)*glm::scale(glm::mat4(1),glm::vec3(scale[0],scale[1],scale[2]));
            std::array<float,12> transform{};
            for(unsigned row=0;row<3;++row)for(unsigned col=0;col<4;++col) {
                transform[row*4+col]=m[col][row];
                if(!std::isfinite(m[col][row]))throw std::runtime_error("Nonfinite Mega Geometry instance transform");
            }
            instances.push_back({{"transform",transform},{"frameOffset",offset}});
        }
        settings["instances"]=std::move(instances);
        auto output=std::dynamic_pointer_cast<PrimitiveObject>(input->clone());
        output->userData().set2("megaSurfaceSettings",settings.dump());
        set_output("asset",std::move(output));
    }
};
ZENDEFNODE(MegaGeometryInstances, {
    {{"PrimitiveObject","asset"},{"PrimitiveObject","points"},
     {"string","frameOffsetAttribute","frameOffset","Optional per-point source frame offset (float or int). Missing means all copies share the same pose."},
     {"string","eulerAttribute","eulerXYZ","Optional per-point XYZ Euler rotation in degrees (vec3f)."},
     {"string","scaleAttribute","scale","Optional per-point scale (float or vec3f)."}},
    {"asset"},{},{"primitive"},
    "Instance a structured Mega Geometry asset on points. Copies share source geometry, topology and textures; each source frame offset selects an independent pose.",
});
// Compatibility for external saved graphs. Authored scenes use the new node.
struct LoadPrebakedAsset : MegaGeometryAsset {};
ZENDEFNODE(LoadPrebakedAsset, {
    {{"readpath","manifest",""},{"string","objectName","ZorahGray"},
     {"int","geometryBudgetMiB","2048"},{"int","clasBudgetMiB","2048"},
     {"float","lodPixelError","2"},{"int","loadsPerFrame","32"},
     {"bool","loadMaterials","0"},{"int","textureBudgetMiB","2048"},{"int","textureHostMiB","256"}},
    {"asset"},{},{"read"},
});
}
