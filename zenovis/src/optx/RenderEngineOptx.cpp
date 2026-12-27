#include <cstdio>
#include <tuple>
#include <unordered_map>
#ifdef _WIN32
#include <vcruntime_string.h>
#endif
#include <vector_types.h>
#ifdef ZENO_ENABLE_OPTIX

#include "Scene.h"
#include "MeshLightUtils.h"
#include <tsl/ordered_map.h>
#include "xinxinoptixapi.h"
#include "zeno/utils/vec.h"
#include <limits>
#include <memory>
#include <tbb/mutex.h>
#include "../../xinxinoptix/xinxinoptixapi.h"
#include "../../xinxinoptix/SDK/sutil/sutil.h"
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/PreparedFrame.h>
#include <zeno/types/ListObject.h>
#include <zeno/types/UserData.h>
#include <zenovis/DrawOptions.h>
#include <zeno/types/MaterialObject.h>
#include <zeno/types/TextureObject.h>
#include <zeno/types/CameraObject.h>
#include <zeno/types/MatrixObject.h>
#include <zenovis/ObjectsManager.h>
#include <zeno/utils/UserData.h>
#include <zeno/extra/TempNode.h>
#include <zeno/funcs/ObjectCodec.h>
#include <zeno/utils/fileio.h>
#include <zenovis/Scene.h>
#include <zenovis/Camera.h>
#include <zenovis/RenderEngine.h>
#include <zenovis/SceneEditorMetadata.h>
#include <zenovis/bate/GraphicsManager.h>
#include <zenovis/bate/IGraphic.h>
#include <zenovis/opengl/scope.h>
#include <zenovis/opengl/vao.h>
#include <zeno/types/UserData.h>
#include "zeno/core/Session.h"
#include <variant>
#include "../../xinxinoptix/optiXStuff.h"
#include <zeno/types/PrimitiveTools.h>
#include <zeno/types/StringObject.h>
#include <zeno/types/AttrVector.h>
#include <zeno/types/AlternativeAttribute.h>
#include <zeno/types/PrimitiveUV.h>
#include <tinygltf/json.hpp>

#include <map>
#include <string>
#include <string_view>
#include <random>
#include <cstdlib>

#include <curve/Hair.h>
#include <curve/optixCurve.h>

#include "ShaderBuffer.h"
#include <zeno/extra/ShaderNode.h>
#include <zeno/funcs/ObjectCodec.h>
static bool recordedSimpleRender = false;
namespace zenovis::optx {

float norm_infvec2(zeno::vec3f &p1,  zeno::vec3f &p2)
{
    return std::max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]) );
}
struct topoinfo{
    std::vector<std::vector<zeno::vec2i>> idx_mapping;
    std::vector<zeno::vec3i> idxBuffer;
    std::vector<std::vector<zeno::vec3f>> vert_uv;
    int count;
};
std::map<std::string, topoinfo> topoMap;
static CppTimer timer, localTimer;
static void cleanMesh(zeno::PrimitiveObject* prim,
               std::vector<zeno::vec3f> &verts,
               std::vector<zeno::vec3f> &nrm,
               std::vector<zeno::vec3f> &clr,
               std::vector<zeno::vec3f> &tang,
               std::vector<zeno::vec3f> &uv,
               std::vector<zeno::vec3i> &idxBuffer,
               std::vector<unsigned> *originalPoints)
{
    const bool has_clr = prim->has_attr("clr");
    float tol = 1e-5;
  //first pass, scan the prim to see if verts require duplication
  std::vector<std::vector<zeno::vec3f>> vert_uv;
  std::vector<std::vector<zeno::vec2i>> idx_mapping;
  vert_uv.resize(prim->verts.size());
  idx_mapping.resize(prim->verts.size());
  auto prim_name = prim->userData().get2<std::string>("ObjectName");
  bool topo_exist = topoMap.find(prim_name)!=topoMap.end();
  int count = 0;
  if(prim->userData().get2<std::string>("subChangeType","") == "ShapeChange" && topo_exist)
  {
      idx_mapping = topoMap[prim_name].idx_mapping;
      count = topoMap[prim_name].count;
      vert_uv = topoMap[prim_name].vert_uv;
  } else
  {

      for (int i = 0; i < prim->tris.size(); i++) {
          //so far, all value has already averaged on verts, except uv
          zeno::vec3i idx = prim->tris[i];
          for (int j = 0; j < 3; j++) {
              std::string uv_name;
              uv_name = "uv" + std::to_string(j);
              auto vid = idx[j];
              if (vert_uv[vid].size() == 0) {
                  vert_uv[vid].push_back(prim->tris.attr<zeno::vec3f>(uv_name)[i]);
                  //idx_mapping[vid].push_back(zeno::vec2i(vid,count));
                  //count++;
              } else {
                  zeno::vec3f uv = prim->tris.attr<zeno::vec3f>(uv_name)[i];
                  bool have = false;
                  for (int k = 0; k < vert_uv[vid].size(); k++) {
                      auto &tester = vert_uv[vid][k];
                      if (norm_infvec2(tester, uv) < tol) {
                          have = true;
                      }
                  }
                  if (have == false) {
                      //need a push_back
                      vert_uv[vid].push_back(prim->tris.attr<zeno::vec3f>(uv_name)[i]);
                      //idx_mapping[vid].push_back(zeno::vec2i(vid,count));
                      //count++;
                  }
              }
          }
      }
      count = 0;
      for (int i = 0; i < vert_uv.size(); i++) {
          for (int j = 0; j < vert_uv[i].size(); j++) {
              idx_mapping[i].push_back(zeno::vec2i(i, count));
              count++;
          }
      }
      topoMap[prim_name].idx_mapping = idx_mapping;
      topoMap[prim_name].count = count;
      topoMap[prim_name].vert_uv = vert_uv;
  }
  //first pass done

  // [old_idx, new_idx ] = idx_mapping[vid][k] tells index mapping of old and new vert

  //run a pass to assemble new data
  verts.reserve(count);
  nrm.reserve(count);
    if (has_clr) {
        clr.reserve(count);
    }
  uv.reserve(count);
  tang.reserve(count);
  for(int i=0;i<vert_uv.size();i++)
  {
    for(int j=0;j<vert_uv[i].size();j++)
    {
      auto vid = idx_mapping[i][j][0];
      auto uvt = vert_uv[i][j];
      auto v  = prim->verts[vid];
      auto n  = prim->verts.attr<zeno::vec3f>("nrm")[vid];
      auto t  = prim->verts.attr<zeno::vec3f>("atang")[vid];
      if (originalPoints) originalPoints->push_back(vid);
      verts.push_back(v);
      nrm.push_back(n);
        if (has_clr) {
            auto c  = prim->verts.attr<zeno::vec3f>("clr")[vid];
            clr.push_back(c);
        }
      tang.push_back(t);
      uv.push_back(uvt);
    }
  }

  if(prim->userData().get2<std::string>("subChangeType","") == "ShapeChange" && topo_exist)
  {
      idxBuffer = topoMap[prim_name].idxBuffer;
  }
  else
  {
      idxBuffer.resize(prim->tris.size());
      //third pass: assemble new idx map
      for (int i = 0; i < prim->tris.size(); i++) {
          zeno::vec3i idx = prim->tris[i];
          for (int j = 0; j < 3; j++) {

              auto old_vid = idx[j];
              if (idx_mapping[old_vid].size() == 1) {
                  idxBuffer[i][j] = idx_mapping[old_vid][0][1];
              } else {
                  std::string uv_name = "uv" + std::to_string(j);
                  auto &tuv = prim->tris.attr<zeno::vec3f>(uv_name)[i];
                  for (int k = 0; k < vert_uv[old_vid].size(); k++) {
                      auto &vuv = vert_uv[old_vid][k];
                      if (norm_infvec2(tuv, vuv) < tol) {
                          idxBuffer[i][j] = idx_mapping[old_vid][k][1];
                      }
                  }
              }//end ifelse
          }//end for 3 idx
      }//end for tri size
      topoMap[prim_name].idxBuffer = idxBuffer;
  }
}
struct GraphicsManager {
    Scene *scene;
    bool cameraHasSampleOverride=false;

        struct DetMaterial {
            std::vector<std::shared_ptr<zeno::Texture2DObject>> tex2Ds;
            std::vector<std::shared_ptr<zeno::TextureObjectVDB>> tex3Ds;
            std::string common;
            std::string shader;
            std::string extensions;
            std::string mtlidkey;
            std::string parameters;

            int stamp_base = 0;
            bool dirty = true;

            // Older frame caches embedded the AOV color and stored switches as
            // floats. Convert those fragments once, before compiling the callable.
            void upgradeCachedSurface() {
                const auto mask = shader.rfind("vec3 mask_value = vec3(");
                if (mask == std::string::npos) return;
                const auto endMask = shader.find(");", mask);
                if (endMask == std::string::npos) return;
                float r, g, b;
                if (std::sscanf(shader.c_str() + mask, "vec3 mask_value = vec3(%f, %f, %f);",
                                &r, &g, &b) != 3) return;
                if (r || g || b) {
                    auto j = parameters.empty() ? Json::object() : Json::parse(parameters);
                    j["maskRGB"] = {std::lround(255*r), std::lround(255*g), std::lround(255*b)};
                    parameters = j.dump();
                }
                const auto after = shader.find_first_not_of("\r\n", endMask + 2);
                shader.erase(mask, after == std::string::npos ? after : after - mask);
                for (const std::string name : {"scatterStep", "flatness", "shadowReceiver", "thin",
                                               "doubleSide", "emissionOnly", "isHair"}) {
                    const auto start = shader.find("float mat_" + name + " = ");
                    if (start == std::string::npos) continue;
                    const auto end = shader.find(';', start);
                    if (end == std::string::npos) continue;
                    shader.insert(end, name == "shadowReceiver" ? " > 0.0" : " > 0.5");
                    // Deduce bool from the comparison. Only newly generated
                    // "bool mat_" outputs use the editable parameter layout.
                    shader.replace(start, 5, "auto");
                }
            }
        };

        struct DetPrimitive {
            std::shared_ptr<zeno::PrimitiveObject> primSp;
        };

    struct ZxxGraphic : zeno::disable_copy {
        void computeVertexTangent(zeno::PrimitiveObject *prim)
        {
            auto &atang = prim->add_attr<zeno::vec3f>("atang");
            auto &tang = prim->tris.attr<zeno::vec3f>("tang");
            atang.assign(atang.size(), zeno::vec3f(0));
            const auto &pos = prim->attr<zeno::vec3f>("pos");
            for(size_t i=0;i<prim->tris.size();++i)
            {

                auto vidx = prim->tris[i];
                zeno::vec3f v0 = pos[vidx[0]];
                zeno::vec3f v1 = pos[vidx[1]];
                zeno::vec3f v2 = pos[vidx[2]];
                auto e1 = v1-v0, e2=v2-v0;
                float area = zeno::length(zeno::cross(e1, e2)) * 0.5;
                atang[vidx[0]] += area * tang[i];
                atang[vidx[1]] += area * tang[i];
                atang[vidx[2]] += area * tang[i];
            }
#pragma omp parallel for
            for(auto i=0;i<atang.size();i++)
            {
                atang[i] = atang[i]/(length(atang[i])+1e-6);

            }
        }
        void computeTrianglesTangent(zeno::PrimitiveObject *prim)
        {
            const auto &tris = prim->tris;
            const auto &pos = prim->attr<zeno::vec3f>("pos");
            auto const &nrm = prim->add_attr<zeno::vec3f>("nrm");
            auto &tang = prim->tris.add_attr<zeno::vec3f>("tang");
            bool has_uv = tris.has_attr("uv0")&&tris.has_attr("uv1")&&tris.has_attr("uv2");
            //printf("!!has_uv = %d\n", has_uv);
            if(has_uv) {
                const auto &uv0data = tris.attr<zeno::vec3f>("uv0");
                const auto &uv1data = tris.attr<zeno::vec3f>("uv1");
                const auto &uv2data = tris.attr<zeno::vec3f>("uv2");
#pragma omp parallel for
                for (auto i = 0; i < prim->tris.size(); ++i) {
                    const auto &pos0 = pos[tris[i][0]];
                    const auto &pos1 = pos[tris[i][1]];
                    const auto &pos2 = pos[tris[i][2]];
                    zeno::vec3f uv0;
                    zeno::vec3f uv1;
                    zeno::vec3f uv2;

                    uv0 = uv0data[i];
                    uv1 = uv1data[i];
                    uv2 = uv2data[i];

                    auto edge0 = pos1 - pos0;
                    auto edge1 = pos2 - pos0;
                    auto deltaUV0 = uv1 - uv0;
                    auto deltaUV1 = uv2 - uv0;

                    auto f = 1.0f / (deltaUV0[0] * deltaUV1[1] - deltaUV1[0] * deltaUV0[1] + 1e-5);

                    zeno::vec3f tangent;
                    tangent[0] = f * (deltaUV1[1] * edge0[0] - deltaUV0[1] * edge1[0]);
                    tangent[1] = f * (deltaUV1[1] * edge0[1] - deltaUV0[1] * edge1[1]);
                    tangent[2] = f * (deltaUV1[1] * edge0[2] - deltaUV0[1] * edge1[2]);
                    //printf("tangent:%f %f %f\n", tangent[0], tangent[1], tangent[2]);
                    //zeno::log_info("tangent {} {} {}",tangent[0], tangent[1], tangent[2]);
                    auto tanlen = zeno::length(tangent);
                    tangent *(1.f / (tanlen + 1e-8));
                    /*if (std::abs(tanlen) < 1e-8) {//fix by BATE
                        zeno::vec3f n = nrm[tris[i][0]], unused;
                        zeno::pixarONB(n, tang[i], unused);//TODO calc this in shader?
                    } else {
                        tang[i] = tangent * (1.f / tanlen);
                    }*/
                    tang[i] = tangent;
                }
            } else {
                const auto &uvarray = prim->attr<zeno::vec3f>("uv");
#pragma omp parallel for
                for (auto i = 0; i < prim->tris.size(); ++i) {
                    const auto &pos0 = pos[tris[i][0]];
                    const auto &pos1 = pos[tris[i][1]];
                    const auto &pos2 = pos[tris[i][2]];
                    zeno::vec3f uv0;
                    zeno::vec3f uv1;
                    zeno::vec3f uv2;

                    uv0 = uvarray[tris[i][0]];
                    uv1 = uvarray[tris[i][1]];
                    uv2 = uvarray[tris[i][2]];

                    auto edge0 = pos1 - pos0;
                    auto edge1 = pos2 - pos0;
                    auto deltaUV0 = uv1 - uv0;
                    auto deltaUV1 = uv2 - uv0;

                    auto f = 1.0f / (deltaUV0[0] * deltaUV1[1] - deltaUV1[0] * deltaUV0[1] + 1e-5);

                    zeno::vec3f tangent;
                    tangent[0] = f * (deltaUV1[1] * edge0[0] - deltaUV0[1] * edge1[0]);
                    tangent[1] = f * (deltaUV1[1] * edge0[1] - deltaUV0[1] * edge1[1]);
                    tangent[2] = f * (deltaUV1[1] * edge0[2] - deltaUV0[1] * edge1[2]);
                    //printf("tangent:%f %f %f\n", tangent[0], tangent[1], tangent[2]);
                    //zeno::log_info("tangent {} {} {}",tangent[0], tangent[1], tangent[2]);
                    auto tanlen = zeno::length(tangent);
                    tangent *(1.f / (tanlen + 1e-8));
                    /*if (std::abs(tanlen) < 1e-8) {//fix by BATE
                        zeno::vec3f n = nrm[tris[i][0]], unused;
                        zeno::pixarONB(n, tang[i], unused);//TODO calc this in shader?
                        } else {
                        tang[i] = tangent * (1.f / tanlen);
                        }*/
                    tang[i] = tangent;
                }
            }
        }
        std::string key;
        bool affectsShaders = false;

        std::variant<DetPrimitive, DetMaterial> det;

        explicit ZxxGraphic(std::string key_, zeno::IObject *obj)
        : key(std::move(key_))
        {
            affectsShaders = dynamic_cast<zeno::PrimitiveObject*>(obj) || dynamic_cast<zeno::MaterialObject*>(obj);
            const auto stamp_work = [](const zeno::UserData& ud) {

                auto stamp_base = ud.get2<int>("stamp-base", 0);
                auto stamp_change = ud.get2<std::string>("stamp-change", "TotalChange");
                std::transform(stamp_change.begin(), stamp_change.end(), stamp_change.begin(), ::tolower);

                return std::tuple{stamp_base, stamp_change};
            };

            if (auto const *prim_in0 = dynamic_cast<zeno::PrimitiveObject *>(obj))
            {
                if(prim_in0->userData().get2<std::string>("ResourceType","")=="MegaGeometrySurface") {
                    const auto& ud=prim_in0->userData();auto material=ud.get2<std::string>("mtlid","");
                    if(material.empty())material=ud.get2<std::string>("Material_0","");
                    const auto settings=Json::parse(ud.get2<std::string>("megaSurfaceSettings"));
                    std::shared_ptr<zeno::mega::SnowSource> snow;
                    std::shared_ptr<zeno::mega::SnowContacts> contacts;
                    if(settings.contains("snow")) {
                        const auto& field=settings.at("snow");
                        const float melt=field.value("melt",0.f);
                        if(!(melt>=0.f && std::isfinite(melt)))throw std::runtime_error("Invalid snow melt");
                        if(melt>0.f || field.contains("contacts")) {
                            contacts=std::make_shared<zeno::mega::SnowContacts>();
                            contacts->melt=melt;
                            contacts->refill=field.value("refill",0u);
                        }
                        if(field.contains("contacts")) {
                            const auto& sweeps=field.at("contacts");
                            if(contacts->refill && field.at("pressed").size()!=sweeps.size())
                                throw std::runtime_error("Invalid snow contact times");
                            for(size_t k=0;k<sweeps.size();++k) {
                                const auto& item=sweeps.at(k);
                                // Legacy graph caches hold analytic 12-value sweeps.
                                if(item.size()!=12 && item.size()!=14)
                                    throw std::runtime_error("Invalid snow contact");
                                zeno::snow::Sweep span{};
                                for(size_t i=0;i<item.size();++i)span[i]=item.at(i).get<float>();
                                if(!(span[12]>=0 && span[12]<=contacts->profiles.size()+1 &&
                                     span[12]==std::floor(span[12]) && std::isfinite(span[13])))
                                    throw std::runtime_error("Invalid snow profile index or roll");
                                if(span[12]>contacts->profiles.size()) {
                                    const auto key="snowProfile"+std::to_string(contacts->profiles.size());
                                    contacts->profiles.push_back(zeno::snow::Profile::decode(ud.get2<std::string>(key)));
                                }
                                zeno::snow::appendSweep(contacts->spans,span);
                                if(contacts->refill) {
                                    const unsigned stamp=field.at("pressed").at(k).get<unsigned>();
                                    if(stamp>contacts->refill || stamp>std::numeric_limits<unsigned>::max()-65536u)
                                        throw std::runtime_error("Invalid snow contact time");
                                    contacts->pressed.resize(contacts->spans.size(),stamp);
                                    contacts->pressed.back()=stamp;
                                }
                            }
                        }
                        snow=std::make_shared<zeno::mega::SnowSource>();
                        snow->wind=field.at("wind").get<std::array<float,2>>();
                        snow->seed=unsigned(field.at("seed").get<int>());
                        snow->depthScale=field.at("depthScale");
                        if(contacts)contacts->retireBuried(snow->depthScale);
                        snow->coatReceiver=field.value("coatReceiver",false);
                        snow->terrainMaterial=ud.get2<std::string>("terrainMaterial","");
                        snow->positions.reserve(prim_in0->size());
                        snow->triangles.reserve(prim_in0->tris.size());
                        for(const auto& v:prim_in0->verts)snow->positions.push_back({v[0],v[1],v[2]});
                        for(const auto& f:prim_in0->tris)snow->triangles.push_back({f[0],f[1],f[2]});
                        if(snow->terrain()) {
                            const auto& tris=prim_in0->tris;
                            if(tris.has_attr("uv0") && tris.has_attr("uv1") && tris.has_attr("uv2")) {
                                snow->cornerUVs.resize(3*tris.size());
                                for(int k=0;k<3;++k) {
                                    const auto& uv=tris.attr<zeno::vec3f>("uv"+std::to_string(k));
                                    for(size_t j=0;j<tris.size();++j)snow->cornerUVs[3*j+k]={uv[j][0],uv[j][1]};
                                }
                            } else if(prim_in0->has_attr("uv")) {
                                const auto& uv=prim_in0->attr<zeno::vec3f>("uv");
                                for(const auto& tri:snow->triangles)for(int v:tri) {
                                    const auto& t=uv.at(v);
                                    snow->cornerUVs.push_back({t[0],t[1]});
                                }
                            }
                        }
                    }
                    defaultScene.preloadMegaSurface(key,settings,material,ud.get2<std::string>("ObjectName",key),
                                                    std::move(snow),std::move(contacts));return;
                }
                if(prim_in0->userData().get2<std::string>("ResourceType","")=="Precipitation") {
                    defaultScene.preloadPrecipitation(key,Json::parse(prim_in0->userData().get2<std::string>("precipitationSettings")));
                    return;
                }
                if(prim_in0->userData().get2<std::string>("ResourceType","")=="WaterSurface") {
                    const auto& ud=prim_in0->userData();
                    auto material=ud.get2<std::string>("mtlid","");
                    if(material.empty())material=ud.get2<std::string>("Material_0","");
                    defaultScene.preloadWater(key,Json::parse(ud.get2<std::string>("waterSettings")),material,ud.get2<std::string>("ObjectName",key));
                    return;
                }
                if(prim_in0->userData().get2<std::string>("ResourceType","")=="ClusterAsset") {
                    const auto& ud=prim_in0->userData();
                    zeno::cluster::RuntimeSettings settings;
                    settings.geometryBytes=uint64_t(ud.get2<int>("clusterGeometryMiB",2048))<<20;
                    settings.clasBytes=uint64_t(ud.get2<int>("clusterClasMiB",2048))<<20;
                    settings.pixelError=ud.get2<float>("clusterLodError",2.f);
                    settings.loadsPerFrame=ud.get2<int>("clusterLoadsPerFrame",32);
                    settings.materials=ud.get2<bool>("clusterMaterials",false);
                    settings.textureMiB=uint32_t(ud.get2<int>("clusterTextureMiB",2048));
                    settings.hostTextureMiB=uint32_t(ud.get2<int>("clusterTextureHostMiB",256));
                    defaultScene.preloadClusterAsset(key,ud.get2<std::string>("clusterManifest"),
                                                    ud.get2<std::string>("clusterRevision",""),settings,ud.get2<std::string>("ObjectName",key));
                    return;
                }
                if(prim_in0->userData().has("movingSnow")) {
                    const auto& ud=prim_in0->userData();
                    defaultScene.setMovingSnow(ud.get2<std::string>("ObjectName",key),ud.get2<int>("movingSnow"));
                    if(std::get<1>(stamp_work(ud))=="unchanged")return;
                }
                // vvv deepcopy to cihou following inplace ops vvv
                auto prim_in_lslislSp = std::make_shared<zeno::PrimitiveObject>(*prim_in0);
                // ^^^ Don't wuhui, I mean: Literial Synthetic Lazy internal static Local Shared Pointer
                auto prim_in = prim_in_lslislSp.get();

                const auto [stamp_base, stamp_change] = stamp_work(prim_in_lslislSp->userData());
                if (stamp_change == "unchanged") { return; }

                if (prim_in0->userData().get2<std::string>("ObjectName", "").size()) {
                    auto obj_name = prim_in0->userData().get2<std::string>("ObjectName");
                    auto &ud = prim_in0->userData();
                    if (ud.has<zeno::vec3f>("_bboxMin") && ud.has<zeno::vec3f>("_bboxMax")) {
                        defaultScene.mesh_bbox[obj_name] = {
                                zeno::bit_cast<glm::vec3>(ud.get2<zeno::vec3f>("_bboxMin")),
                                zeno::bit_cast<glm::vec3>(ud.get2<zeno::vec3f>("_bboxMax")),
                        };
                    }
                }
                if ( prim_in->userData().has("ShaderAttributes") ) {
                    auto attritbutes  = prim_in->userData().get2<std::string>("ShaderAttributes");

                    using VarType = zeno::AttrVector<zeno::vec3f>::AttrVectorVariant;

                    auto json = nlohmann::json::parse(attritbutes);

                    for (auto& [attrName, bufferName] : json.items()) {
                        //for (auto& kname : keys) {
                        auto& val = prim_in->verts.attrs[attrName];
                        
                        std::visit([&, &bufferName=bufferName](auto&& arg) {
                            using T = std::decay_t<decltype(arg)>;

                            constexpr auto vsize = std::variant_size_v<VarType>;

                            zeno::static_for<0, vsize>([&, &bufferName=bufferName] (auto i) {
                                using ThisType = std::variant_alternative_t<i, VarType>;
                                using EleType = typename ThisType::value_type;

                                if constexpr (std::is_same_v<T, ThisType>) {

                                    auto& obj = reinterpret_cast<ThisType&>(val);

                                    if (obj.size() > 0) {

                                        size_t byte_size = obj.size() * sizeof(EleType);
                                        auto tmp_ptr = std::make_shared<xinxinoptix::raii<CUdeviceptr>>();
                                        tmp_ptr->resize(byte_size);
                                        cudaMemcpy((void*)tmp_ptr->handle, obj.data(), byte_size, cudaMemcpyHostToDevice);

                                        load_buffer_group(bufferName, tmp_ptr);
                                    }
                                    return true;
                                }
                                return false;
                            });

                        }, val);
                    }
                }

                if (prim_in->userData().has("curve") && prim_in->verts->size() && prim_in->verts.has_attr("width")) {

                    auto& ud = prim_in->userData();
                    auto curveTypeIndex = ud.get2<uint>("curve", 0u);
                    auto curveTypeEnum = magic_enum::enum_cast<zeno::CurveType>(curveTypeIndex).value_or(zeno::CurveType::LINEAR);

                    auto& widthArray = prim_in->verts.attr("width");
                    auto& pointArray = prim_in->verts;

                    std::vector<float3> dummy {};
                    
                    auto& normals = prim_in->verts.has_attr("v") ? reinterpret_cast<std::vector<float3>&>(prim_in->verts.attr("v")) : dummy;
                    auto& points = reinterpret_cast<std::vector<float3>&>(pointArray);
                    auto& widths = reinterpret_cast<std::vector<float>&>(widthArray);

                    std::vector<uint> strands {};

                    int begin = 0;
                    int end = 1;

                    if (prim_in->lines[0][1] < prim_in->lines[0][0]) {
                        std::swap(begin, end);
                    }

                    strands.push_back(prim_in->lines[0][begin]);

                    for (size_t i=1; i<prim_in->lines->size(); ++i) {
                        auto& prev_segment = prim_in->lines[i-1];
                        auto& this_segment = prim_in->lines[i];

                        if (prev_segment[end] != this_segment[begin]) { // new strand
                            strands.push_back(this_segment[begin]);
                        }
                    }
                    auto last = prim_in->lines->back();
                    strands.push_back(last[end]+1);  // ending tip

                    auto abcpath = ud.get2<std::string>("abcpath_0", "Default");
                    const auto reName = prim_in->userData().get2<std::string>("ObjectName", abcpath);

                    defaultScene.preloadCurveGroup(points, widths, normals, strands, curveTypeEnum, reName);
                    return;
                }

                auto is_cyhair = prim_in_lslislSp->userData().has("cyhair");
                if (is_cyhair) {
                    auto& ud = prim_in_lslislSp->userData();
                    const auto objectName = prim_in->userData().get2<std::string>("ObjectName", key); 

                    auto type_index = ud.get2<uint>("curve", 0u);
                    auto path_string = ud.get2<std::string>("path", "");

                    glm::mat4 transform(1.0f);
                    auto transform_ptr = glm::value_ptr(transform);

                    if (ud.has("_transform_row0") && ud.has("_transform_row1") && ud.has("_transform_row2") && ud.has("_transform_row3")) {

                        auto row0 = ud.get2<zeno::vec4f>("_transform_row0");
                        auto row1 = ud.get2<zeno::vec4f>("_transform_row1");
                        auto row2 = ud.get2<zeno::vec4f>("_transform_row2");
                        auto row3 = ud.get2<zeno::vec4f>("_transform_row3");

                        memcpy(transform_ptr, row0.data(), sizeof(float)*4);
                        memcpy(transform_ptr+4, row1.data(), sizeof(float)*4);
                        memcpy(transform_ptr+8, row2.data(), sizeof(float)*4);  
                        memcpy(transform_ptr+12, row3.data(), sizeof(float)*4); 
                    }

                    auto yup = ud.get2<bool>("yup", true);
                    auto trans = yup? glm::mat4 { 
                                                    0, 0, 1, 0,
                                                    1, 0, 0, 0,
                                                    0, 1, 0, 0,
                                                    0, 0, 0, 1
                                                } : glm::mat4(1.0);

                    trans = transform * trans;
                    defaultScene.preloadHair( objectName, path_string, type_index, trans);
                    return;
                }

                auto is_sphere = prim_in_lslislSp->userData().has("sphere_center");
                if (is_sphere) {

                    auto& ud = prim_in_lslislSp->userData();

                    auto sphere_scale = ud.get2<zeno::vec3f>("sphere_scale");
                    auto uniform_scaling = sphere_scale[0] == sphere_scale[1] && sphere_scale[2] == sphere_scale[0];
                    {
                        const auto objectName = prim_in->userData().get2<std::string>("ObjectName", key); 

                        //zeno::vec4f row0, row1, row2, row3;
                        auto row0 = ud.get2<zeno::vec4f>("_transform_row0");
                        auto row1 = ud.get2<zeno::vec4f>("_transform_row1");
                        auto row2 = ud.get2<zeno::vec4f>("_transform_row2");
                        auto row3 = ud.get2<zeno::vec4f>("_transform_row3");

                        glm::mat4 sphere_transform;
                        auto transform_ptr = glm::value_ptr(sphere_transform);

                        memcpy(transform_ptr, row0.data(), sizeof(float)*4);
                        memcpy(transform_ptr+4, row1.data(), sizeof(float)*4);
                        memcpy(transform_ptr+8, row2.data(), sizeof(float)*4);  
                        memcpy(transform_ptr+12, row3.data(), sizeof(float)*4);

                        defaultScene.preload_sphere(objectName, sphere_transform);
                    }
                    return;
                }

                auto is_vbox = prim_in_lslislSp->userData().has("vbox");
                if (is_vbox) {
                    auto& ud = prim_in_lslislSp->userData();
                    auto mtlid = ud.get2<std::string>("mtlid", "Default");

                    auto row0 = ud.get2<zeno::vec4f>("_transform_row0");
                    auto row1 = ud.get2<zeno::vec4f>("_transform_row1");
                    auto row2 = ud.get2<zeno::vec4f>("_transform_row2");
                    auto row3 = ud.get2<zeno::vec4f>("_transform_row3");

                    glm::mat4 vbox_transform;
                    auto transform_ptr = glm::value_ptr(vbox_transform);

                    memcpy(transform_ptr, row0.data(), sizeof(float)*4);
                    memcpy(transform_ptr+4, row1.data(), sizeof(float)*4);
                    memcpy(transform_ptr+8, row2.data(), sizeof(float)*4);  
                    memcpy(transform_ptr+12, row3.data(), sizeof(float)*4);

                    auto bounds = ud.get2<std::string>("bounds", "Box");
                    
                    uint8_t boundsID = [&]() {
                        if ("Box" == bounds)
                            return 0;
                        if ("Sphere" == bounds)
                            return 1;
                        if ("HemiSphere" == bounds)
                            return 2;
                    } ();

                    auto& raw = prim_in->attr<zeno::vec3f>("raw");
                    std::vector<sutil::Aabb> aabbs;
                    aabbs.reserve(raw.size()/8 + 1);

                    float3 min_bd = make_float3(+FLT_MAX); 
                    float3 max_bd = make_float3(-FLT_MAX);

                    aabbs.push_back(sutil::Aabb{});

                    for (size_t i=0; i<raw.size(); i+=8) {
                        auto mini = reinterpret_cast<float3&>(raw[i]);
                        auto maxi = reinterpret_cast<float3&>(raw[i+7]);

                        min_bd = fmaxf(min_bd, mini);
                        max_bd = fmaxf(max_bd, maxi);
                        
                        aabbs.push_back(sutil::Aabb( mini, maxi ));
                    }
                    aabbs[0] = sutil::Aabb{min_bd, max_bd};

                    const auto reName = ud.get2<std::string>("ObjectName", key);
                    defaultScene.preloadVolumeBox(reName, mtlid, boundsID, vbox_transform, aabbs);
                    return;
                }

                auto isRealTimeObject = prim_in->userData().get2<int>("isRealTimeObject", 0);
                auto isUniformCarrier = prim_in->userData().has("ShaderUniforms");
                
                if (isRealTimeObject == 0 && isUniformCarrier == 0)
                {
                    //first init matidx attr
                    int matNum = prim_in->userData().get2<int>("matNum",0);
                    if(matNum==0)
                    {
                        //assign -1 to "matid" attr
                        if(prim_in->tris.size()>0) {
                            prim_in->tris.add_attr<int>("matid");
                            prim_in->tris.attr<int>("matid").assign(prim_in->tris.size(), -1);
                        }
                        if(prim_in->quads.size()>0) {
                            prim_in->quads.add_attr<int>("matid");
                            prim_in->quads.attr<int>("matid").assign(prim_in->quads.size(), -1);
                        }
                        if(prim_in->polys.size()>0) {
                            prim_in->polys.add_attr<int>("matid");
                            prim_in->polys.attr<int>("matid").assign(prim_in->polys.size(), -1);
                        }
                    }



        det = DetPrimitive{prim_in_lslislSp};
        if (int subdlevs = prim_in->userData().get2<int>("delayedSubdivLevels", 0)) {
            // todo: zhxx, should comp normal after subd or before????
            zeno::log_trace("computing subdiv {}", subdlevs);
            (void)zeno::TempNodeSimpleCaller("OSDPrimSubdiv")
                .set("prim", prim_in_lslislSp)
                .set2<int>("levels", subdlevs)
                .set2<std::string>("edgeCreaseAttr", "")
                .set2<bool>("triangulate", true)
                .set2<bool>("asQuadFaces", true)
                .set2<bool>("hasLoopUVs", true)
                .set2<bool>("delayTillIpc", false)
                .call();  // will inplace subdiv prim
            prim_in->userData().del("delayedSubdivLevels");
        }

            if (prim_in->userData().has("ResourceType")) {
                    
                const auto reType = prim_in->userData().get2<std::string>("ResourceType", "Mesh");
                const auto reName = prim_in->userData().get2<std::string>("ObjectName", key);
                
                if (reType == "SceneDescriptor") 
                {
                    const auto sceneConfig = prim_in->userData().get2<std::string>("Scene", "");
                    defaultScene.preload_scene(sceneConfig);
                    return;
                }
            
                if (reType == "Matrixes") {
                    auto count = prim_in->verts->size() / 4;

                    std::vector<m3r4c> matrix_list(count);

                    std::copy_n((float*)prim_in->verts.data(), count * 12, (float*)matrix_list.data());

                    std::vector<int> instance_ids = prim_in->loops.values;
                    defaultScene.load_matrix_list(reName, matrix_list, instance_ids);
                    defaultScene.load_matrix_list_to_glm(reName, prim_in);
                    return;
                }

                if (reType == "Particles") {
                    auto& center = prim_in->verts;
                    auto& color = prim_in->verts.attr<zeno::vec3f>("clr");
                    auto& radius = prim_in->verts.attr<float>("radius");

                    defaultScene.preload_sphere_group(reName, center, radius, color);
                    return;
                }

                if (reType == "Mesh")
                {
                    bool hasAlterAttr = prim_in->userData().has("AlternativeAttributes");
                    nlohmann::json alternativesInfo;
                    if (hasAlterAttr) {
                        alternativesInfo=nlohmann::json::parse(prim_in->userData().get2<std::string>("AlternativeAttributes"));
                        if (alternativesInfo.at("topology")!=zeno::alternativeTopologyKey(*prim_in)) {
                            std::fprintf(stderr,"Prepared alternative attributes have stale topology; prepare after topology edits\n");
                            std::fflush(stderr);
                            throw std::runtime_error("Prepared alternative attributes have stale topology");
                        }
                    }
                    if (prim_in->quads.size() || prim_in->polys.size()) {
                        zeno::log_trace("demoting faces");
                        zeno::primTriangulateQuads(prim_in);
                        zeno::primTriangulate(prim_in);
                    }
                    if(prim_in->tris.size()==0) return;

                    // Import metadata belongs to this mesh. Explicit Prepare rows
                    // take priority; all other imported slots upload unconditionally.
                    for (const auto &set : zeno::primitiveUVSets(*prim_in)) {
                        if (!set.index) {
                            continue;
                        }
                        if (set.index > zeno::MeshAttributeAlterCount) {
                            zeno::log_warn("UV set {} is retained on the primitive; shader UV alternatives "
                                           "are limited to 1..8",
                                           set.name);
                            continue;
                        }
                        if (alternativesInfo.is_null()) {
                            alternativesInfo = {{"bindings", nlohmann::json::array()}};
                        }
                        bool overridden = false;
                        for (const auto &row : alternativesInfo.at("bindings")) {
                            overridden |= row.at("attr") == "uv" && row.at("alter") == set.index;
                        }
                        if (overridden) {
                            continue;
                        }
                        const auto name = zeno::alternativeAttributeName("uv", set.index);
                        bool valid = true;
                        if (set.domain == "point") {
                            auto &values = prim_in->verts.add_attr<zeno::vec2f>(name);
                            for (size_t i = 0; i < values.size(); ++i) {
                                values[i] = {};
                                if (!zeno::primitiveUVPointValue(*prim_in, set, i, values[i])) {
                                    values[i] = {};
                                    valid = false;
                                }
                            }
                        } else {
                            for (int k = 0; k < 3; ++k) {
                                auto &values = prim_in->tris.add_attr<zeno::vec2f>(name + "_corner_" +
                                                                                   std::to_string(k));
                                for (size_t t = 0; t < values.size(); ++t) {
                                    values[t] = {};
                                    if (!zeno::primitiveUVValue(*prim_in, set, t, k, values[t])) {
                                        values[t] = {};
                                        valid = false;
                                    }
                                }
                            }
                        }
                        if (!valid) {
                            zeno::log_warn(
                                "UV set {} contains missing/invalid entries; those entries use zero UV",
                                set.name);
                        }
                        alternativesInfo["bindings"].push_back(
                            {{"source", set.name},
                             {"domain", set.domain == "point" ? "point" : "corner"},
                             {"attr", "uv"},
                             {"alter", set.index}});
                        hasAlterAttr = true;
                    }

                    bool has_uv =   prim_in->tris.has_attr("uv0")&&prim_in->tris.has_attr("uv1")&&prim_in->tris.has_attr("uv2");
                    if(has_uv == false)
                    {
                        prim_in->tris.add_attr<zeno::vec3f>("uv0");
                        prim_in->tris.add_attr<zeno::vec3f>("uv1");
                        prim_in->tris.add_attr<zeno::vec3f>("uv2");
                    }
                    if(prim_in->has_attr("uv") && has_uv == false)
                    {
                        has_uv = true;
                        auto &uv = prim_in->attr<zeno::vec3f>("uv");
                        auto &uv0 = prim_in->tris.add_attr<zeno::vec3f>("uv0");
                        auto &uv1 = prim_in->tris.add_attr<zeno::vec3f>("uv1");
                        auto &uv2 = prim_in->tris.add_attr<zeno::vec3f>("uv2");

                        for(size_t i=0; i<prim_in->tris.size();i++)
                        {
                            uv0[i]=uv[prim_in->tris[i][0]];
                            uv1[i]=uv[prim_in->tris[i][1]];
                            uv2[i]=uv[prim_in->tris[i][2]];
                        }
                    }
                    if (!has_uv) {
                        prim_in->add_attr<zeno::vec3f>("uv");
                    }
                    bool primNormalCorrect = prim_in->has_attr("nrm") && length(prim_in->attr<zeno::vec3f>("nrm")[0])>1e-5;
                    bool need_computeNormal = !primNormalCorrect || !(prim_in->has_attr("nrm"));
                    if(prim_in->tris.size() && need_computeNormal)
                    {
                        zeno::log_trace("computing normal");
                        zeno::primCalcNormal(prim_in,1);
                    }
                    computeTrianglesTangent(prim_in);
                    computeVertexTangent(prim_in);
                    
                    std::vector<zeno::vec3f> verts;
                    std::vector<zeno::vec3f> nrm;
                    std::vector<zeno::vec3f> clr;
                    std::vector<zeno::vec3f> tang;
                    std::vector<zeno::vec3f> uv;
                    std::vector<zeno::vec3i> idxBuffer;
                    std::vector<unsigned> originalPoints;
                    cleanMesh(prim_in, verts, nrm, clr, tang, uv, idxBuffer, hasAlterAttr ? &originalPoints : nullptr);
                    zeno::AlternativeAttributes alternatives;
                    auto sourceAttribute = [&](const auto &container,const std::string &name,size_t count) {
                        zeno::AlternativeAttribute result;
                        std::visit([&](const auto &values) {
                            if(values.size()!=count) throw std::runtime_error("Invalid alternative attribute count: "+name);
                            result.assign(values);
                        }, container.attrs.at(name));
                        return result;
                    };
                    if (!alternativesInfo.is_null()) {
                        for (const auto &binding : alternativesInfo.at("bindings")) {
                            const auto alter=binding.at("alter").get<int>();
                            const auto attr=binding.at("attr").get<std::string>();
                            const zeno::AlternativeAttributeKey key{zeno::meshAttributeSemantic(attr),alter};
                            if (alter<1 || unsigned(alter)>zeno::MeshAttributeAlterCount)
                                throw std::runtime_error("Prepared alternative Alter must be between 1 and 8: " + attr + "/" + std::to_string(alter));
                            if (alternatives.count(key)) throw std::runtime_error("Duplicate alternative binding: " + attr + "/" + std::to_string(alter));
                            const auto name=zeno::alternativeAttributeName(attr,alter);
                            const auto domain=binding.at("domain").get<std::string>();
                            auto &attribute=alternatives[key];
                            if (domain=="point") {
                                const auto source=sourceAttribute(prim_in->verts,name,prim_in->verts.size());
                                attribute=source;attribute.values.resize(verts.size()*source.elementSize);
                                for(size_t i=0;i<verts.size();++i)
                                    std::memcpy(attribute.values.data()+i*source.elementSize,
                                        source.values.data()+originalPoints.at(i)*source.elementSize,source.elementSize);
                                attribute.domain=zeno::MeshAttributeDomain::Point;
                            } else if (domain=="face") {
                                attribute=sourceAttribute(prim_in->tris,name,idxBuffer.size());
                                attribute.domain=zeno::MeshAttributeDomain::Face;
                            } else if (domain=="corner") {
                                std::vector<unsigned char> points;
                                std::vector<bool> seen(verts.size(),false);
                                bool compatible=true;
                                for(int k=0;k<3;++k) {
                                    const auto source=sourceAttribute(prim_in->tris,name+"_corner_"+std::to_string(k),idxBuffer.size());
                                    if(k==0) {
                                        attribute=source;attribute.values.resize(idxBuffer.size()*3*source.elementSize);
                                        points.resize(verts.size()*source.elementSize);
                                    } else if(source.elementSize!=attribute.elementSize || source.scalar!=attribute.scalar)
                                        throw std::runtime_error("Mismatched alternative corner types");
                                    for(size_t t=0;t<idxBuffer.size();++t) {
                                        const auto point=idxBuffer[t][k];const auto stride=attribute.elementSize;
                                        const auto value=source.values.data()+t*stride;
                                        std::memcpy(attribute.values.data()+(3*t+k)*stride,value,stride);
                                        if(seen[point] && std::memcmp(points.data()+point*stride,value,stride)) compatible=false;
                                        std::memcpy(points.data()+point*stride,value,stride);seen[point]=true;
                                    }
                                }
                                attribute.domain=zeno::MeshAttributeDomain::Corner;
                                if(compatible){attribute.values=std::move(points);attribute.domain=zeno::MeshAttributeDomain::Point;}
                            } else throw std::runtime_error("Invalid prepared alternative domain");
                            // UV packing is an adapter contract, separate from transport/remapping.
                            if(key.first==zeno::MeshAttributeSemantic::UV &&
                                (attribute.scalar!=zeno::MeshAttributeScalar::Float32 || attribute.elementSize!=sizeof(zeno::vec2f)))
                                throw std::runtime_error("Invalid prepared UV payload type");
                        }
                    }
                    auto oPrim = std::make_shared<zeno::PrimitiveObject>();
                    oPrim->verts.resize(verts.size());
                    oPrim->add_attr<zeno::vec3f>("nrm");
                    if (!clr.empty()) {
                        oPrim->add_attr<zeno::vec3f>("clr");
                        oPrim->verts.attr<zeno::vec3f>("clr") = clr;
                    }
                    oPrim->tris.resize(idxBuffer.size());
                    oPrim->verts.attr<zeno::vec3f>("pos") = verts;
                    oPrim->verts.attr<zeno::vec3f>("nrm") = nrm;
                    oPrim->tris = idxBuffer;
                    
                    if (has_uv) {
                        oPrim->add_attr<zeno::vec3f>("uv");
                        oPrim->add_attr<zeno::vec3f>("atang");
                        oPrim->verts.attr<zeno::vec3f>("uv") = uv;
                        oPrim->verts.attr<zeno::vec3f>("atang") = tang;
                    }
                    auto vs = (float const *)oPrim->verts.data();
                    std::map<std::string, std::pair<float const *, size_t>> vtab;
                    oPrim->verts.foreach_attr([&] (auto const &key, auto const &arr) {
                        vtab[key] = {(float const *)arr.data(), sizeof(arr[0]) / sizeof(float)};
                    });
                    auto ts = (uint const *)oPrim->tris.data();
                    auto nvs = oPrim->verts.size();
                    auto nts = oPrim->tris.size();

                    std::vector<std::string> matNameList(0);
                    if(matNum>0)
                    {
                        for(int i=0;i<matNum;i++)
                        {
                            auto matIdx = "Material_" + std::to_string(i);
                            auto matName = prim_in->userData().get2<std::string>(matIdx, "");
                            matNameList.emplace_back(matName);
                        }
                    }
                    auto mtlid = prim_in->userData().get2<std::string>("mtlid", "");
                    if ("" == mtlid) {
                        mtlid = prim_in->userData().get2<std::string>("Material_0", "");
                    }
                    auto& matids = prim_in->tris.attr<int>("matid");
                    //changeType = userdata->get();

                    defaultScene.preload_mesh(reName, mtlid, matNameList, matids.data(), vs, nvs, ts, nts, vtab, GeoChange::FullChange, alternatives);

                } // Mesh
            } // ResourceType

                }
            }
            else if (auto mtl = dynamic_cast<zeno::MaterialObject *>(obj))
            {
                const auto [stamp_base, stamp_change] = stamp_work(mtl->userData());
                const auto dirty = stamp_change != "unchanged";
                
                DetMaterial detm {}; 
                detm.tex2Ds = mtl->tex2Ds; 
                detm.tex3Ds = mtl->tex3Ds; 
                detm.common = mtl->common; 
                detm.shader = mtl->frag;
                detm.extensions = mtl->extensions;
                detm.mtlidkey = mtl->mtlidkey;
                detm.parameters = mtl->parameters;
                detm.upgradeCachedSurface();
                detm.stamp_base = stamp_base;
                detm.dirty = dirty;
                
                det = std::move(detm);
            }
        }

        ~ZxxGraphic() {
            defaultScene.unload_object(key);
        }
    };

    zeno::MapStablizer<std::map<std::string, std::unique_ptr<ZxxGraphic>>> graphics;
    std::map<std::string, int> objOrder;
    std::vector<std::string> loadedMatrixCarrierKeys;
    std::shared_ptr<zeno::PreparedMatrixBatch> loadedMatrixBatch;
    struct MaterialState {std::string key;std::vector<char> signature;};
    std::map<std::string, MaterialState> materialStates;
    std::map<std::string, std::string> materialWinners;
    using LightState = std::pair<std::string, std::vector<char>>;
    std::vector<LightState> loadedLightStates;

    void clear_cached_objects() {
        graphics.clear();objOrder.clear();loadedMatrixCarrierKeys.clear();loadedMatrixBatch.reset();
        materialStates.clear();materialWinners.clear();loadedLightStates.clear();
        cameraHasSampleOverride=false;
    }


    explicit GraphicsManager(Scene *scene) : scene(scene) {
    }

    bool load_shader_uniforms(std::vector<std::pair<std::string, zeno::IObject *>> const &objs)
    {
        std::vector<float4> shaderUniforms;
        shaderUniforms.resize(0);
        for (auto const &[key, obj] : objs) {
            if (auto prim_in = dynamic_cast<zeno::PrimitiveObject *>(obj)){
                if ( prim_in->userData().get2<int>("ShaderUniforms", 0)==1 )
                {

                    shaderUniforms.resize(prim_in->verts.size());
                    for(int i=0;i<prim_in->verts.size();i++)
                    {
                        shaderUniforms[i] = make_float4(prim_in->verts[i][0],prim_in->verts[i][1],prim_in->verts[i][2],0);
                    }
                }else if(prim_in->userData().get2<int>("ShaderUniforms", 0)==2 ){
                    std::vector<zeno::vec4f> &databuffer = prim_in->attr<zeno::vec4f>("buffer");
                    shaderUniforms.resize(databuffer.size());
                    for(int i=0;i<databuffer.size();i++)
                    {
                        shaderUniforms[i] = make_float4(databuffer[i][0],databuffer[i][1],databuffer[i][2],databuffer[i][3]);
                    }

                }
            }
        }
        // xinxinoptix::optixUpdateUniforms(shaderUniforms);
        xinxinoptix::optixUpdateUniforms(shaderUniforms.data(), shaderUniforms.size());
        return true;
    }
    // return if find sky
    bool load_lights(std::string key, zeno::IObject *obj){
        bool sky_found = false;
        if (auto prim_in = dynamic_cast<zeno::PrimitiveObject *>(obj)) {
            auto isRealTimeObject = prim_in->userData().get2<int>("isRealTimeObject", 0);
            if (isRealTimeObject == 0) {
                return false;
            }
            if (prim_in->userData().get2<int>("isL", 0) == 1) {
                //zeno::log_info("processing light key {}", key.c_str());
                auto type = prim_in->userData().get2<int>("type", 0);
                auto shape = prim_in->userData().get2<int>("shape", 0);
                auto maxDistance = prim_in->userData().get2<float>("maxDistance", std::numeric_limits<float>().max());
                auto falloffExponent = prim_in->userData().get2<float>("falloffExponent", 2.0f);

                auto color = prim_in->userData().get2<zeno::vec3f>("color");
                auto spread = prim_in->userData().get2<zeno::vec2f>("spread", {1.0f, 0.0f});
                auto intensity = prim_in->userData().get2<float>("intensity", 1.0f);
                auto fluxFixed = prim_in->userData().get2<float>("fluxFixed", -1.0f);
                auto vIntensity = prim_in->userData().get2<float>("visibleIntensity", -1.0f);

                auto ivD = prim_in->userData().getLiterial<int>("ivD", 0);

                auto mask = prim_in->userData().get2<int>("mask", 255);
                auto visible = prim_in->userData().get2<int>("visible", 0);
                auto doubleside = prim_in->userData().get2<int>("doubleside", 0);
                auto lightProfilePath = prim_in->userData().get2<std::string>("lightProfile", ""); 
                auto lightTexturePath = prim_in->userData().get2<std::string>("lightTexture", ""); 
                auto lightGamma = prim_in->userData().get2<float>("lightGamma", 1.0f); 

                if (lightProfilePath != "") {
                    OptixUtil::addTexture(lightProfilePath);
                }

                if (lightTexturePath != "") {
                    OptixUtil::addTexture(lightTexturePath);
                }

                xinxinoptix::LightDat ld;
                zeno::vec3f nor{}, clr{};

                ld.mask = mask;
                ld.visible = visible;
                ld.doubleside = doubleside;
                ld.fluxFixed = fluxFixed;
                ld.intensity = intensity;
                ld.vIntensity = vIntensity;
                ld.spreadMajor = spread[0];
                ld.spreadMinor = spread[1];
                ld.maxDistance = maxDistance;
                ld.falloffExponent = falloffExponent;

                ld.shape = shape; ld.type = type;
                ld.profileKey = lightProfilePath;
                ld.textureKey = lightTexturePath;
                ld.textureGamma = lightGamma;

                std::function extraStep = [&]() {
                    ld.normal.assign(nor.begin(), nor.end());
                    ld.color.assign(clr.begin(), clr.end());
                };

                const auto shapeEnum = magic_enum::enum_cast<zeno::LightShape>(shape);
                if (shapeEnum == zeno::LightShape::TriMesh) { // Triangle mesh Light

                    const double meshArea = fluxFixed >= 0 ? meshLightArea(*prim_in) : 0;

                    for (size_t i=0; i<prim_in->tris->size(); ++i) {
                        auto _p0_ = prim_in->verts[prim_in->tris[i][0]];
                        auto _p1_ = prim_in->verts[prim_in->tris[i][1]];
                        auto _p2_ = prim_in->verts[prim_in->tris[i][2]];
                        auto _e1_ = _p0_ - _p2_;
                        auto _e2_ = _p1_ - _p2_;

                        zeno::vec3f *pn0{}, *pn1{}, *pn2{};
                        zeno::vec3f *uv0{}, *uv1{}, *uv2{};

                        if (prim_in->verts.has_attr("nrm")) {
                            pn0 = &prim_in->verts.attr<zeno::vec3f>("nrm")[ prim_in->tris[i][0] ];
                            pn1 = &prim_in->verts.attr<zeno::vec3f>("nrm")[ prim_in->tris[i][1] ];
                            pn2 = &prim_in->verts.attr<zeno::vec3f>("nrm")[ prim_in->tris[i][2] ];
                        }

                        if (prim_in->tris.has_attr("uv0") &&
                            prim_in->tris.has_attr("uv1") &&
                            prim_in->tris.has_attr("uv2")) {
                            uv0 = &prim_in->tris.attr<zeno::vec3f>("uv0")[i];
                            uv1 = &prim_in->tris.attr<zeno::vec3f>("uv1")[i];
                            uv2 = &prim_in->tris.attr<zeno::vec3f>("uv2")[i];
                        } else if (prim_in->verts.has_attr("uv")) {
                            uv0 = &prim_in->verts.attr<zeno::vec3f>("uv")[ prim_in->tris[i][0] ];
                            uv1 = &prim_in->verts.attr<zeno::vec3f>("uv")[ prim_in->tris[i][1] ];
                            uv2 = &prim_in->verts.attr<zeno::vec3f>("uv")[ prim_in->tris[i][2] ];
                        }

                        const auto faceCross = zeno::cross(_e1_, _e2_);
                        const auto twiceArea = zeno::length(faceCross);
                        if (!(twiceArea > 0)) continue;
                        nor = faceCross / twiceArea;
                        clr = color ;//prim_in->verts.attr<zeno::vec3f>("clr")[ prim_in->tris[i][0] ];
                        extraStep();
                        // fluxFixed belongs to the entire mesh, not to each triangle.
                        if (fluxFixed >= 0) ld.fluxFixed = meshArea > 0 ? float(fluxFixed * (0.5 * twiceArea / meshArea)) : 0;

                        auto compound = key + ":triangle:" + std::to_string(i);
                        xinxinoptix::load_triangle_light(compound, ld, _p0_, _p1_, _p2_, pn0, pn1, pn2, uv0, uv1, uv2); 
                    }
                } 
                else 
                {
                    auto v0 = prim_in->verts[0];
                    auto v1 = prim_in->verts[1];
                    auto v3 = prim_in->verts[3];
                    auto e1 = v1 - v3;
                    auto e2 = v0 - v1;
                    
                    // v3 ---(+x)--> v1
                    // |||||||||||||(-)
                    // |||||||||||||(z)
                    // |||||||||||||(+)
                    // v2 <--(-x)--- v0

                    v3 = v3 + e2; // p* as p0
                    e2 = -e2;     // invert e2
                
                    // facing down in local space
                    auto ne2 = zeno::normalize(e2);
                    auto ne1 = zeno::normalize(e1);
                    nor = zeno::normalize(zeno::cross(ne2, ne1));
                    //if (ivD) { nor *= -1; }

                    if (prim_in->verts.has_attr("clr")) {
                        clr = prim_in->verts.attr<zeno::vec3f>("clr")[0];
                    } else {
                        clr = zeno::vec3f(30000.0f, 30000.0f, 30000.0f);
                    }

                    clr = color;
                    extraStep();
                    
                    xinxinoptix::load_light(key, ld, v3.data(), e1.data(), e2.data());
                }
            }
            else if (prim_in->userData().get2<int>("ProceduralSky", 0) == 1) {
                sky_found = true;
                zeno::vec2f sunLightDir = prim_in->userData().get2<zeno::vec2f>("sunLightDir");
                float sunLightSoftness = prim_in->userData().get2<float>("sunLightSoftness");
                float sunLightIntensity = prim_in->userData().get2<float>("sunLightIntensity");
                float colorTemperatureMix = prim_in->userData().get2<float>("colorTemperatureMix");
                float colorTemperature = prim_in->userData().get2<float>("colorTemperature");
                zeno::vec2f windDir = prim_in->userData().get2<zeno::vec2f>("windDir");
                float timeStart = prim_in->userData().get2<float>("timeStart");
                float timeSpeed = prim_in->userData().get2<float>("timeSpeed");
                xinxinoptix::update_procedural_sky(sunLightDir, sunLightSoftness, windDir, timeStart, timeSpeed,
                                                   sunLightIntensity, colorTemperatureMix, colorTemperature);
            }
            else if (prim_in->userData().has<std::string>("HDRSky")) {
                auto path = prim_in->userData().get2<std::string>("HDRSky");
                zeno::vec3f evnTex3DRotation = prim_in->userData().get2<zeno::vec3f>("evnTex3DRotation");
                float evnTexStrength = prim_in->userData().get2<float>("evnTexStrength");
                if (prim_in->userData().has("evnTexRotation")) {
                    float evnTexRotation = prim_in->userData().get2<float>("evnTexRotation");
                    xinxinoptix::update_hdr_sky(evnTexRotation, evnTex3DRotation, evnTexStrength);
                }
                else {
                    xinxinoptix::update_hdr_sky(evnTex3DRotation, evnTexStrength);
                }
                bool enableHdr = prim_in->userData().get2<bool>("enable");
                if (!path.empty()) {
                    OptixUtil::sky_tex = path;
                } else {
                    OptixUtil::sky_tex = OptixUtil::default_sky_tex;
                }
                OptixUtil::setSkyTexture(OptixUtil::sky_tex.value());

                xinxinoptix::using_hdr_sky(enableHdr);

                if (OptixUtil::portal_delayed.has_value()) {
                    OptixUtil::portal_delayed.value()();
                    //OptixUtil::portal_delayed.reset();
                }
            }
            else if (prim_in->userData().has<int>("SkyComposer")) {

                auto& attr_dir = prim_in->verts;

                std::vector<zeno::DistantLightData> dlights;
                dlights.reserve(attr_dir->size());
                
                if (attr_dir->size()) {

                    auto& attr_angle = attr_dir.attr<float>("angle");
                    auto& attr_color = attr_dir.attr<zeno::vec3f>("color");
                    auto& attr_inten = attr_dir.attr<float>("inten");

                    for (size_t i=0; i<attr_dir->size(); ++i) {

                        auto& dld = dlights.emplace_back();
                        dld.direction = attr_dir[i];
                        dld.angle = attr_angle[i];
                        dld.color = attr_color[i];
                        dld.intensity = attr_inten[i];
                    }
                }
                xinxinoptix::updateDistantLights(dlights);

                if(prim_in->userData().has<std::string>("portals")) {

                    auto portals_string = prim_in->userData().get2<std::string>("portals");
                    auto portals_json = nlohmann::json::parse(portals_string);

                    auto ps_string = prim_in->userData().get2<std::string>("psizes");
                    auto ps_json = nlohmann::json::parse(ps_string);

                    std::vector<Portal> portals {};

                    if (portals_json.is_array() && portals_json.size()%4 == 0) {
                        
                        portals.reserve(portals_json.size()/4);

                        auto pack = [&portals_json](size_t i) {
                            auto x = portals_json[i][0].template get<float>();
                            auto y = portals_json[i][1].template get<float>();
                            auto z = portals_json[i][2].template get<float>();
                            return zeno::vec3f(x, y, z);
                        };
                        
                        for (size_t i=0; i<portals_json.size(); i+=4) {
                            auto v0 = pack(i+0);
                            auto v1 = pack(i+1);
                            auto v2 = pack(i+2);
                            auto v3 = pack(i+3);

                            uint32_t psize = ps_json[i/4].template get<int>(); 
                            portals.push_back({v0, v1, v2, v3, psize});
                        }
                    } 

                    if (OptixUtil::sky_tex.has_value()) {
                        xinxinoptix::updatePortalLights(portals);
                    }
                    OptixUtil::portal_delayed = [=]() {
                        xinxinoptix::updatePortalLights(portals);
                    }; 
                } //portals
            }
        }
        return sky_found;
    }

    static std::string stable_object_key(const std::string& key) {
        const auto lastColon = key.rfind(':');
        if (lastColon == std::string::npos || lastColon == 0) return key;
        const auto secondLastColon = key.rfind(':', lastColon - 1);
        return secondLastColon == std::string::npos
            ? key : key.substr(0, secondLastColon);
    }

    bool need_update_light(
        const std::map<std::string, std::shared_ptr<zeno::IObject>>& lights,bool commit=true) {
        std::vector<LightState> currentLightStates;
        currentLightStates.reserve(lights.size());
        for (const auto& [key, object] : lights) {
            std::vector<char> encoded;
            if (const auto* primitive =
                    dynamic_cast<const zeno::PrimitiveObject*>(object.get())) {
                // Cache stamp metadata changes on every frame even when the
                // actual light/sky does not.  Compare a normalized copy so a
                // frame-suffixed cache key cannot force light-tree rebuilds.
                auto normalized = *primitive;
                normalized.userData().m_data.erase("stamp-change");
                normalized.userData().m_data.erase("stamp-base");
                normalized.userData().m_data.erase("stamp-dataChange-hint");
                zeno::encodeObject(&normalized, encoded);
            } else if (object) {
                zeno::encodeObject(object.get(), encoded);
            }
            if (encoded.empty() && object) {
                // Encoding failure must conservatively invalidate the light.
                encoded.assign(key.begin(), key.end());
            }
            currentLightStates.emplace_back(stable_object_key(key),
                                             std::move(encoded));
        }
        std::sort(currentLightStates.begin(), currentLightStates.end());

        bool changelight = currentLightStates != loadedLightStates;
        if (scene->drawOptions->updateMatlOnly) changelight = false;
        else if(commit)loadedLightStates = std::move(currentLightStates);

        auto &ud = zeno::getSession().userData();
        bool show_background = ud.get2<bool>("optix_show_background", false);
        xinxinoptix::show_background(show_background);

        return changelight;
    }
    std::vector<std::string> load_light_objects(const std::map<std::string, std::shared_ptr<zeno::IObject>>& objs){
        std::vector<std::string> light_names;
        xinxinoptix::unload_light();
        bool sky_found = false;

        for (auto const &[key, obj] : objs) {
            if(load_lights(key, obj.get())) {
                sky_found = true;
            }
            if (
                    obj
                    || obj->userData().get2<int>("isL", 0) == 1
                    || obj->userData().get2<int>("ProceduralSky", 0) == 1
                    || obj->userData().get2<int>("HDRSky", 0) == 1
                    || obj->userData().get2<int>("SkyComposer", 0) == 1
            ) {
                light_names.emplace_back(key.substr(0, key.find(':')));
            }
        }
//        zeno::log_info("sky_found : {}", sky_found);
        if (sky_found == false) {
            auto &ud = zeno::getSession().userData();
//            zeno::log_info("ud.has sunLightDir: {}", ud.has("sunLightDir"));
            if (ud.has("sunLightDir")) {
                zeno::vec2f sunLightDir = ud.get2<zeno::vec2f>("sunLightDir");
                float sunLightSoftness = ud.get2<float>("sunLightSoftness");
                float sunLightIntensity = ud.get2<float>("sunLightIntensity");
                float colorTemperatureMix = ud.get2<float>("colorTemperatureMix");
                float colorTemperature = ud.get2<float>("colorTemperature");
                zeno::vec2f windDir = ud.get2<zeno::vec2f>("windDir");
                float timeStart = ud.get2<float>("timeStart");
                float timeSpeed = ud.get2<float>("timeSpeed");
                xinxinoptix::update_procedural_sky(sunLightDir, sunLightSoftness, windDir, timeStart, timeSpeed,
                                                   sunLightIntensity, colorTemperatureMix, colorTemperature);
            }
        }

        return light_names;
    }

    void apply_camera(zeno::CameraObject* camera) {
            scene->camera->setCamera(camera->get());
            auto& ud = camera->userData();
            cameraHasSampleOverride = ud.has("aces");
            if (cameraHasSampleOverride) scene->camera->setPhysicalCamera(
                ud.get2<float>("aperture"), ud.get2<float>("shutter_speed"), ud.get2<float>("iso"),
                zeno::getSession().userData().has("optix_image_path") ? 1 : ud.get2<int>("renderRatio"),
                ud.get2<bool>("aces"), ud.get2<bool>("exposure"), ud.get2<bool>("panorama_camera"),
                ud.get2<bool>("panorama_vr180"), ud.get2<float>("pupillary_distance"),
                ud.get2<int>("num_samples"), ud.get2<int>("ray_bounce"), ud.get2<bool>("up2x"));
    }

    struct ObjectLoadResult {
        bool changed = false;
        bool contentChanged = false;
        bool staticChanged = false;
    };

    ObjectLoadResult load_objects(std::vector<std::pair<std::string, zeno::IObject *>> const &objs) {
        auto ins = graphics.insertPass();
        ObjectLoadResult result;
        struct PendingGraphic {std::string key;zeno::IObject* object;std::unique_ptr<ZxxGraphic> graphic;};
        std::vector<PendingGraphic> pending;
        std::vector<std::string> matrices;
        std::shared_ptr<zeno::PreparedMatrixBatch> matrixBatch;
        std::map<std::string, MaterialState> nextMaterials;
        std::map<std::string, int> nextOrder;
        zeno::CameraObject* staticCamera = nullptr;
        zeno::CameraObject* dynamicCamera = nullptr;
        for (const auto& [sourceKey, object] : objs) {
            if(auto* batch=dynamic_cast<zeno::PreparedMatrixBatch*>(object)) {
                matrixBatch=std::static_pointer_cast<zeno::PreparedMatrixBatch>(scene->objectsMan->objects.m_curr.m_curr.at(sourceKey));
                for(const auto& [key,matrix]:batch->matrices)
                    if(!matrix->unchanged)result.changed|=defaultScene.load_matrix_primitive(matrix->matrixName,matrix.get());
                continue;
            }
            auto* primitive = dynamic_cast<zeno::PrimitiveObject*>(object);
            auto* material = dynamic_cast<zeno::MaterialObject*>(object);
            auto* camera = dynamic_cast<zeno::CameraObject*>(object);
            if (!primitive && !material && !camera) continue;
            std::string key = sourceKey;
            if (primitive && !primitive->userData().has("ShaderAttributes")) {
                const auto& ud = primitive->userData();
                const auto resource = ud.get2<std::string>("ResourceType", "");
                if (resource == "SceneTree") continue;
                if (resource == "SceneDescriptor") {
                    defaultScene.preload_scene(ud.get2<std::string>("Scene", ""));
                    continue;
                }
                if (resource == "Matrixes" && !ud.has("ShaderUniforms")) {
                    matrices.push_back(ud.get2<std::string>("ObjectName", sourceKey));
                    if (ud.get2<std::string>("stamp-change", "TotalChange") != "UnChanged") {
                        result.changed |= defaultScene.load_matrix_primitive(
                            ud.get2<std::string>("ObjectName", sourceKey), primitive);
                    }
                    continue;
                }
                if (ud.get2<int>("isRealTimeObject", 0) && !ud.has("ShaderUniforms")) continue;
            }
            if (material) {
                const auto owner = stable_object_key(sourceKey);
                auto previous = materialStates.find(owner);
                const bool unchanged = material->userData().get2<std::string>("stamp-change", "TotalChange") == "UnChanged";
                auto signature = unchanged ? std::vector<char>() : material->serialize();
                // Generated carriers may have a fresh owner key every frame.
                // Exact shader content can retain the same prepared material.
                if (previous == materialStates.end() && !unchanged) {
                    previous = std::find_if(materialStates.begin(), materialStates.end(), [&](const auto& item) {
                        return item.second.signature == signature;
                    });
                }
                if (previous != materialStates.end() &&
                    (unchanged || signature == previous->second.signature) &&
                    graphics.m_curr.find(previous->second.key) != graphics.m_curr.end()) {
                    key = previous->second.key;
                    if (unchanged) signature = previous->second.signature;
                }
                nextMaterials.emplace(owner, MaterialState{key, std::move(signature)});
                nextOrder.emplace(key, static_cast<int>(nextOrder.size()));
            }
            if (!ins.may_emplace(key)) continue;
            if (camera) {
                if (sourceKey.find(":static:") != std::string::npos) staticCamera = camera;
                else if (!scene->drawOptions->updateMatlOnly) dynamicCamera = camera;
            }
            result.changed = true;
            result.staticChanged |= sourceKey.find(":static:") != std::string::npos;
            result.contentChanged |= primitive || material;
            pending.push_back({key, object, {}});
        }
        // Camera application and map insertion stay on the owner thread.
        if (auto* camera = dynamicCamera ? dynamicCamera : staticCamera) apply_camera(camera);
        for (auto& item : pending) if (item.key.find(":static:") != std::string::npos)
            item.graphic = std::make_unique<ZxxGraphic>(item.key, item.object);
        if (pending.size() == 1 && !pending.front().graphic) {
            auto& item = pending.front();item.graphic = std::make_unique<ZxxGraphic>(item.key, item.object);
        } else if (!pending.empty()) {
            static tbb::task_arena arena(std::max(4, tbb::this_task_arena::max_concurrency() / 2 - 2));
            arena.execute([&] {
                tbb::task_group group;
                for (size_t i=0;i<pending.size();++i) if (!pending[i].graphic) group.run([&,i] {
                    auto& item=pending[i];item.graphic=std::make_unique<ZxxGraphic>(item.key,item.object);
                });
                group.wait();
            });
        }
        for (auto& item : pending) ins.try_emplace(item.key, std::move(item.graphic));
        for (const auto& [key, graphic] : graphics.m_curr) if (graphic) {
            result.changed = true;
            result.staticChanged |= key.find(":static:") != std::string::npos;
            result.contentChanged |= graphic->affectsShaders;
        }
        result.changed |= matrices != loadedMatrixCarrierKeys;
        if(bool(matrixBatch)!=bool(loadedMatrixBatch))result.changed=true;
        if(matrixBatch && loadedMatrixBatch) {
            const auto& current=matrixBatch->matrices;const auto& previous=loadedMatrixBatch->matrices;
            if(current.size()!=previous.size())result.changed=true;
            else for(size_t i=0;i<current.size();++i)
                if(current[i].second->matrixName!=previous[i].second->matrixName){result.changed=true;break;}
        }
        loadedMatrixBatch=std::move(matrixBatch);
        loadedMatrixCarrierKeys = std::move(matrices);
        materialStates = std::move(nextMaterials);
        result.contentChanged |= objOrder != nextOrder;
        objOrder = std::move(nextOrder);
        // A previously clean duplicate may become the winning material again.
        std::map<std::string, std::string> winners;
        for (auto& [key, graphic] : graphics.m_next) {
            auto* material = std::get_if<DetMaterial>(&graphic->det);
            if (!material || !objOrder.count(key)) continue;
            auto [winner, inserted] = winners.emplace(material->mtlidkey, key);
            if (!inserted && objOrder.at(key) < objOrder.at(winner->second)) winner->second = key;
        }
        for (const auto& [name, key] : winners) if (!materialWinners.count(name) || materialWinners.at(name) != key) {
            std::get<DetMaterial>(graphics.m_next.at(key)->det).dirty = true;
            result.contentChanged = true;
        }
        materialWinners = std::move(winners);
        return result;
    }

    template<class Required, class Cache>
    bool has_dirty_material(const Required& required, const Cache& cache) const {
        for (const auto& [name, marks] : required) {
            const auto winner = materialWinners.find(name);
            if (winner == materialWinners.end()) {
                // A mesh can keep its binding after the last material node is removed.
                for (const auto mark : marks) {
                    const auto shader = cache.find(std::make_tuple(name, mark));
                    if (shader != cache.end() && shader->second && shader->second->fromMaterial) return true;
                }
                continue;
            }
            const auto graphic = graphics.m_curr.find(winner->second);
            if (graphic != graphics.m_curr.end() && std::get<DetMaterial>(graphic->second->det).dirty) return true;
        }
        return false;
    }

    bool load_materials(const std::vector<std::pair<std::string,zeno::IObject*>>& objects) {
        std::map<std::string,std::unique_ptr<ZxxGraphic>> next;
        std::map<std::string,MaterialState> states;
        std::map<std::string,int> order;
        std::map<std::string,std::string> winners;
        bool changed=false;
        for(const auto& [key,object]:objects)if(auto* material=dynamic_cast<zeno::MaterialObject*>(object)) {
            const auto owner=stable_object_key(key);
            auto signature=material->serialize();
            const auto previous=materialStates.find(owner);
            const bool dirty=previous==materialStates.end() || previous->second.signature!=signature;
            auto graphic=std::make_unique<ZxxGraphic>(key,material);
            std::get<DetMaterial>(graphic->det).dirty=dirty;changed|=dirty;
            states.emplace(owner,MaterialState{key,std::move(signature)});
            order.emplace(key,int(order.size()));
            winners.try_emplace(material->mtlidkey,key);
            next.emplace(key,std::move(graphic));
        }
        changed|=states.size()!=materialStates.size() || winners.size()!=materialWinners.size();
        for(const auto& [name,key]:winners) {
            const auto previous=materialWinners.find(name);
            if(previous==materialWinners.end() || stable_object_key(previous->second)!=stable_object_key(key)) {
                std::get<DetMaterial>(next.at(key)->det).dirty=true;changed=true;
            }
        }
        // Replace only material carriers. Geometry destructors unregister GPU
        // resources, so they must never participate in this insertion pass.
        for(auto it=graphics.m_curr.begin();it!=graphics.m_curr.end();)
            if(std::holds_alternative<DetMaterial>(it->second->det))it=graphics.m_curr.erase(it);
            else ++it;
        for(auto& [key,graphic]:next)graphics.m_curr.emplace(key,std::move(graphic));
        materialStates=std::move(states);objOrder=std::move(order);materialWinners=std::move(winners);
        return changed;
    }

    void load_matrix_objects(std::vector<std::shared_ptr<zeno::IObject>> matrixs) {
        std::unordered_map<std::string, std::shared_ptr<zeno::IObject>> map;
        for (auto i = 0; i < matrixs.size(); i++) {
            if (matrixs[i]->userData().get2<std::string>("ResourceType", "") != "Matrixes") {
                continue;
            }
            auto obj_name = matrixs[i]->userData().get2<std::string>("ObjectName", "");
            if (obj_name == "") {
                continue;
            }
            if (auto mat = std::dynamic_pointer_cast<zeno::PrimitiveObject>(matrixs[i])) {
                auto count = mat->verts->size() / 4;
                std::vector<m3r4c> matrix_list(count);
                std::copy_n((float*)mat->verts.data(), count * 12, (float*)matrix_list.data());
                defaultScene.load_matrix_list(obj_name, matrix_list, {});
                defaultScene.load_matrix_list_to_glm(obj_name, mat.get());
            }
            map[obj_name] = matrixs[i];
        }
        for (auto &[k, v]: graphics.m_curr) {
            if (auto* ptr = std::get_if<DetPrimitive>(&v->det)) {
                if (ptr == nullptr) {
                    continue;
                }
                if (ptr->primSp == nullptr) {
                    continue;
                }
                auto obj_name = ptr->primSp->userData().get2<std::string>("ObjectName", "");
                if (map.count(obj_name)) {
                    auto prim_ptr = std::dynamic_pointer_cast<zeno::PrimitiveObject>(map[obj_name]);
                    if (ptr->primSp->verts.size() == prim_ptr->verts.size()) {
                        ptr->primSp->verts = prim_ptr->verts;
                    }
                }
            }
        }

    }
};

static std::optional<glm::vec3> hitOnPlane(glm::vec3 ori, glm::vec3 dir, glm::vec3 n, glm::vec3 p) {
    auto t = glm::dot((p - ori), n) / glm::dot(dir, n);
    if (t > 0)
        return ori + dir * t;
    else
        return {};
}

// x, y from [0, 1]
static glm::vec3 screenPosToRayWS(float x, float y, float fov_degree, glm::vec2 res, glm::quat rot)  {
    x = (x - 0.5) * 2;
    y = (y - 0.5) * (-2);
    float v = std::tan(glm::radians(fov_degree) * 0.5f);
    float aspect = res.x / res.y;
    auto dir = glm::normalize(glm::vec3(v * x * aspect, v * y, -1));
    return rot * dir;
}

static std::optional<glm::vec3> get_proj_pos_on_plane(
        Json const &in_msg
        , float pos_x
        , float pos_y
        , zenovis::Camera *camera
        , glm::vec3 const & pivot
        , glm::vec3 const & plane_dir
) {
    float res_x = in_msg["Resolution"][0];
    float res_y = in_msg["Resolution"][1];
    auto ori = camera->getPos();
    auto fov_degree = camera->m_fov;
    auto rot = camera->m_rotation;
    glm::vec3 dir = screenPosToRayWS(
        pos_x / res_x
        , pos_y / res_y
        , fov_degree
        , {res_x, res_y}
        , rot
    );
    std::optional<glm::vec3> t = hitOnPlane(ori, dir, plane_dir, pivot);
    return t;
}
std::optional<glm::quat> rotate(glm::vec3 start_vec, glm::vec3 end_vec, glm::vec3 axis) {
    start_vec = glm::normalize(start_vec);
    end_vec = glm::normalize(end_vec);
    if (glm::length(start_vec - end_vec) < 0.0001) {
        return std::nullopt;
    }
    auto cross_vec = glm::cross(start_vec, end_vec);
    float direct = 1.0f;
    if (glm::dot(cross_vec, axis) < 0) {
        direct = -1.0f;
    }
    float angle = acos(glm::clamp(glm::dot(start_vec, end_vec), -1.0f, 1.0f));
    glm::quat q(glm::rotate(angle * direct, axis));
    return q;
}

static glm::vec2 pos_ws2ss(glm::vec3 pos_WS, glm::mat4 const &vp_mat, glm::vec2 resolution) {
    auto pivot_CS = vp_mat * glm::vec4(pos_WS, 1.0f);
    glm::vec2 pivot_SS = (pivot_CS / pivot_CS[3]);
    pivot_SS = pivot_SS * 0.5f + 0.5f;
    pivot_SS[1] = 1 - pivot_SS[1];
    pivot_SS = pivot_SS * resolution;
    return pivot_SS;
}
struct RenderEngineOptx : RenderEngine, zeno::disable_copy {
    std::unique_ptr<GraphicsManager> graphicsMan;
#ifdef OPTIX_BASE_GL
    std::unique_ptr<opengl::VAO> vao;
#endif
    Scene *scene;

    std::unordered_map<std::string, std::vector<OptixUtil::TexKey>> shader_tex_stat;

    bool lightNeedUpdate = true;
    bool meshNeedUpdate = true;
    bool matNeedUpdate = true;
    bool staticNeedUpdate = true;
    uint64_t resourceGeneration=0;
    bool placementNeedUpdate=false;
    std::map<std::string,std::string> waterShaderBindings;
    using SurfaceBinding = std::pair<std::string,std::string>;
    std::map<std::string,SurfaceBinding> megaSurfaceShaderBindings;
    bool hadWaterDescriptors = false;
    bool hadClusterDescriptors = false;
    SceneEditorMetadata editorMetadata;
    void refreshEditorDetails(bool staticSelection) {
        if(staticSelection) {
            editorMetadata.refreshDetails(true,defaultScene.static_scene_tree);
            return;
        }
        if(editorMetadata.refreshDetails(false,defaultScene.dynamic_scene_tree))
            defaultScene.dynamic_scene->from_json(defaultScene.dynamic_scene_tree);
    }
    void publishOutline(bool force=false) {
        if(auto message=editorMetadata.outline(defaultScene.lights_name,force))
            fun(message->dump());
    }
    bool dlssLightStateValid = false;
    bool dlssShowBackground = false;
    bool dlssTracking = false;
    std::map<std::string, std::vector<char>> dlssMaterialState;
    void outlineInit(Json const &in_msg) override {
//        zeno::log_error("MessageType: {}", in_msg.dump());
        if(in_msg["MessageType"]!="Init")
            refreshEditorDetails(in_msg["MessageType"]=="Select" && in_msg["Content"][0]=="StaticScene");
        if (in_msg["MessageType"] == "Init") {
            // Opening/reopening the panel explicitly requests the current tree,
            // even when playback has not changed its structure.
            publishOutline(true);
        }
        else if (in_msg["MessageType"] == "Focus") {
            auto const & link = defaultScene.cur_link;
            if (link.size() <= 1 || link[0] != "DynamicScene" || defaultScene.dynamic_scene == nullptr) {
                return;
            }
            std::vector<std::string> path = link;
            path.erase(path.begin());

            std::unordered_map<std::string, std::pair<glm::vec3, glm::vec3>> mesh_bbox;
            for (const auto &[key, value]: defaultScene.mesh_bbox) {
                mesh_bbox[key] = value;
            }
            std::unordered_map<std::string, std::vector<glm::mat4>> node_2_matrix;
            for (const auto &[key, value]: defaultScene.glm_matrix_map) {
                node_2_matrix[key] = value;
            }
            auto res = defaultScene.dynamic_scene->get_node_bbox(path, mesh_bbox, node_2_matrix);
            if (res.has_value()) {
                auto dist = glm::distance(res.value().first, res.value().second) * 2;
                auto center = (res.value().first + res.value().second) * 0.5f;
                scene->camera->focusCamera(center.x, center.y, center.z, dist);
            }
        }
        else if (in_msg["MessageType"] == "Select") {
            auto &link = in_msg["Content"];
            {
                std::string object_name = link.back();
                Json *json = nullptr;
                if (link[0] == "StaticScene") {
                    json = &defaultScene.static_scene_tree;
                }
                else {
                    json = &defaultScene.dynamic_scene_tree;
                }
                {
                    defaultScene.cur_link.clear();
                    for (auto i = 0; i < link.size(); i++) {
                        defaultScene.cur_link.emplace_back(link[i]);
                    }
                }
                Json &scene_tree = json->operator[]("scene_tree");
                Json &node_to_matrix = json->operator[]("node_to_matrix");
                glm::mat4 p_matrix = glm::mat4(1);
                glm::mat4 l_matrix = glm::mat4(1);
                for (auto idx = 1; idx < link.size(); idx++) {
                    auto &node_name = link[idx];
                    p_matrix = p_matrix * l_matrix;
                    if (defaultScene.modified_xfroms.count(node_name)) {
                        l_matrix = defaultScene.modified_xfroms[node_name];
                        continue;
                    }
                    auto matrix_node_json = scene_tree[node_name];
                    if (matrix_node_json.is_null()) {
                        break;
                    }
                    std::string matrix_name = matrix_node_json["matrix"];
                    auto mat_json = node_to_matrix[matrix_name][0];
                    for (auto i = 0; i < 4; i++) {
                        for (auto j = 0; j < 3; j++) {
                            int index = i * 3 + j;
                            l_matrix[i][j] = float(mat_json[index]);
                        }
                    }
                }
                defaultScene.cur_node = {object_name, l_matrix, p_matrix};
                {
                    Json message;
                    message["MessageType"] = "SetGizmoAxis";
                    auto g_mat = p_matrix * l_matrix;
                    message["r0"] = {g_mat[0][0], g_mat[0][1] , g_mat[0][2]};
                    message["r1"] = {g_mat[1][0], g_mat[1][1] , g_mat[1][2]};
                    message["r2"] = {g_mat[2][0], g_mat[2][1] , g_mat[2][2]};
                    message["t"]  = {g_mat[3][0], g_mat[3][1] , g_mat[3][2]};
                    fun(message.dump());
                }
            }
        }
        else if (in_msg["MessageType"] == "ResetNodeModify") {
            auto node_name = std::string(in_msg["NodeName"]);
            defaultScene.modified_xfroms.erase(node_name);
            std::string mat_name = node_name + "_m";
            std::vector<glm::mat4> matrixs = {glm::mat4(1)};
            if (defaultScene.dynamic_scene->node_to_matrix.count(mat_name)) {
                matrixs = defaultScene.dynamic_scene->node_to_matrix[mat_name];
                auto prim = defaultScene.dynamic_scene->mats_to_prim(mat_name, matrixs, false, "TotalChange");
                load_matrix_objects({prim});
            }
            if (defaultScene.cur_node.has_value()) {
                auto &[name, lmat, pmat] = defaultScene.cur_node.value();
                if (name == node_name) {
                    lmat = matrixs[0];
                    {
                        auto &[_name, _lmat, pmat] = defaultScene.cur_node.value();
                        Json message;
                        message["MessageType"] = "SetGizmoAxis";
                        auto g_mat = pmat * _lmat;
                        message["r0"] = {g_mat[0][0], g_mat[0][1] , g_mat[0][2]};
                        message["r1"] = {g_mat[1][0], g_mat[1][1] , g_mat[1][2]};
                        message["r2"] = {g_mat[2][0], g_mat[2][1] , g_mat[2][2]};
                        message["t"]  = {g_mat[3][0], g_mat[3][1] , g_mat[3][2]};
                        fun(message.dump());
                    }
                }
            }
        }
        else if (in_msg["MessageType"] == "Xform") {
            std::string mode = in_msg["Mode"];
            if (mode == "SkyRot") {
                auto selected_plane_dir_mapping = std::map<std::string, glm::vec3> {
                    {"X", {1, 0, 0}},
                    {"Y", {0, 1, 0}},
                    {"Z", {0, 0, 1}},
                };
                std::string axis = in_msg["Axis"];
                if (axis == "X" || axis == "Y" || axis == "Z") {
                    auto pivot = scene->camera->getPos() + scene->camera->get_lodfront() * 5.0f;
                    auto plane_dir = selected_plane_dir_mapping[axis];
                    auto rot_start = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["LastPos"][0])
                        , float(in_msg["LastPos"][1])
                        , scene->camera.get()
                        , pivot
                        , plane_dir
                    );
                    if (!rot_start.has_value()) {
                        return;
                    }
                    auto rot_end = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["CurPos"][0])
                        , float(in_msg["CurPos"][1])
                        , scene->camera.get()
                        , pivot
                        , plane_dir
                    );
                    if (!rot_end.has_value()) {
                        return;
                    }
                    auto start_vec = rot_start.value() - pivot;
                    auto end_vec = rot_end.value() - pivot;
                    auto rot_quat = rotate(start_vec, end_vec, plane_dir);
                    if (!rot_quat.has_value()) {
                        return;
                    }
                    glm::mat4 xform = glm::toMat4(rot_quat.value());
                    auto angle_degrees = 2.0f * std::acos(rot_quat.value().w);
                    glm::vec3 angle_vec = glm::vec3(0);
                    if (axis == "X") {
                        angle_vec[0] = angle_degrees * glm::sign(rot_quat.value().x) * (-1);
                    }
                    if (axis == "Y") {
                        angle_vec[1] = angle_degrees * glm::sign(rot_quat.value().y) * (-1);
                    }
                    if (axis == "Z") {
                        angle_vec[2] = angle_degrees * glm::sign(rot_quat.value().z) * (-1);
                    }
                    auto euler_angles = xinxinoptix::realtime_rotate_sky(angle_vec);
                    euler_angles = glm::degrees(euler_angles);
                    Json message;
                    message["MessageType"] = "SetHDRSky2";
                    message["Content"] = {
                        euler_angles[0],
                        euler_angles[1],
                        euler_angles[2],
                    };
                    fun(message.dump());

                    scene->drawOptions->needRefresh = true;
                    return;
                }
            }

//            zeno::log_info("Axis: {}", in_msg["Axis"]);
            if (!defaultScene.cur_node.has_value()) {
                return;
            }
            auto &[name, lmat, pmat] = defaultScene.cur_node.value();
            if (defaultScene.modified_xfroms.count(name) == 0) {
                defaultScene.modified_xfroms[name] = lmat;
            }
            auto g_mat = pmat * defaultScene.modified_xfroms[name];
            auto pivot = glm::vec3(g_mat * glm::vec4(0, 0, 0, 1));

            const auto x_axis = glm::vec3(1, 0, 0);
            const auto y_axis = glm::vec3(0, 1, 0);
            const auto z_axis = glm::vec3(0, 0, 1);

            bool is_local_space = in_msg["LocalSpace"];
            std::map<std::string, glm::vec3> axis_mapping = {
                {"X", {1, 0, 0}},
                {"Y", {0, 1, 0}},
                {"Z", {0, 0, 1}},
                {"XY", {1, 1, 0}},
                {"YZ", {0, 1, 1}},
                {"XZ", {1, 0, 1}},
                {"", {1, 1, 1}},
                {"XYZ", {1, 1, 1}},
            };

            glm::mat3 local_mat;
            local_mat[0] = glm::normalize(glm::vec3(g_mat[0]));
            local_mat[1] = glm::normalize(glm::vec3(g_mat[1]));
            local_mat[2] = glm::normalize(glm::vec3(g_mat[2]));

            std::optional<std::pair<std::string, glm::mat4>> result;
            if (mode == "RotateScreen" || (mode == "Rotate" && in_msg["Axis"]!="X" && in_msg["Axis"]!="Y" && in_msg["Axis"]!="Z") ) {
                glm::vec3 cam_pos = scene->camera->getPos();
                glm::vec3 cam_up = scene->camera->get_lodup();
                auto local_z = glm::normalize(cam_pos - pivot);
                auto local_x = glm::normalize(glm::cross(cam_up, local_z));
                auto local_y = glm::normalize(glm::cross(local_z, local_x));
                auto local_mat = glm::mat3(1);
                local_mat[0] = local_x;
                local_mat[1] = local_y;
                local_mat[2] = local_z;

                {
                    auto delta_x = float(in_msg["Delta"][0]);
                    auto delta_y = float(in_msg["Delta"][1]);
                    glm::mat4 xform = glm::rotate(glm::mat4(1.0f), glm::radians(delta_x * 0.5f), local_y);
                    xform = glm::rotate(xform, glm::radians(delta_y * 0.5f), local_x);
                    auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                    auto trans2local_inv = glm::inverse(trans2local);
                    g_mat = trans2local_inv * xform * trans2local * g_mat;
                    auto n_mat = glm::inverse(pmat) * g_mat;
                    result = {name, n_mat};
                }
            }
            else if (is_local_space && !(mode == "Translate" && (in_msg["Axis"] == "" || in_msg["Axis"] == "XYZ"))) {
//                zeno::log_info("Axis: {}", in_msg["Axis"]);
                if (mode == "Translate") {
                    std::map<std::string, glm::vec3> selected_plane_dir_mapping = {
                        {"X", {0, 0, 1}},
                        {"Y", {0, 0, 1}},
                        {"Z", {0, 1, 0}},
                        {"XY", {0, 0, 1}},
                        {"YZ", {1, 0, 0}},
                        {"XZ", {0, 1, 0}},
                    };
                    glm::vec3 selected_plane_dir = scene->camera->get_lodfront();
                    if (selected_plane_dir_mapping.count(in_msg["Axis"])) {
                        selected_plane_dir = selected_plane_dir_mapping[in_msg["Axis"]];
                    }
                    selected_plane_dir = local_mat * selected_plane_dir;
                    auto trans_start = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["LastPos"][0])
                        , float(in_msg["LastPos"][1])
                        , scene->camera.get()
                        , pivot
                        , selected_plane_dir
                    );
                    if (!trans_start.has_value()) {
                        return;
                    }
                    auto trans_end = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["CurPos"][0])
                        , float(in_msg["CurPos"][1])
                        , scene->camera.get()
                        , pivot
                        , selected_plane_dir
                    );
                    if (!trans_end.has_value()) {
                        return;
                    }
                    auto trans = trans_end.value() - trans_start.value();
                    glm::vec3 axis = axis_mapping.at(in_msg["Axis"]);
                    auto proj_trans = glm::vec3();
                    for (auto i = 0; i < 3; i++) {
                        if (axis[i]) {
                            auto temp_axis = glm::vec3();
                            temp_axis[i] = 1;
                            temp_axis = local_mat * temp_axis;
                            proj_trans += glm::dot(trans, temp_axis) * temp_axis;
                        }
                    }
                    glm::mat4 xform = glm::mat4(1);
                    xform = glm::translate(glm::mat4(1), proj_trans);
                    auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                    auto trans2local_inv = glm::inverse(trans2local);
                    g_mat = trans2local_inv * xform * trans2local * g_mat;
                    auto n_mat = glm::inverse(pmat) * g_mat;
                    result = {name, n_mat};
                }
                else if (mode == "Scale" || mode == "EasyScale") {
                    if (mode == "Scale" && in_msg["Axis"] == "") {
                        return;
                    }
                    auto vp = scene->camera->get_proj_matrix() * scene->camera->get_view_matrix();
                    auto resolution = glm::vec2(float(in_msg["Resolution"][0]), float(in_msg["Resolution"][1]));
                    auto pivot_SS = pos_ws2ss(pivot, vp, resolution);
                    glm::vec2 start_pos_SS = {float(in_msg["LastPos"][0]), float(in_msg["LastPos"][1])};
                    glm::vec2 end_pos_SS   = {float(in_msg["CurPos"][0]), float(in_msg["CurPos"][1])};
                    glm::vec3 axis = axis_mapping.at(in_msg["Axis"]);
                    if(in_msg["Axis"]==""||in_msg["Axis"]=="XYZ")
                        axis = {1,1,1};
                    auto start_len = glm::distance(pivot_SS, start_pos_SS);
                    if (start_len < 1) {
                        start_len = 1;
                    }
                    auto scale_size = glm::distance(pivot_SS, end_pos_SS) / start_len;
                    glm::vec3 scale(1.0f);
                    for (int i = 0; i < 3; i++) {
                        if (axis[i] == 1) {
                            scale[i] = std::max(scale_size, 0.1f);
                        }
                    }
                    glm::mat4 xform = glm::mat4(1);
                    xform = glm::scale(glm::mat4(1), scale);
                    auto n_mat = defaultScene.modified_xfroms[name] * xform;
                    result = {name, n_mat};
                }
                else if (mode == "Rotate") {
                    std::map<std::string, glm::vec3> selected_plane_dir_mapping = {
                        {"X", glm::vec3(1, 0, 0)},
                        {"Y", glm::vec3(0, 1, 0)},
                        {"Z", glm::vec3(0, 0, 1)},
                    };
                    std::string axis = in_msg["Axis"];
                    if (axis == "X" || axis == "Y" || axis == "Z") {
                        auto plane_dir = local_mat * selected_plane_dir_mapping[axis];
                        auto rot_start = get_proj_pos_on_plane(
                                in_msg, float(in_msg["LastPos"][0]), float(in_msg["LastPos"][1]), scene->camera.get(),
                                pivot, plane_dir
                        );
                        if (!rot_start.has_value()) {
                            return;
                        }
                        auto rot_end = get_proj_pos_on_plane(
                                in_msg, float(in_msg["CurPos"][0]), float(in_msg["CurPos"][1]), scene->camera.get(),
                                pivot, plane_dir
                        );
                        if (!rot_end.has_value()) {
                            return;
                        }
                        auto start_vec = rot_start.value() - pivot;
                        auto end_vec = rot_end.value() - pivot;
                        auto rot_quat = rotate(start_vec, end_vec, plane_dir);
                        if (!rot_quat.has_value()) {
                            return;
                        }
                        glm::mat4 xform = glm::toMat4(rot_quat.value());
                        auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                        auto trans2local_inv = glm::inverse(trans2local);
                        g_mat = trans2local_inv * xform * trans2local * g_mat;
                        auto n_mat = glm::inverse(pmat) * g_mat;
                        result = {name, n_mat};
                    }
                }
            }
            else {
                if (mode == "Translate") {
                    std::map<std::string, glm::vec3> selected_plane_dir_mapping = {
                        {"X", {0, 0, 1}},
                        {"Y", {0, 0, 1}},
                        {"Z", {0, 1, 0}},
                        {"XY", {0, 0, 1}},
                        {"YZ", {1, 0, 0}},
                        {"XZ", {0, 1, 0}},
                    };
                    glm::vec3 selected_plane_dir = scene->camera->get_lodfront();
                    if (selected_plane_dir_mapping.count(in_msg["Axis"])) {
                        selected_plane_dir = selected_plane_dir_mapping[in_msg["Axis"]];
                    }
                    auto trans_start = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["LastPos"][0])
                        , float(in_msg["LastPos"][1])
                        , scene->camera.get()
                        , pivot
                        , selected_plane_dir
                    );
                    if (!trans_start.has_value()) {
                        return;
                    }
                    auto trans_end = get_proj_pos_on_plane(
                        in_msg
                        , float(in_msg["CurPos"][0])
                        , float(in_msg["CurPos"][1])
                        , scene->camera.get()
                        , pivot
                        , selected_plane_dir
                    );
                    if (!trans_end.has_value()) {
                        return;
                    }
                    auto trans = trans_end.value() - trans_start.value();
                    glm::vec3 axis = axis_mapping.at(in_msg["Axis"]);
                    trans *= axis;
                    glm::mat4 xform = glm::mat4(1);
                    xform = glm::translate(glm::mat4(1), trans);
                    auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                    auto trans2local_inv = glm::inverse(trans2local);
                    g_mat = trans2local_inv * xform * trans2local * g_mat;
                    auto n_mat = glm::inverse(pmat) * g_mat;
                    result = {name, n_mat};
                }
                else if (mode == "Scale" || mode == "EasyScale") {
                    if (mode == "Scale" && in_msg["Axis"] == "") {
                        return;
                    }
                    auto vp = scene->camera->get_proj_matrix() * scene->camera->get_view_matrix();
                    auto resolution = glm::vec2(float(in_msg["Resolution"][0]), float(in_msg["Resolution"][1]));
                    auto pivot_SS = pos_ws2ss(pivot, vp, resolution);
                    glm::vec2 start_pos_SS = {float(in_msg["LastPos"][0]), float(in_msg["LastPos"][1])};
                    glm::vec2 end_pos_SS   = {float(in_msg["CurPos"][0]), float(in_msg["CurPos"][1])};
                    glm::vec3 axis = axis_mapping.at(in_msg["Axis"]);
                    auto start_len = glm::distance(pivot_SS, start_pos_SS);
                    if (start_len < 1) {
                        start_len = 1;
                    }
                    auto scale_size = glm::distance(pivot_SS, end_pos_SS) / start_len;
                    glm::vec3 scale(1.0f);
                    for (int i = 0; i < 3; i++) {
                        if (axis[i] == 1) {
                            scale[i] = std::max(scale_size, 0.1f);
                        }
                    }
                    glm::mat4 xform = glm::mat4(1);
                    xform = glm::scale(glm::mat4(1), scale);
                    auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                    auto trans2local_inv = glm::inverse(trans2local);
                    g_mat = trans2local_inv * xform * trans2local * g_mat;
                    auto n_mat = glm::inverse(pmat) * g_mat;
                    result = {name, n_mat};
                }
                else if (mode == "Rotate") {
                    std::map<std::string, glm::vec3> selected_plane_dir_mapping = {
                        {"X", {1, 0, 0}},
                        {"Y", {0, 1, 0}},
                        {"Z", {0, 0, 1}},
                    };
                    std::string axis = in_msg["Axis"];
                    if (axis == "X" || axis == "Y" || axis == "Z") {
                        auto plane_dir = selected_plane_dir_mapping[axis];
                        auto rot_start = get_proj_pos_on_plane(
                            in_msg
                            , float(in_msg["LastPos"][0])
                            , float(in_msg["LastPos"][1])
                            , scene->camera.get()
                            , pivot
                            , plane_dir
                        );
                        if (!rot_start.has_value()) {
                            return;
                        }
                        auto rot_end = get_proj_pos_on_plane(
                            in_msg
                            , float(in_msg["CurPos"][0])
                            , float(in_msg["CurPos"][1])
                            , scene->camera.get()
                            , pivot
                            , plane_dir
                        );
                        if (!rot_end.has_value()) {
                            return;
                        }
                        auto start_vec = rot_start.value() - pivot;
                        auto end_vec = rot_end.value() - pivot;
                        auto rot_quat = rotate(start_vec, end_vec, plane_dir);
                        if (!rot_quat.has_value()) {
                            return;
                        }
                        glm::mat4 xform = glm::toMat4(rot_quat.value());
                        auto trans2local = glm::translate(glm::mat4(1), glm::vec3(-pivot));
                        auto trans2local_inv = glm::inverse(trans2local);
                        g_mat = trans2local_inv * xform * trans2local * g_mat;
                        auto n_mat = glm::inverse(pmat) * g_mat;
                        result = {name, n_mat};
                    }
                }
            }

            if (result.has_value()) {
                std::string name = result.value().first;
                glm::mat4 n_mat = result.value().second;
                defaultScene.modified_xfroms[name] = n_mat;
                auto mat_prim = std::make_shared<zeno::PrimitiveObject>();
                mat_prim->verts.resize(4);
                mat_prim->verts[0][0] = n_mat[0][0];
                mat_prim->verts[0][1] = n_mat[1][0];
                mat_prim->verts[0][2] = n_mat[2][0];
                mat_prim->verts[1][0] = n_mat[3][0];
                mat_prim->verts[1][1] = n_mat[0][1];
                mat_prim->verts[1][2] = n_mat[1][1];
                mat_prim->verts[2][0] = n_mat[2][1];
                mat_prim->verts[2][1] = n_mat[3][1];
                mat_prim->verts[2][2] = n_mat[0][2];
                mat_prim->verts[3][0] = n_mat[1][2];
                mat_prim->verts[3][1] = n_mat[2][2];
                mat_prim->verts[3][2] = n_mat[3][2];

                mat_prim->userData().set2("ResourceType", std::string("Matrixes"));
                mat_prim->userData().set2("ObjectName", name+"_m");
                load_matrix_objects({mat_prim});
                {
                    Json xform_json;
                    xform_json["MessageType"] = "SetNodeXform";
                    xform_json["Mode"] = "Set";
                    xform_json["NodeKey"] = defaultScene.dynamic_scene_tree["node_key"];
                    xform_json["NodeName"] = name;
                    xform_json["r0"] = {n_mat[0][0], n_mat[0][1] , n_mat[0][2]};
                    xform_json["r1"] = {n_mat[1][0], n_mat[1][1] , n_mat[1][2]};
                    xform_json["r2"] = {n_mat[2][0], n_mat[2][1] , n_mat[2][2]};
                    xform_json["t"]  = {n_mat[3][0], n_mat[3][1] , n_mat[3][2]};
                    fun(xform_json.dump());
                }
                {
                    auto &[_name, _lmat, pmat] = defaultScene.cur_node.value();
                    auto l_matrix = result.value().second;
                    Json message;
                    message["MessageType"] = "SetGizmoAxis";
                    auto g_mat = pmat * l_matrix;
                    message["r0"] = {g_mat[0][0], g_mat[0][1] , g_mat[0][2]};
                    message["r1"] = {g_mat[1][0], g_mat[1][1] , g_mat[1][2]};
                    message["r2"] = {g_mat[2][0], g_mat[2][1] , g_mat[2][2]};
                    message["t"]  = {g_mat[3][0], g_mat[3][1] , g_mat[3][2]};
                    fun(message.dump());
                }
            }
        }
        else if (in_msg["MessageType"] == "NeedSetSceneXform") {
            Json message;
            message["MessageType"] = "SetSceneXform";
            message["NodeKey"] = defaultScene.dynamic_scene_tree["node_key"];
            Json matrixs;
            for (const auto &[id, mat]: defaultScene.modified_xfroms) {
                Json matrix;
                for (auto i = 0; i < 4; i++) {
                    for (auto j = 0; j < 3; j++) {
                        matrix.push_back(mat[i][j]);
                    }
                }
                matrixs[id] = matrix;
            }
            message["Matrixs"] = matrixs;
            if (defaultScene.modified_xfroms.size()) {
				fun(message.dump());
            }
        }
        else if (in_msg["MessageType"] == "XformPanelInit") {
            Json message;
            message["MessageType"] = "XformPanelInitFeedback";
            Json matrixs;
            for (const auto &[id, mat]: defaultScene.modified_xfroms) {
                Json matrix;
                for (auto i = 0; i < 4; i++) {
                    for (auto j = 0; j < 3; j++) {
                        matrix.push_back(mat[i][j]);
                    }
                }
                matrixs[id] = Json::array();
                matrixs[id].push_back(matrix);
            }
            message["Matrixs"] = matrixs;
            fun(message.dump());
        }
    }
	void showBackground(bool bShow) override {
		xinxinoptix::show_background(bShow);
	}
    void getClickedPos(float x, float y, std::function<void(glm::vec3)> cbClickPosSig) override {
        xinxinoptix::get_click_pos(x, y, cbClickPosSig);
    }
    void getClickedId(float x, float y, std::function<void(std::tuple<std::string, std::string, uint32_t>)> cbClickIdSig) override {
        xinxinoptix::get_click_id(x, y, cbClickIdSig);
    }

    auto setupState() {
        return std::tuple{
            opengl::scopeGLEnable(GL_BLEND, false),
            opengl::scopeGLEnable(GL_DEPTH_TEST, false),
            opengl::scopeGLEnable(GL_MULTISAMPLE, false),
        };
    }

    explicit RenderEngineOptx(Scene *scene_) : scene(scene_) {
        zeno::log_info("OptiX Render Engine started...");
#ifdef OPTIX_BASE_GL
        auto guard = setupState();
#endif

        graphicsMan = std::make_unique<GraphicsManager>(scene);

#ifdef OPTIX_BASE_GL
        vao = std::make_unique<opengl::VAO>();
#endif

        char *argv[] = {nullptr};
        xinxinoptix::optixinit(std::size(argv), argv);
    }
    void load_matrix_objects(std::vector<std::shared_ptr<zeno::IObject>> matrixs) override {
        if (matrixs.empty()) {
            return;
        }
        graphicsMan->load_matrix_objects(matrixs);
        meshNeedUpdate = true;
        scene->drawOptions->needRefresh = true;
    };

    void update_json(std::vector<std::pair<std::string, zeno::IObject *>> const &objs) {
        for (auto const&[key, obj]: objs) {
            if (obj == nullptr)continue;
            auto &ud = obj->userData();
            if (ud.get2<std::string>("ResourceType", "") == "SceneTree") {
                const auto type=ud.get2<std::string>("SceneTreeType", "");
                if(type!="static" && type!="dynamic")continue;
                const auto content=ud.get<zeno::StringObject>("json");
                const auto* prepared=dynamic_cast<const zeno::PreparedSceneTree*>(obj);
                editorMetadata.stage(type=="static",content->get(),key,prepared?prepared->topology:nullptr);
            }
        }
    }


    void replace_with_modified_matrix() {
        if (defaultScene.modified_xfroms.empty()) {
            return;
        }
        std::vector<std::shared_ptr<zeno::IObject>> mat_prims;
        for (auto const&[name, n_mat]: defaultScene.modified_xfroms) {
            auto mat_prim = std::make_shared<zeno::PrimitiveObject>();
            mat_prim->verts.resize(4);
            mat_prim->verts[0][0] = n_mat[0][0];
            mat_prim->verts[0][1] = n_mat[1][0];
            mat_prim->verts[0][2] = n_mat[2][0];
            mat_prim->verts[1][0] = n_mat[3][0];
            mat_prim->verts[1][1] = n_mat[0][1];
            mat_prim->verts[1][2] = n_mat[1][1];
            mat_prim->verts[2][0] = n_mat[2][1];
            mat_prim->verts[2][1] = n_mat[3][1];
            mat_prim->verts[2][2] = n_mat[0][2];
            mat_prim->verts[3][0] = n_mat[1][2];
            mat_prim->verts[3][1] = n_mat[2][2];
            mat_prim->verts[3][2] = n_mat[3][2];

            mat_prim->userData().set2("ResourceType", std::string("Matrixes"));
            mat_prim->userData().set2("ObjectName", name+"_m");
            mat_prims.push_back(mat_prim);
        }
        load_matrix_objects(mat_prims);
    }


    bool updateResourceChanges(const SceneChanges& changes) {
        const unsigned allowed=(1u<<SceneChanges::Transform)|(1u<<SceneChanges::Camera)|
            (1u<<SceneChanges::Metadata)|(1u<<SceneChanges::Hierarchy)|(1u<<SceneChanges::Water)|
            (1u<<SceneChanges::Material)|(1u<<SceneChanges::Light)|(1u<<SceneChanges::MegaSurface);
        if(!resourceGeneration || changes.generation!=resourceGeneration+1 || (changes.mask&~allowed) ||
            lightNeedUpdate || meshNeedUpdate || matNeedUpdate || staticNeedUpdate ||
            scene->objectsMan->needUpdateLight || scene->drawOptions->updateMatlOnly || scene->drawOptions->updateLightCameraOnly)
            return false;
        // A removed matrix/camera needs ordinary winner and visibility handling.
        // Water replacement is safe only when the named material stays bound.
        for(const auto& change:changes.removed)
            if(change.kind!=SceneChanges::Metadata && change.kind!=SceneChanges::Water && change.kind!=SceneChanges::Hierarchy &&
               change.kind!=SceneChanges::Camera && change.kind!=SceneChanges::Material && change.kind!=SceneChanges::Light && change.kind!=SceneChanges::MegaSurface)
                return false;
        // Real-time light producers can update the same carrier in place.
        if(graphicsMan->need_update_light(scene->objectsMan->lightObjects,false))return false;
        std::set<std::string> materialOwners;
        for(const auto& change:changes.changed)if(change.kind==SceneChanges::Material) {
            const auto owner=GraphicsManager::stable_object_key(change.key);
            const auto previous=graphicsMan->materialStates.find(owner);
            if(previous==graphicsMan->materialStates.end())return false;
            auto* material=static_cast<zeno::MaterialObject*>(change.object);
            if(material->userData().get2<std::string>("stamp-change","TotalChange")!="UnChanged" &&
               material->serialize()!=previous->second.signature)return false;
            materialOwners.insert(owner);
        }
        for(const auto& change:changes.removed)if(change.kind==SceneChanges::Material &&
            !materialOwners.count(GraphicsManager::stable_object_key(change.key)))return false;
        std::map<std::string,std::string> waterBindings=waterShaderBindings;
        if(changes.mask&(1u<<SceneChanges::MegaSurface)) {
            if(changes.counts[SceneChanges::MegaSurface]!=defaultScene.megaSurfaceSettings.size())return false;
            for(const auto& change:changes.changed)if(change.kind==SceneChanges::MegaSurface) {
                const auto& ud=change.object->userData();auto material=ud.get2<std::string>("mtlid","");if(material.empty())material=ud.get2<std::string>("Material_0","");
                const auto name=ud.get2<std::string>("ObjectName",GraphicsManager::stable_object_key(change.key));
                const auto previous=megaSurfaceShaderBindings.find(name);
                if(previous==megaSurfaceShaderBindings.end() ||
                   previous->second!=SurfaceBinding{material,ud.get2<std::string>("terrainMaterial","")})return false;
            }
        }
        if(changes.mask&(1u<<SceneChanges::Water)) {
            if(changes.counts[SceneChanges::Water]!=defaultScene.waterSettings.size()+defaultScene.weatherFields.size())return false;
            for(const auto& change:changes.changed)if(change.kind==SceneChanges::Water) {
                const auto& ud=change.object->userData();
                if(ud.get2<std::string>("ResourceType","")=="Precipitation")continue;
                auto material=ud.get2<std::string>("mtlid","");
                if(material.empty())material=ud.get2<std::string>("Material_0","");
                const auto name=ud.get2<std::string>("ObjectName",GraphicsManager::stable_object_key(change.key));
                const auto previous=waterBindings.find(name);
                if(previous==waterBindings.end() || previous->second!=material)return false;
            }
        }
        zeno::CameraObject* staticCamera=nullptr;zeno::CameraObject* dynamicCamera=nullptr;
        for(const auto& change:changes.changed) {
            if(change.kind==SceneChanges::Camera) {
                auto* camera=static_cast<zeno::CameraObject*>(change.object);
                if(change.key.find(":static:")!=std::string::npos)staticCamera=camera;else dynamicCamera=camera;
            }
            if(change.kind==SceneChanges::Transform)if(auto* batch=dynamic_cast<zeno::PreparedMatrixBatch*>(change.object)) {
                const auto& previous=graphicsMan->loadedMatrixBatch;
                if(!previous || previous->matrices.size()!=batch->matrices.size())return false;
                for(size_t i=0;i<batch->matrices.size();++i)
                    if(previous->matrices[i].second->matrixName!=batch->matrices[i].second->matrixName)return false;
            }
        }
        if((changes.mask&(1u<<SceneChanges::Camera)) && !staticCamera && !dynamicCamera)return false;
        xinxinoptix::optixBeginFrame();
        for(const auto& change:changes.changed)if(change.kind==SceneChanges::Hierarchy)
            defaultScene.preload_scene(change.object->userData().get2<std::string>("Scene",""));
        const auto registered=defaultScene.finalizeSceneRegistration();
        if(registered.bindings) {
            // Registration has already consumed this publication. Preserve its
            // dirty state when the ordinary content path takes over below.
            meshNeedUpdate=true;matNeedUpdate=true;return false;
        }
        placementNeedUpdate|=registered.scene || registered.matrices;
        std::vector<std::pair<std::string,zeno::IObject*>> metadata;
        for(const auto& change:changes.changed) {
            if(change.kind==SceneChanges::Metadata)metadata.emplace_back(change.key,change.object);
            else if(change.kind==SceneChanges::Transform) {
                if(auto* batch=dynamic_cast<zeno::PreparedMatrixBatch*>(change.object)) {
                    for(const auto& [key,matrix]:batch->matrices)if(!matrix->unchanged)
                        placementNeedUpdate|=defaultScene.load_matrix_primitive(matrix->matrixName,matrix.get());
                    graphicsMan->loadedMatrixBatch=std::static_pointer_cast<zeno::PreparedMatrixBatch>(
                        scene->objectsMan->objects.m_curr.m_curr.at(change.key));
                } else {
                    auto* matrix=dynamic_cast<zeno::PrimitiveObject*>(change.object);
                    if(!matrix)return false;
                    placementNeedUpdate|=defaultScene.load_matrix_primitive(matrix->userData().get2<std::string>("ObjectName",change.key),matrix);
                }
            } else if(change.kind==SceneChanges::Water || change.kind==SceneChanges::MegaSurface) {
                graphicsMan->graphics.m_curr[change.key]=std::make_unique<GraphicsManager::ZxxGraphic>(change.key,change.object);
            }
        }
        if(auto* camera=dynamicCamera?dynamicCamera:staticCamera)graphicsMan->apply_camera(camera);
        for(const auto& change:changes.removed)if(change.kind==SceneChanges::Water || change.kind==SceneChanges::Camera || change.kind==SceneChanges::MegaSurface)
            graphicsMan->graphics.m_curr.erase(change.key);
        update_json(metadata);
        defaultScene.finalizeClusterAssetRegistration();defaultScene.finalizeMegaSurfaceRegistration();defaultScene.finalizeWaterRegistration();
        if(!defaultScene.modified_xfroms.empty()) {
            replace_with_modified_matrix();placementNeedUpdate=true;
        }
        publishOutline();
        return true;
    }

    void update() override {
        const auto& changes=scene->objectsMan->changes;
        const zeno::scope_exit commit([&]{resourceGeneration=changes.generation;});
        auto& dlssUserData=zeno::getSession().userData();
        const auto* dlssBackend=std::getenv("ZENO_OPTIX_DENOISER");
        dlssTracking=scene->drawOptions->denoise && (dlssUserData.get2<bool>("optix-dlss",false) ||
            (dlssBackend && std::string_view(dlssBackend)=="dlss"));
        const bool background=dlssUserData.get2<bool>("optix_show_background",false);
        if(dlssTracking && (!dlssLightStateValid || background!=dlssShowBackground))
            xinxinoptix::resetDlssHistory();
        dlssLightStateValid=dlssTracking;
        dlssShowBackground=background;
        if(scene->drawOptions->updateMatlOnly) {
            if(changes.changed.empty() && changes.removed.empty())return;
            const auto objects=scene->objectsMan->pairs();
            xinxinoptix::optixBeginFrame();
            const bool changed=graphicsMan->load_materials(objects);
            const bool uniforms=std::any_of(changes.changed.begin(),changes.changed.end(),[](const auto& resource) {
                return resource.object && resource.object->userData().get2<int>("ShaderUniforms",0)!=0;
            });
            if(uniforms)graphicsMan->load_shader_uniforms(objects);
            matNeedUpdate|=changed;
            if(changed || uniforms) {
                scene->drawOptions->needRefresh=true;
                xinxinoptix::resetDlssHistory();
            }
            return;
        }
        if(updateResourceChanges(changes))return;
        const auto registeredObjects=scene->objectsMan->pairs();
        unsigned int clusterDescriptors=0;
        unsigned int waterDescriptors=0;
        for(const auto& [key,object]:registeredObjects) {
            const auto* primitive=dynamic_cast<const zeno::PrimitiveObject*>(object);
            if(!primitive)continue;
            const auto resource=primitive->userData().get2<std::string>("ResourceType","");
            if(resource=="WaterSurface")++waterDescriptors;
            else if(resource=="ClusterAsset" && ++clusterDescriptors>1) {
                const char* message="This OptiX scene supports one MegaGeometryAsset resource; instance that resource through its scene-node transforms, or combine meshes in its source asset.";
                zeno::log_error("{}",message);throw std::runtime_error(message);
            }
        }
        std::map<std::string,std::string> nextWaterShaderBindings;
        std::map<std::string,SurfaceBinding> nextMegaSurfaceShaderBindings;
        for(const auto& [key,object]:registeredObjects) {
            const auto* primitive=dynamic_cast<const zeno::PrimitiveObject*>(object);
            if(primitive && primitive->userData().get2<std::string>("ResourceType","")=="MegaGeometrySurface") {
                const auto& ud=primitive->userData();auto material=ud.get2<std::string>("mtlid","");if(material.empty())material=ud.get2<std::string>("Material_0","");
                nextMegaSurfaceShaderBindings[ud.get2<std::string>("ObjectName",GraphicsManager::stable_object_key(key))]=
                    {material,ud.get2<std::string>("terrainMaterial","")};
            }
            if(!primitive || primitive->userData().get2<std::string>("ResourceType","")!="WaterSurface")continue;
            const auto& ud=primitive->userData();auto material=ud.get2<std::string>("mtlid","");
            if(material.empty())material=ud.get2<std::string>("Material_0","");
            nextWaterShaderBindings[ud.get2<std::string>("ObjectName",GraphicsManager::stable_object_key(key))]=std::move(material);
        }
        const bool megaShaderChanged=(hadWaterDescriptors!=(waterDescriptors!=0)) ||
            (hadClusterDescriptors!=(clusterDescriptors!=0)) || waterShaderBindings!=nextWaterShaderBindings || megaSurfaceShaderBindings!=nextMegaSurfaceShaderBindings;
        megaSurfaceShaderBindings=std::move(nextMegaSurfaceShaderBindings);
        waterShaderBindings=std::move(nextWaterShaderBindings);hadClusterDescriptors=clusterDescriptors!=0;
        hadWaterDescriptors=waterDescriptors!=0;
        xinxinoptix::optixBeginFrame();
//        zeno::log_error("update");
        update_json(registeredObjects);

        const bool lightContentsChanged=graphicsMan->need_update_light(scene->objectsMan->lightObjects);
        if(dlssTracking && lightContentsChanged)xinxinoptix::resetDlssHistory();
        if(lightContentsChanged
            || scene->objectsMan->needUpdateLight)
        {
            defaultScene.lights_name = graphicsMan->load_light_objects(scene->objectsMan->lightObjects);
            lightNeedUpdate = true;
            matNeedUpdate = true;
            scene->objectsMan->needUpdateLight = false;
            scene->drawOptions->needRefresh = true;
        }

        if (scene->objectsMan->objects.size()) {
            Json message;
            message["MessageType"] = "XformPanelInitFeedback";
            message["Matrixs"] = Json::object();
            fun(message.dump());
        }

        const auto loaded = graphicsMan->load_objects(registeredObjects);
        const auto registered = defaultScene.finalizeSceneRegistration();
        defaultScene.finalizeClusterAssetRegistration();
        defaultScene.finalizeMegaSurfaceRegistration();
        defaultScene.finalizeWaterRegistration();
        staticNeedUpdate |= loaded.staticChanged;
        meshNeedUpdate |= loaded.changed || registered.scene || registered.matrices;
        const bool contentChanged = loaded.contentChanged || registered.bindings;
        matNeedUpdate |= megaShaderChanged;
        if (contentChanged && !matNeedUpdate) {
            OptixScene::GeometryShaderSet geometryShaders;
            const auto shaderNames = defaultScene.prepareShaderSet(&geometryShaders);
            matNeedUpdate = shaderNames != required_shader_names || geometryShaders != required_geometry_shaders ||
                graphicsMan->has_dirty_material(required_shader_names, cached_shaders);
        }
        if (scene->drawOptions->updateMatlOnly)
        {
            lightNeedUpdate = meshNeedUpdate = false;
            matNeedUpdate = true;
        }
        if (scene->drawOptions->updateLightCameraOnly)
        {
            lightNeedUpdate = true;
            matNeedUpdate = true;
            meshNeedUpdate = false;
        }
        if (contentChanged) graphicsMan->load_shader_uniforms(registeredObjects);
        replace_with_modified_matrix();

        publishOutline();
    }

#define MY_CAM_ID(cam) cam.m_nx, cam.m_ny, cam.zOptixCameraSettingInfo.renderRatio, cam.m_rotation, cam.m_pos, cam.m_fov, cam.focalPlaneDistance, cam.m_aperture
#define MY_SIZE_ID(cam) cam.m_nx, cam.m_ny
    std::optional<decltype(std::tuple{MY_CAM_ID(std::declval<Camera>())})> oldcamid;
    std::optional<decltype(std::tuple{MY_SIZE_ID(std::declval<Camera>())})> oldsizeid;

    struct ShaderTemplateInfo {
        const std::string name;

        bool ensured = false;
        std::string shadtmpl {};
        std::string_view commontpl {};
        std::pair<std::string_view, std::string_view> shadtpl2;
    };

    ShaderTemplateInfo _default_callable_template {
        "CallableDefault.cu", false, {}, {}, {}
    };
    ShaderTemplateInfo _volume_callable_template {
        "CallableVolume.cu", false, {}, {}, {}
    };
    ShaderTemplateInfo _default_shader_template {
        "DeflMatShader.cu", false, {}, {}, {}
    };
    ShaderTemplateInfo _volume_shader_template {
        "volume.cu", false, {}, {}, {}
    };

    ShaderTemplateInfo _light_shader_template {
        "Light.cu", false, {}, {}, {}
    };

    std::map<std::string, std::set<ShaderMark>> required_shader_names;
    OptixScene::GeometryShaderSet required_geometry_shaders;
    tsl::ordered_map<shader_key_t, std::shared_ptr<ShaderPrepared>, ByShaderKey> cached_shaders{};

    void ensure_shadtmpl(ShaderTemplateInfo &_template) 
    {
        if (_template.ensured) return;

        _template.shadtmpl = sutil::lookupIncFile(_template.name.c_str());

        std::string_view tplsv = _template.shadtmpl;
        std::string_view tmpcommon = "//COMMON_CODE";
        auto pcommon = tplsv.find(tmpcommon);
        auto pcomend = pcommon;
        if(pcommon != std::string::npos)
        {
            pcomend = pcommon + tmpcommon.size();
            _template.commontpl = tplsv.substr(0, pcommon);
        }
        else{
            return;
            throw std::runtime_error("cannot find stub COMMON_CODE in shader template");
        }
        std::string_view tmplstub0 = "//GENERATED_BEGIN_MARK";
        std::string_view tmplstub1 = "//GENERATED_END_MARK";
        if (auto p0 = tplsv.find(tmplstub0); p0 != std::string::npos) {
            auto q0 = p0 + tmplstub0.size();
            if (auto p1 = tplsv.find(tmplstub1, q0); p1 != std::string::npos) {
                auto q1 = p1 + tmplstub1.size();
                _template.shadtpl2 = {tplsv.substr(pcomend, p0-pcomend), tplsv.substr(q1)};
            } else {
                throw std::runtime_error("cannot find stub GENERATED_END_MARK in shader template");
            }
        } else {
            throw std::runtime_error("cannot find stub GENERATED_BEGIN_MARK in shader template");
        }
        
        _template.ensured = true;
    }

    void draw(bool _) override {
        xinxinoptix::optixBeginFrame();
        //std::cout<<"in draw()"<<std::endl;
#ifdef OPTIX_BASE_GL
        auto guard = setupState();
#endif
        auto const &cam = *scene->camera;
        auto const &opt = *scene->drawOptions;

        // Fixed viewport presets specify actual render pixels during interaction.
        const int renderRatio = zeno::getSession().userData().has("optix_image_path") ? 1 :
            (opt.simpleRender && !cam.is_locked_window() ? std::max(cam.zOptixCameraSettingInfo.renderRatio, 1) : 1);
        const int renderWidth = std::max(cam.m_nx / renderRatio, 1);
        const int renderHeight = std::max(cam.m_ny / renderRatio, 1);
        bool sizeNeedUpdate = false;
        {
            std::tuple newsizeid{renderWidth, renderHeight};
            if (!oldsizeid || *oldsizeid != newsizeid)
                sizeNeedUpdate = true;
            oldsizeid = newsizeid;
        }

        bool camNeedUpdate = false;
        {
            std::tuple newcamid{MY_CAM_ID(cam)};
            if (!oldcamid || *oldcamid != newcamid)
                camNeedUpdate = true;
            oldcamid = newcamid;
        }
        if(scene->drawOptions->needRefresh){
            camNeedUpdate = true;
            scene->drawOptions->needRefresh = false;
        }


        // Preserve the viewport target when interaction renders fewer input pixels.
        zeno::getSession().userData().set2("optix-dlss-output-width", cam.m_nx);
        zeno::getSession().userData().set2("optix-dlss-output-height", cam.m_ny);
        if (sizeNeedUpdate) {
            zeno::log_debug("[zeno-optix] updating resolution");
            xinxinoptix::set_window_size(renderWidth, renderHeight);
        }
        if (const char* timing = std::getenv("ZENO_OPTIX_RENDER_TIMING"); timing && timing[0] == '1')
            zeno::log_info("OptiX camera: changed={}, resized={}, pos={},{},{}, simple={}",
                camNeedUpdate, sizeNeedUpdate, cam.m_pos.x, cam.m_pos.y, cam.m_pos.z, opt.simpleRender);

        if (sizeNeedUpdate || camNeedUpdate) {
            zeno::log_debug("[zeno-optix] updating camera");
            auto lodright = cam.m_rotation * glm::vec3(1, 0, 0);
            auto lodup = cam.m_rotation * glm::vec3(0, 1, 0);
            auto lodfront = cam.m_rotation * glm::vec3(0, 0, -1);

            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_int_distribution<unsigned int> dis(std::numeric_limits<unsigned int>::min(), std::numeric_limits<unsigned int>::max());

            xinxinoptix::set_outside_random_number(dis(gen));
        
            xinxinoptix::set_perspective(glm::value_ptr(lodright), glm::value_ptr(lodup),
                                        glm::value_ptr(lodfront), glm::value_ptr(cam.m_pos),
                                        cam.getAspect(), cam.m_fov, cam.focalPlaneDistance, cam.m_aperture);
            xinxinoptix::set_physical_camera_param(
                cam.zOptixCameraSettingInfo.aperture,
                cam.zOptixCameraSettingInfo.shutter_speed,
                cam.zOptixCameraSettingInfo.iso,
                cam.zOptixCameraSettingInfo.renderRatio,
                cam.zOptixCameraSettingInfo.aces,
                cam.zOptixCameraSettingInfo.exposure,
                cam.zOptixCameraSettingInfo.panorama_camera,
                cam.zOptixCameraSettingInfo.panorama_vr180,
                cam.zOptixCameraSettingInfo.pupillary_distance
            );
        }
        bool scenePrepared = false;
        const bool shaderFeatureUpdate = xinxinoptix::shaderFeaturesNeedUpdate();
        matNeedUpdate |= shaderFeatureUpdate;
        bool second_matNeedUpdate = zeno::getSession().userData().get2<bool>("viewport-optix-matNeedUpdate", true);
        second_matNeedUpdate = second_matNeedUpdate || cached_shaders.empty() || shaderFeatureUpdate;
        if ((meshNeedUpdate || matNeedUpdate || staticNeedUpdate) && second_matNeedUpdate) {
            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_int_distribution<unsigned int> dis(std::numeric_limits<unsigned int>::min(), std::numeric_limits<unsigned int>::max());

            xinxinoptix::set_outside_random_number(dis(gen));

            std::unordered_map<shader_key_t, uint16_t, ByShaderKey> ShaderKeyIndex{};

            ensure_shadtmpl(_default_callable_template);
            ensure_shadtmpl(_volume_callable_template);

            ensure_shadtmpl(_default_shader_template);
            ensure_shadtmpl(_volume_shader_template);
            ensure_shadtmpl(_light_shader_template);

            //first pass, remove duplicated mat and keep the later
            std::map<std::string, GraphicsManager::DetMaterial*> matMap;
            std::map<std::string, int> order;
            for (auto const &[key, obj]: graphicsMan->graphics){
                if (auto mtldet = std::get_if<GraphicsManager::DetMaterial>(&obj->det)) {
                    auto matkey = mtldet->mtlidkey;
                    if(matMap.count(matkey))
                    {
                        auto idx = order[matkey];
                        auto curr_idx = graphicsMan->objOrder[key];
                        if(curr_idx < idx) {
                            matMap[matkey] = mtldet;
                            order[matkey] = curr_idx;
                        }
                    }
                    else
                    {
                        matMap.insert({matkey, mtldet});
                        auto curr_idx = graphicsMan->objOrder[key];
                        order[matkey] = curr_idx;
                    }
                }
            }

            const auto make_default_shader = [&](ShaderMark mark) {
                auto default_shader = std::make_shared<ShaderPrepared>();
                default_shader->mark = mark;
                default_shader->matid = "";
                if (mark==ShaderMark::Volume) {
                    default_shader->filename = _volume_shader_template.name;
                    default_shader->callable = _volume_callable_template.shadtmpl;
                } else {
                    default_shader->filename = _default_shader_template.name;
                    default_shader->callable = _default_callable_template.shadtmpl;
                }
                return default_shader;
            };

            bool ShaderDirty = shaderFeatureUpdate;
            std::vector<std::string> dirtyShaderNames {};
            const auto shaderCount = cached_shaders.size();
            
            bool requireTriangObj = false;
            bool requireSphereObj = false;
            bool requireVolumeObj = false;

            unsigned int usesCurveTypeFlags = 0;
            auto curve_task = [&usesCurveTypeFlags](zeno::CurveType ele) {
                usesCurveTypeFlags |= CURVE_FLAG_MAP.at(ele);
                return CURVE_SHADER_MARK.at(ele);
            };
            
            if ( matNeedUpdate ) {
                required_shader_names = defaultScene.prepareShaderSet(&required_geometry_shaders);

                dirtyShaderNames.clear();
                dirtyShaderNames.reserve(matMap.size());
            
                for (const auto& [key, value] : required_shader_names) {

                    bool is_default = matMap.count(key) == 0;
                    bool is_dirty = false;

                    if (!is_default) {
                        auto& shader_ref = matMap[key]; 
                        is_dirty = shader_ref->dirty || std::any_of(value.begin(),value.end(),[&](const auto mark) {
                            const auto cached=cached_shaders.find(std::make_tuple(key,mark));
                            return cached==cached_shaders.end() || !cached->second;
                        });
                        if (is_dirty) {
                            shader_ref->dirty=true;
                            dirtyShaderNames.push_back(key);
                        }
                    }

                    for (const auto& mark : value) {

                        if (mark > ShaderMark::Volume)
                        {
                            auto zmark = mark - 3;
                            curve_task((zeno::CurveType)zmark);
                        }

                        if (mark == ShaderMark::Mesh)
                            requireTriangObj = true;
                        if (mark == ShaderMark::Sphere)
                            requireSphereObj = true;
                        if (mark == ShaderMark::Volume)
                            requireVolumeObj = true;

                        auto shader_key = std::tuple {key, mark};
                        
                        if (is_default) {
                            auto shader_ref = cached_shaders[shader_key];
                            if (!shader_ref || shader_ref->fromMaterial) {
                                cached_shaders[shader_key] = make_default_shader(mark);
                                ShaderDirty = true;
                            }
                        } else {
                            if (!is_dirty) continue;
                            ShaderDirty = true;
                        }
                    }
                }
 
            } // preserve material names for materials-only updating case

            bool requireSphereLight = false;
            bool requireTriangLight = false;
            
            {   timer.tick();

                std::unordered_set<OptixUtil::TexKey, OptixUtil::TexKeyHash> requiredTexPathSet;
                for(auto const &matkey : dirtyShaderNames) {
                    if (required_shader_names.count( matkey ) == 0) continue;

                    const auto& texs = matMap[matkey]->tex2Ds;
                    for(auto& tex: texs) {
                        requiredTexPathSet.insert( {tex->path, tex->blockCompression} );
                    }
                }
                
                for (const auto& [_, ld] : xinxinoptix::get_lightdats()) {

                    if (!ld.textureKey.empty()) {
                        requiredTexPathSet.insert( {ld.textureKey, false} );
                    }
                    if (requireSphereLight && requireTriangLight) continue;
                    const auto shape_enum = magic_enum::enum_cast<zeno::LightShape>(ld.shape).value_or(zeno::LightShape::Point);
    
                    if (shape_enum == zeno::LightShape::Sphere)
                        requireSphereLight = true;
                    else if (shape_enum != zeno::LightShape::Point)
                        requireTriangLight = true;
                }

                // A point light has no GAS, but it can become a rect or sphere
                // during RunLightCamera. Reserve both light hit groups and
                // their SBT slots so later shape changes need no relink.
                if (!xinxinoptix::get_lightdats().empty()) {
                    requireTriangLight = true;
                    requireSphereLight = true;
                }
                
                tbb::task_group texture_group;
                for (const auto& key: requiredTexPathSet) {
                    texture_group.run([&]() {
                        OptixUtil::addTexture(key.path, key.blockCompression);
                    });
                }
                texture_group.wait();
                timer.tock("Texture load");
            }

            const auto vdb_key_matches_texture = [](const std::string& vdb_key, const std::shared_ptr<zeno::TextureObjectVDB>& tex) {
                const std::string extension = "vdb";
                if (!zeno::ends_with(tex->path, extension)) {
                    return vdb_key.empty();
                }

                const auto prefix = tex->path + "{" + tex->channel + "|";
                const auto suffix = "}#" + std::to_string(static_cast<int>(tex->eleType));
                return vdb_key.size() >= prefix.size() + suffix.size()
                    && vdb_key.compare(0, prefix.size(), prefix) == 0
                    && vdb_key.compare(vdb_key.size() - suffix.size(), suffix.size(), suffix) == 0;
            };
            const auto find_cached_shader = [&](const shader_key_t& shader_key) -> std::shared_ptr<ShaderPrepared> {
                auto it = cached_shaders.find(shader_key);
                return it == cached_shaders.end() ? nullptr : it->second;
            };
            for(auto const &shaderName : dirtyShaderNames)
            {   
                //if (matMap.count(shaderName) == 0) continue;
                auto mtldet  = matMap[shaderName];

                if ( !mtldet->dirty ) continue;
                mtldet->dirty = false;

                    const bool isVol = mtldet->parameters.find("vol") != std::string::npos;

                    const auto& selected_source = isVol? _volume_shader_template : _default_shader_template;
                    const auto& selected_callable = isVol? _volume_callable_template : _default_callable_template; 
                    std::shared_ptr<ShaderPrepared> previous_shader;
                    if (isVol) {
                        previous_shader = find_cached_shader(std::tuple{mtldet->mtlidkey, ShaderMark::Volume});
                    } else if (required_shader_names.count(mtldet->mtlidkey) > 0) {
                        for (auto& mark : required_shader_names.at(mtldet->mtlidkey)) {
                            previous_shader = find_cached_shader(std::tuple{mtldet->mtlidkey, mark});
                            if (previous_shader) {
                                break;
                            }
                        }
                    }

                    std::string callable;
                    auto common_code = mtldet->common;

                    auto& commontpl = selected_callable.commontpl;
                    auto& shadtpl2 = selected_callable.shadtpl2;

                    callable.reserve(commontpl.size()
                                    + common_code.size()
                                    + shadtpl2.first.size()
                                    + mtldet->shader.size()
                                    + shadtpl2.second.size());
                    callable.append(commontpl);
                    callable.append(common_code);
                    callable.append(shadtpl2.first);
                    callable.append(mtldet->shader);
                    callable.append(shadtpl2.second);
                    //std::cout<<callable<<std::endl;

                    ShaderPrepared shaderP; 

                        shaderP.callable = callable;
                        shaderP.filename = selected_source.name;
                        shaderP.parameters = mtldet->parameters;

                        shaderP.matid = mtldet->mtlidkey;
                        shaderP.fromMaterial = true;
                        shaderP.texs.reserve(mtldet->tex2Ds.size());

                        for (auto tex : mtldet->tex2Ds)
                        {
                            auto find = OptixUtil::tex_lut.find({ tex->path, tex->blockCompression });

                            if (find != OptixUtil::tex_lut.end()) {
                                auto& tex_ptr = find->second;
                                shaderP.texs.push_back(tex_ptr);
                            }
                            else {
                                shaderP.texs.push_back(nullptr);
                            }
                        }

                        if (mtldet->tex3Ds.size() > 0) {

                            shaderP.vdb_keys.resize(mtldet->tex3Ds.size());

                            bool reuse_vdb_keys = previous_shader
                                && previous_shader->vdb_keys.size() == shaderP.vdb_keys.size();
                            for (uint k=0; reuse_vdb_keys && k<mtldet->tex3Ds.size(); ++k) {
                                reuse_vdb_keys = vdb_key_matches_texture(previous_shader->vdb_keys[k], mtldet->tex3Ds.at(k));
                            }

                            if (reuse_vdb_keys) {
                                shaderP.vdb_keys = previous_shader->vdb_keys;
                            } else {
                                for (uint k=0; k<mtldet->tex3Ds.size(); ++k) 
                                {
                                    auto& tex = mtldet->tex3Ds.at(k);
                                    auto vdb_path = tex->path;
            
                                    static const auto extension = std::string("vdb");
                                    auto found_vdb = zeno::ends_with(vdb_path, extension);
                                    if (!found_vdb) { continue; }
            
                                    std::string vdb_key;
                                    if (defaultScene.preloadVDB(*tex, vdb_key)) {
                                        shaderP.vdb_keys[k] = vdb_key;
                                    }
                                }
                            }
                        }

                    if (isVol) {
                        
                        shaderP.mark = ShaderMark::Volume;
                        auto this_key = std::tuple{shaderP.matid, ShaderMark::Volume};
                        cached_shaders[this_key] = std::make_shared<ShaderPrepared>(shaderP);
                    } else {

                        auto& reuiredSet = required_shader_names.at(mtldet->mtlidkey);
                        
                        for (auto& mark : reuiredSet) {
                            shaderP.mark = mark;
                            auto _shader_key = std::tuple{mtldet->mtlidkey, mark};                            
                            cached_shaders[_shader_key] = std::make_shared<ShaderPrepared>(shaderP);
                        }
                    }
            }

            const auto prepareLightShader = [&](ShaderMark smark) {
                const auto shader_key = std::tuple{ "Light", smark };
                if (cached_shaders.count(shader_key)>0) return;

                auto tmp = std::make_shared<ShaderPrepared>();

                tmp->filename = _light_shader_template.name;
                tmp->callable = _default_callable_template.shadtmpl;
                tmp->mark = smark;
                tmp->matid = "Light";
                
                cached_shaders[shader_key] = tmp;
                ShaderDirty = true;
            };

            if (requireTriangLight)
                prepareLightShader(ShaderMark::Mesh);
            if (requireSphereLight)
                prepareLightShader(ShaderMark::Sphere);

            const auto* specialized=std::getenv("ZENO_CLAS_SHADER_SPECIALIZATION");
            if(defaultScene.clusterAsset && !(specialized && std::string(specialized)=="0")) {
                const auto key=std::make_tuple(std::string(zeno::cluster::MaterialShaderName),ShaderMark::Mesh);
                if(!cached_shaders.count(key)) {
                    auto shader=make_default_shader(ShaderMark::Mesh);
                    shader->matid=zeno::cluster::MaterialShaderName;
                    shader->megaGeometry=MegaGeometryKind::Indexed;
                    cached_shaders[key]=std::move(shader);
                    ShaderDirty=true;
                }
                requireTriangObj=true;
            }

            auto prepareStructuredShaders=[&](const auto& bindings,auto shaderKey,MegaGeometryKind kind) {
            std::set<shader_key_t,ByShaderKey> variants;
            for(const auto& [_,material]:bindings) {
                const auto key=std::make_tuple(shaderKey(material),ShaderMark::Mesh);
                if(!variants.insert(key).second)continue;
                const auto source=cached_shaders.at(std::make_tuple(material,ShaderMark::Mesh));
                auto parameters=source->parameters.empty()?Json::object():Json::parse(source->parameters);
                // Water shadows need the bound closure even at constant alpha:
                // transmission is a material property, not geometric opacity.
                parameters["opacity"]=2.f;
                parameters["shadowClosestHit"]=kind==MegaGeometryKind::Surface;
                // MNEE's manifold decoder requires ordinary mesh GAS metadata;
                // structured grids are traced by the normal path integrator.
                parameters["causticCaster"]=false;
                const auto variantParameters=parameters.dump();
                const auto previous=cached_shaders.find(key);
                const bool changed=previous==cached_shaders.end() || source->dirty ||
                    previous->second->callable!=source->callable || previous->second->parameters!=variantParameters ||
                    previous->second->texs!=source->texs || previous->second->vdb_keys!=source->vdb_keys;
                if(changed) {
                    auto shader=std::make_shared<ShaderPrepared>(*source);
                    shader->parameters=variantParameters;
                    shader->megaGeometry=kind;shader->dirty=true;
                    cached_shaders[key]=std::move(shader);ShaderDirty=true;
                }
            }
            // One material can have both water and animated bindings.
            // Retire only the variants owned by this pass.
            for(auto it=cached_shaders.begin();it!=cached_shaders.end();) {
                if(it->second->megaGeometry==kind && !variants.count(it->first)) {
                    it=cached_shaders.erase(it);ShaderDirty=true;
                } else ++it;
            }
            requireTriangObj|=!variants.empty();
            };
            prepareStructuredShaders(defaultScene.waterMaterialNames,zeno::water::shaderKey,MegaGeometryKind::Water);
            std::multimap<std::string,std::string> surfaceMaterials(defaultScene.megaSurfaceMaterials.begin(),
                                                                   defaultScene.megaSurfaceMaterials.end());
            for(const auto& [key,s]:defaultScene.megaSurfaceSettings)
                if(s.snow && s.snow->terrain())surfaceMaterials.emplace(key,s.snow->terrainMaterial);
            prepareStructuredShaders(surfaceMaterials,zeno::mega::surfaceShaderKey,MegaGeometryKind::Surface);
            ShaderDirty |= cached_shaders.size() != shaderCount;

            std::vector<std::shared_ptr<ShaderPrepared>> allShaders{};
            allShaders.reserve(cached_shaders.size()+2);
            const bool hasMeshBindings = std::any_of(required_geometry_shaders.begin(), required_geometry_shaders.end(),
                [](const auto& key) { return std::get<1>(key) == ShaderMark::Mesh; });

            for (const auto& [key, shader] : cached_shaders) {
                const bool structuredScene = defaultScene.clusterAsset ||
                    !defaultScene.waterSettings.empty() || !defaultScene.megaSurfaceSettings.empty();
                const bool genericCluster = defaultScene.clusterAsset && specialized && std::string(specialized)=="0";
                const bool ordinaryConsumer = required_geometry_shaders.count(key) ||
                    (genericCluster && key==std::make_tuple(std::string{},ShaderMark::Mesh));
                if ((structuredScene || hasMeshBindings) && shader->mark==ShaderMark::Mesh &&
                    shader->megaGeometry==MegaGeometryKind::None &&
                    shader->filename==_default_shader_template.name && !ordinaryConsumer) {
                    shader->dirty=false;
                    continue;
                }
                auto idx = allShaders.size();
                // Runtime shader records are indexed by SBT position. Inserting
                // or removing a binding can move unchanged cached shaders;
                // refresh those records instead of reusing the previous owner.
                if(!defaultScene.shaderIndexMatches(key,idx)) {
                    shader->dirty=true;ShaderDirty=true;
                }
                allShaders.push_back(shader);
                ShaderKeyIndex[key] = idx;
            }

            defaultScene.load_shader_indice_table(ShaderKeyIndex);

                if(lightNeedUpdate){
                    timer.tick();
                    xinxinoptix::buildLightTree();
                    timer.tock("Build LightTree");
                }

                if (OptixUtil::tex_lut.size()>1) {

                    timer.tick();
                    std::vector<OptixUtil::TexKey> dtexs;
                    for (auto& [k, ptr] : OptixUtil::tex_lut) {
                        if (ptr!=nullptr && ptr.use_count()<=1)
                            dtexs.push_back(k);
                    }
                    for (auto& k : dtexs) {
                        OptixUtil::removeTexture(k);
                    }
                    timer.tock("Texture unload");
                }

            if (matNeedUpdate)
            {
                unsigned int usesPrimitiveTypeFlags = 0u;
                if (requireTriangObj || requireTriangLight)
                    usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
                if (requireSphereObj)
                    usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;
                if (requireVolumeObj)
                    usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
                if (usesCurveTypeFlags)
                    usesPrimitiveTypeFlags |= usesCurveTypeFlags;

                // A snow layer only uses graph materials. It needs structured
                // traversal, but has no imported texture library to link.
                const auto& surfaces = defaultScene.megaSurfaceSettings;
                const bool importedOrWater = bool(defaultScene.clusterAsset) || !defaultScene.waterSettings.empty();
                const bool boundOnly = !importedOrWater && !surfaces.empty() &&
                    std::all_of(surfaces.begin(), surfaces.end(), [](const auto& entry) {
                        return entry.second.snow && !entry.second.sourceMaterials;
                    });
                auto refresh = OptixUtil::configPipeline((OptixPrimitiveTypeFlags)usesPrimitiveTypeFlags,
                    importedOrWater || !surfaces.empty(), boundOnly);
                ShaderDirty |= refresh;

                if (ShaderDirty) {
                    // Fresh frame-cache objects mark identical materials dirty
                    // too. Compare the selected materials' rendering contents.
                    if (dlssTracking) {
                        std::map<std::string, std::vector<char>> materials;
                        for (const auto &[name, source] : matMap) {
                            zeno::MaterialObject material;
                            material.mtlidkey = source->mtlidkey;
                            material.frag = source->shader;
                            material.common = source->common;
                            material.extensions = source->extensions;
                            material.parameters = source->parameters;
                            material.tex2Ds = source->tex2Ds;
                            material.tex3Ds = source->tex3Ds;
                            auto &data = materials[name];
                            data.resize(material.serializeSize());
                            material.serialize(data.data());
                        }
                        if (materials != dlssMaterialState) {
                            xinxinoptix::resetDlssHistory();
                            if (const char *d = std::getenv("ZENO_DLSS_DIAGNOSTICS"); d && d[0] == '1') std::clog << "DLSS history: material changed\n";
                        }
                        dlssMaterialState = std::move(materials);
                    }
                    xinxinoptix::updateShaders(allShaders, 
                                                    requireTriangObj, requireTriangLight, 
                                                    requireSphereObj, requireSphereLight, 
                                                    requireVolumeObj, usesCurveTypeFlags, refresh);
                }                                    
                defaultScene.prepareVolumeAssets();
            }

            if (meshNeedUpdate)
            {
                defaultScene.updateMeshMaterials();
                xinxinoptix::prepareScene();
                scenePrepared = true;
            }

            if (matNeedUpdate || scene->drawOptions->updateMatlOnly)
            {
                xinxinoptix::configPipeline(ShaderDirty, OptixUtil::pipelineProgramGroupsDirty());
                std::cout<< "Finish optix update" << std::endl;
            }
        }
            if (meshNeedUpdate && !scenePrepared)
            {
                defaultScene.updateMeshMaterials();
                xinxinoptix::prepareScene();
            }

            if (scene->drawOptions->updateMatlOnly && matNeedUpdate)
                xinxinoptix::resetDlssHistory();

            lightNeedUpdate = false;
           
            matNeedUpdate = false;
            meshNeedUpdate = false;
            staticNeedUpdate = false;

        if(placementNeedUpdate){xinxinoptix::prepareScene();placementNeedUpdate=false;}

#ifdef OPTIX_BASE_GL
        int targetFBO = 0;
        CHECK_GL(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &targetFBO));
        {
            auto bindVao = opengl::scopeGLBindVertexArray(vao->vao);
            xinxinoptix::optixrender(targetFBO, scene->drawOptions->num_samples, scene->drawOptions->denoise, scene->drawOptions->simpleRender);
        }
        CHECK_GL(glBindFramebuffer(GL_DRAW_FRAMEBUFFER, targetFBO));
#else
        // Interactive batches must honor the viewport sample control. The
        // physical camera's offline count can be much larger (e.g. 64), and
        // using it for every viewport tick makes a static scene appear stalled.
        const bool recording=zeno::getSession().userData().has("optix_image_path");
        // Legacy CameraEval/CameraNode graphs have no authored physical-camera
        // sample count. Recording must honor the requested recorder count there.
        const int samples=std::max(1,recording && graphicsMan->cameraHasSampleOverride?
            cam.zOptixCameraSettingInfo.num_samples:opt.num_samples);
        if(const char* timing=std::getenv("ZENO_OPTIX_RENDER_TIMING");timing && timing[0]=='1') {
            zeno::log_info("OptiX sample selection: mode={}, viewportSamples={}, cameraSamples={}, actualSamples={}",
                recording?"record":"viewport",opt.num_samples,cam.zOptixCameraSettingInfo.num_samples,samples);
        }
        xinxinoptix::optixrender(0, samples, scene->drawOptions->denoise, scene->drawOptions->simpleRender);
#endif
    }

    ~RenderEngineOptx() override {
        xinxinoptix::optixDestroy();
    }

    void assetLoad() {
        graphicsMan->clear_cached_objects();
        meshNeedUpdate=matNeedUpdate=staticNeedUpdate=lightNeedUpdate=true;
        required_shader_names.clear();
        required_geometry_shaders.clear();
        waterShaderBindings.clear();hadClusterDescriptors=false;
        resourceGeneration=0;placementNeedUpdate=false;hadWaterDescriptors=false;
        editorMetadata.clear();
        topoMap.clear();
        defaultScene = {};
        cached_shaders = {};
        globalShaderBufferGroup.reset();
        
        OptixUtil::rtMaterialShaders.clear();
        {
            Json message;
            message["MessageType"] = "CleanupAssets";
            fun(message.dump());
        }
    }

    void run() {
        int a = 0;
    }

    void beginFrameLoading(int frameid) {
        defaultScene.frameid = frameid;
    }

    void endFrameLoading(int frameid) {
        defaultScene.frameid = frameid;
    }

    void cleanupAssets() override {
        graphicsMan->clear_cached_objects();
        waterShaderBindings.clear();hadClusterDescriptors=false;
        resourceGeneration=0;placementNeedUpdate=false;hadWaterDescriptors=false;
        editorMetadata.invalidateOutline();
        cached_shaders = {};
        OptixUtil::rtMaterialShaders.clear();

        xinxinoptix::optixCleanup();
        {
            Json message;
            message["MessageType"] = "CleanupAssets";
            fun(message.dump());
        }
    }

    void cleanupWhenExit() override {

    }
};

static auto definer = RenderManager::registerRenderEngine<RenderEngineOptx>("optx");

} // namespace zenovis::optx
#endif
