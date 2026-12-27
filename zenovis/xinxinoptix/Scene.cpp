#include "Scene.h"
#include "TypeCaster.h"
#include "optix_types.h"

#include "magic_enum.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/transform.hpp>

#include <vector>
#include <limits>
#include <zeno/utils/orthonormal.h>

bool OptixScene::prepareDlssMotion(const CameraInfo& camera,DlssLaunchParameters& launch) {
    using namespace xinxinoptix;
    const auto native=[](SceneNode* node){
        DlssNativeInstances view;view.identity=node->motionIdentity;view.revision=node->revision;
        view.transformRevision=node->revision;view.host=node->hostInstances.data();view.count=unsigned(node->hostInstances.size());
        view.placementIds=node->hostPlacementIds.data();
        view.device=node->gpuDirty?nullptr:reinterpret_cast<const OptixInstance*>(node->buildWorkspace.instances.handle);return view;
    };
    const auto resolve=[&](OptixTraversableHandle handle)->std::optional<DlssNativeInstances> {
        if(lightsWrapper.lightIasHandle && handle==lightsWrapper.lightIasHandle){DlssNativeInstances out;out.passthrough=true;return out;}
        const auto owned=ownedGroupHandles.find(handle);
        if(owned!=ownedGroupHandles.end())return native(owned->second.node);
        for(const auto& [name,source]:streamedGeometry)if(source.handle==handle && source.depth>1){
            if(!source.instances.data)throw std::runtime_error("Streamed IAS is missing its published instance input: "+name);
            DlssNativeInstances out;out.identity=source.identity;out.revision=source.version;out.transformRevision=source.instances.transformRevision;
            out.device=source.instances.data;out.count=source.instances.count;out.deviceLeaves=true;return out;
        }
        return std::nullopt;
    };
    const auto geometry=[&](OptixTraversableHandle handle){
        DlssNativeGeometry out;
        const auto name=gas_to_obj_id.find(handle);
        if(name!=gas_to_obj_id.end()){
            out.identity=name->second;const auto mesh=_meshes_.find(name->second);
            if(mesh!=_meshes_.end())out.mesh=mesh->second;
        }else{
            for(const auto& [key,source]:streamedGeometry)if(source.handle==handle){out.identity="stream:"+key;out.rigid=true;break;}
            if(out.identity.empty())out.identity="gas:"+std::to_string(handle);
        }
        return out;
    };
    DlssNativeInstances root;const bool direct=bool(dlssDirectMotion);
    if(direct){
        OptixInstance instance{};instance.traversableHandle=dlssDirectMotion->gas;instance.visibilityMask=255;
        std::copy(dlssDirectMotion->transform.begin(),dlssDirectMotion->transform.end(),instance.transform);
        instance.transform[3]-=camera.eye.x;instance.transform[7]-=camera.eye.y;instance.transform[11]-=camera.eye.z;
        if(!dlssNativeRootRevision || std::memcmp(&instance,dlssNativeRoot.data(),sizeof(instance))){dlssNativeRoot[0]=instance;++dlssNativeRootRevision;}
        root.identity=rootNode.motionIdentity;root.revision=dlssNativeRootRevision;
        root.transformRevision=dlssNativeRootRevision;root.host=dlssNativeRoot.data();root.count=1;
    }else root=native(&rootNode);
    return dlssMotion.prepareIndexed(OptixUtil::context,root,direct,resolve,geometry,camera,dlssSceneChanged,launch);
}

void OptixScene::preload_mesh(const std::string &key, const std::string &mtlid, 
    const std::vector<std::string> &matNames, const int *matIndex,
    const float *verts, size_t numverts, const uint *tris, size_t numtris,
    const std::map<std::string, std::pair<float const *, size_t>> &vtab, GeoChange change,
    const zeno::AlternativeAttributes &alternatives)
{   
    auto& ptr = _meshes_[key];
    if (nullptr == ptr) {
        ptr = std::make_shared<MeshObject>();
    }
    auto& mesh = *ptr;

    if (change & GeoChange::AttrChange) {
        mesh.movingSnow=0;
        mesh.alternativeAttributes=alternatives;

        auto get_attr = [&](const char* name) -> const float* {
            auto it = vtab.find(name);
            return it != vtab.end() ? it->second.first : nullptr;
        };
        
        const auto uv_ptr = get_attr("uv");
        const auto has_uv = (uv_ptr != nullptr);

        const auto clr_ptr = get_attr("clr");
        const auto has_clr = (clr_ptr != nullptr);

        const auto tang_ptr = get_attr("atang");
        const auto has_tang = (tang_ptr != nullptr);
        
        mesh.resize(numtris, numverts, has_clr, has_uv);
        auto& nrmAttr = vtab.at("nrm").first;

        tbb::parallel_for(size_t(0), numverts, [&](size_t i) {
            mesh.g_nrm[i] = toHalf( *(float3*)&(nrmAttr[i * 3]) );
            if (has_uv)
                mesh.g_uv[i] = *(float2*)&(uv_ptr[i * 3]);
            if (has_clr)
                mesh.g_clr[i] = toHalf( *(float3*)&(clr_ptr[i * 3]) );
            if (has_tang)
                mesh.g_tan[i] = toHalf( *(float3*)&(tang_ptr[i * 3]) );
        });
        
        if (change == GeoChange::AttrChange) {
            mesh.upload(128);
            return;
        }
    }

    meshesDirty.insert(key);
    mesh.dirty = change;
    if (mtlid != mesh.matid) {
        mesh.matid = mtlid;
        mesh.dirty |= GeoChange::MateChange;
    }

    auto& dat = mesh.dat;
    dat.triMats.assign(matIndex, matIndex + numtris);
    if (matNames != dat.mtlidList) {
        dat.mtlidList = matNames;
        mesh.dirty |= GeoChange::MateChange;
    }

    mesh.vertices.assign((float3*)verts, (float3*)verts + numverts);
    mesh.indices.assign((uint3*)tris, (uint3*)tris + numtris);
    ++mesh.motionRevision;

    uniqueMatsForMesh.insert(mtlid);
    for(auto& s : matNames) {
        uniqueMatsForMesh.insert(s);
    }
    updateGeoType(key, ShaderMark::Mesh);
}

void OptixScene::updateDrawObjects(uint16_t sbt_count) {
    for(const auto& name : meshesDirty) {
        auto& mesh = _meshes_[name];
        auto& dat = mesh->dat;

        std::map<uint16_t, zeno::OpacityMicroMapConfig> omm_binding_cfgs {};
        auto load_omm_cfg = [&omm_binding_cfgs](uint16_t shader_idx) {

            auto& shader_ref = OptixUtil::rtMaterialShaders[shader_idx];
            if (shader_ref.parameters.empty()) return;
            auto& json = shader_ref.parameters;
            auto& jopacity = json["omm"];
            if ( jopacity.is_null() || jopacity.is_primitive() ) return; 

            nlohmann::json& ommj = jopacity;
            zeno::OpacityMicroMapConfig cfg; 
            cfg.path = ommj["path"];
            cfg.transparencyCutoff = ommj["transparencyCutoff"];
            cfg.opacityCutoff = ommj["transparencyCutoff"];
            using ommc = zeno::OpacityMicroMapConfig;
            cfg.alphaMode = magic_enum::enum_cast<ommc::AlphaMode>( ommj["alphaMode"].template get<std::string>() ).value_or(ommc::AlphaMode::Auto);

            omm_binding_cfgs[shader_idx] = cfg;
        };

    bool matChange = mesh->dirty & GeoChange::MateChange;
    if (matChange) {
        ++mesh->motionMaterialRevision;

        if (dat.mtlidList.size()>1) {

            mesh->mat_idx.resize(mesh->indices.size());

            std::vector<uint16_t> global_matidx(max(dat.mtlidList.size(), 1ull));

            for (size_t j=0; j<dat.mtlidList.size(); ++j) {
                const auto& matName = dat.mtlidList[j];
                const auto matKey = std::tuple { matName, ShaderMark::Mesh };
                auto it = shader_indice_table.find(matKey);
                auto pick = it!=shader_indice_table.end() ? it->second : 0;
                global_matidx[j] = pick;

                load_omm_cfg(pick);
            }

            for (size_t i=0; i<mesh->indices.size(); ++i) {
                int mtidx = max(0, dat.triMats[i]);
                mesh->mat_idx[i] = global_matidx[mtidx];
            }
        } else {

            mesh->mat_idx = {0};

            const auto matKey = std::tuple { mesh->matid, ShaderMark::Mesh };
            auto it = shader_indice_table.find(matKey);

            if (it != shader_indice_table.end()) {
                auto idx = it->second;
                mesh->mat_idx[0] = idx;
            }
            load_omm_cfg(mesh->mat_idx[0]);
        }
    } else {
        omm_binding_cfgs = mesh->omm_binding_map;
    }

        for (auto& [k, v] : omm_binding_cfgs) {
            OptixUtil::addTexture(v.path);
            auto tex = OptixUtil::getTexturePtr(v.path);
            v.reference = tex->texture;
            dirtyTextures.insert( {v.path, false} );
        }

        dirtyTasks[name] = [&, sbt_count, omm_cfgs=omm_binding_cfgs](OptixDeviceContext& context){
            if (nullptr == mesh || mesh->vertices.empty()) return 0ull;

            auto update = (mesh->dirty == GeoChange::ShapChange);            
            mesh->buildGas(update, context, sbt_count, omm_cfgs);
            mesh->dirty = GeoChange::VoidChange;
            return mesh->node->handle;
        };

        cleanTasks[name] = [&](const std::string& k) {
            _meshes_.erase(k);
        };
    }
    meshesDirty.clear();
}

bool OptixScene::preloadVDB(const zeno::TextureObjectVDB& texVDB, std::string& combined_key)
{
    auto path = texVDB.path;
    auto channel = texVDB.channel;
    const auto requested_channel = channel;

    std::filesystem::path filePath = path;

    if ( !std::filesystem::exists(filePath) ) {
        std::cout << filePath.string() << " doesn't exist" << std::endl;
        return false;
    }

    auto fileTime = std::filesystem::last_write_time(filePath);

    auto isNumber = [] (const std::string& s)
    {
        for (char const &ch : s) {
        if (std::isdigit(ch) == 0)
            return false;
        }
        return true;
    };

    const auto makeVGridKey = [&](const std::string& resolved_channel) {
        return path + "{" + requested_channel + "|" + resolved_channel + "}#" + std::to_string(static_cast<int>(texVDB.eleType));
    };

    auto cachedVolumeIsCurrent = [&](const std::string& vdb_key) {
        auto it = _vdb_grids_cached.find(vdb_key);
        if (it == _vdb_grids_cached.end()) {
            return false;
        }

        auto& cached = it->second;
        if (fileTime == cached->file_time && texVDB.eleType == cached->type) {
            combined_key = vdb_key;
            return true;
        }

        cleanupVolume(*cached);
        return false;
    };

    if (!isNumber(channel)) {
        const auto vdb_key = makeVGridKey(channel);
        if (cachedVolumeIsCurrent(vdb_key)) {
            return true;
        }
    }

    if ( isNumber(channel) ) {
        auto channel_index = (uint)std::stoi(channel);
        channel = fetchGridName(path, channel_index);
    } else {
        checkGridName(path, channel);
    }

    const auto vdb_key = makeVGridKey(channel);

    zeno::log_debug("loading VDB :{}", path);

    if (cachedVolumeIsCurrent(vdb_key)) {
        return true;
    }

    auto volume_ptr = std::make_shared<VolumeWrapper>();
    volume_ptr->file_time = fileTime;
    volume_ptr->selected = {channel};
    volume_ptr->type = texVDB.eleType;
    volume_ptr->dirty = true;

    auto succ = loadVolume(*volume_ptr, path);
    if (!succ) { return false; }

    const auto resolved_channel = volume_ptr->selected.empty() ? channel : volume_ptr->selected.front();
    const auto resolved_vdb_key = makeVGridKey(resolved_channel);
    combined_key = resolved_vdb_key;
    _vdb_grids_cached[resolved_vdb_key] = volume_ptr;
    return true;
}

void OptixScene::preloadCurveGroup(std::vector<float3>& points, std::vector<float>& widths, std::vector<float3>& normals, std::vector<uint>& strands, zeno::CurveType curveType, const std::string& key) {

    auto& cg = curveGroupCache[key];
    if (nullptr == cg) {
        cg = std::make_shared<CurveGroup>();
    }
    cg->curveType = curveType;

    cg->points = std::move(points);
    cg->widths = std::move(widths);
    cg->normals = std::move(normals);
    cg->strands = std::move(strands);

    auto mark = (uint)curveType + 3;
    updateGeoType( key, ShaderMark(mark) );

    dirtyTasks[key] = [&, key](OptixDeviceContext& context) {
        cg->dirty = false;

        auto state = std::make_shared<CurveGroupWrapper>();
        state->curveGroup = cg;
        state->curveType = cg->curveType;

        state->makeCurveGroupGAS(context);
        curveGroupStateCache[key] = state;

        return state->node->handle;
    };

    cleanTasks[key] = [&](const std::string& k) {
        curveGroupCache.erase(k);
        curveGroupStateCache.erase(k);
    };
}

void OptixScene::preloadHair(const std::string& name, const std::string& filePath, uint mode, glm::mat4 transform) {

    auto lwt = std::filesystem::last_write_time(filePath);
    bool neo = false;

    auto hair = [&]() -> std::shared_ptr<Hair> {

        if (hairCache.count(filePath) == 0 || lwt != hairCache[filePath]->time()) 
        {
            neo = true;
            auto tmp = std::make_shared<Hair>( filePath );
            tmp->prepareWidths();
            hairCache[filePath] = tmp;
            return tmp;
        }
        return hairCache[filePath];
    } ();

    //auto key = std::tuple {filePath, mode};
    if (hairStateCache.count( name ) == 0 || neo) {

        auto& tmp = hairStateCache[name];
        if (nullptr == tmp) {
            tmp = std::make_shared<CurveGroupWrapper>();
        }
        tmp->curveType = (zeno::CurveType)mode;
        tmp->pHair = hair;

        dirtyTasks[name] = [&](OptixDeviceContext& context) {
            tmp->dirty = false;
            tmp->makeHairGAS(context);
            return tmp->node->handle;
        };

        cleanTasks[name] = [&](const std::string& k) {
            hairStateCache.erase(k);
        };
    } 
        
    geoMatrixMap[name] = glm::transpose(transform);
    auto mark = (uint)mode + 3;
    updateGeoType( name, ShaderMark(mark) );
}

void OptixScene::preload_sphere(const std::string &key, const glm::mat4& transform) 
{
    auto& dsphere = _spheres_[key];
    if (nullptr == dsphere) {
        dsphere = std::make_shared<SphereTransformed>();
    }
    auto trans = glm::transpose(transform);

    geoMatrixMap[key] = trans;
    updateGeoType(key, ShaderMark::Sphere);

    dirtyTasks[key] = [&](OptixDeviceContext& context){
       
        if (nullptr == uniform_sphere_gas) {
            uniform_sphere_gas = std::make_shared<SceneNode>();
            buildUnitSphereGAS(context, uniform_sphere_gas->handle, uniform_sphere_gas->buffer);
        }
        dsphere->dirty = false;
        dsphere->node = uniform_sphere_gas;

        return uniform_sphere_gas->handle;
    };

    cleanTasks[key] = [&](const std::string& k) {
        _spheres_.erase(k);
    };
}

void OptixScene::preload_sphere_group(const std::string& key, std::vector<zeno::vec3f>& centerV, std::vector<float>& radiusV, std::vector<zeno::vec3f>& colorV) {
        
    auto& group = _sphere_groups_[key];
    if (nullptr == group) {
        group = std::make_shared<SphereGroup>();
        group->node = std::make_shared<SceneNode>();
    }
    group->centerV = std::move(centerV);
    group->radiusV = std::move(radiusV);
    group->colorV = std::move(colorV);

    updateGeoType(key, ShaderMark::Sphere);

    dirtyTasks[key] = [&](OptixDeviceContext& context){
        group->dirty = false;
        buildSphereGroupGAS(context, *group);
        return group->node->handle;
    };

    cleanTasks[key] = [&](const std::string& k) {
        _sphere_groups_.erase(k);
    };
}

bool OptixScene::preloadVolumeBox(const std::string& key, std::string& matid, uint8_t bounds, glm::mat4& transform, std::vector<sutil::Aabb>& aabbs) {

    auto& vbox = _vboxs_[key];
    if (nullptr == vbox) {
        vbox = std::make_shared<VolumeWrapper>(); 
    }
    auto trans = glm::transpose(transform);
    
    // vbox->aabbs = std::move(aabbs);
    vbox->dirty = true;
    vbox->bounds = bounds;
    vbox->transform = trans;
    updateGeoType(key, ShaderMark::Volume);
    geoMatrixMap[key] = trans;

    dirtyTasks[key] = [&](OptixDeviceContext& context) {
        
        vbox->dirty = false;
        buildVolumeAccel(*vbox, context);
        return vbox->node->handle;
    };

    cleanTasks[key] = [&](const std::string& k) {
        _vboxs_.erase(k);
    };

    return true;
}
