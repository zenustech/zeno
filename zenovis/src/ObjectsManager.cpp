#include <zenovis/ObjectsManager.h>
#include <zeno/types/UserData.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/PreparedFrame.h>
#include <zeno/types/MaterialObject.h>
#include <zeno/types/CameraObject.h>
#include <zeno/types/DummyObject.h>
#include <zenovis/bate/IGraphic.h>
#include <zeno/core/IObject.h>
#include <zeno/utils/log.h>
#include <set>

namespace zenovis {

ObjectsManager::ObjectsManager() = default;
ObjectsManager::~ObjectsManager() = default;

bool ObjectsManager::load_objects(std::map<std::string, std::shared_ptr<zeno::IObject>> const &objs, std::string& runtype, bool packMatrices) {
    changes.begin();
    const bool materialOnly=runtype=="RunMaterial";
    const auto shaderObject=[](const zeno::IObject* object) {
        return object && !dynamic_cast<const zeno::DummyObject*>(object) && (dynamic_cast<const zeno::MaterialObject*>(object) ||
            object->userData().get2<int>("ShaderUniforms",0)!=0);
    };
    const auto owner=[](const std::string& key) {
        const auto last=key.rfind(':');
        const auto second=last==std::string::npos || !last?std::string::npos:key.rfind(':',last-1);
        return second==std::string::npos?key:key.substr(0,second);
    };
    std::map<std::string,std::shared_ptr<zeno::IObject>> merged;
    if(materialOnly) {
        std::set<std::string> replaced;
        for(const auto& [key,object]:objs)if(shaderObject(object.get())) {
            const auto previous=objects.m_curr.find(key);
            if(previous==objects.m_curr.end() || previous->second!=object)replaced.insert(owner(key));
        }
        if(replaced.empty())return false;
        // A material run is a patch. Missing geometry, hierarchy, cameras and
        // other materials retain their loaded values until an ordinary run.
        merged=objects.m_curr.m_curr;
        for(auto it=merged.begin();it!=merged.end();)
            if(shaderObject(it->second.get()) && replaced.count(owner(it->first)))it=merged.erase(it);
            else ++it;
        for(const auto& [key,object]:objs)if(shaderObject(object.get()))merged[key]=object;
    }
    const auto& incoming=materialOnly?merged:objs;
    auto kind=[](const zeno::IObject* object) {
        if(dynamic_cast<const zeno::PreparedMatrixBatch*>(object))return SceneChanges::Transform;
        if(dynamic_cast<const zeno::CameraObject*>(object))return SceneChanges::Camera;
        if(dynamic_cast<const zeno::MaterialObject*>(object))return SceneChanges::Material;
        const auto& ud=object->userData();
        if(ud.has("ShaderAttributes") || ud.has("ShaderUniforms"))return SceneChanges::Geometry;
        if(ud.get2<int>("isRealTimeObject",0))return SceneChanges::Light;
        const auto type=ud.get2<std::string>("ResourceType","");
        if(type=="Matrixes" && !ud.has("ShaderUniforms"))return SceneChanges::Transform;
        if(type=="SceneTree" || type=="DeletedSceneDescriptor")return SceneChanges::Metadata;
        if(type=="SceneDescriptor")return SceneChanges::Hierarchy;
        if(type=="WaterSurface" || type=="Precipitation")return SceneChanges::Water;
        if(type=="MegaGeometrySurface")return SceneChanges::MegaSurface;
        if(type=="ClusterAsset")return SceneChanges::Asset;
        return SceneChanges::Geometry;
    };
    auto publish=[&](const std::string& key,zeno::IObject* object) {
        const auto type=kind(object);
        if(shaderObject(object))shaderObjectKeys[owner(key)]=key;
        const auto inserted=resourceKinds.emplace(key,type);
        if(inserted.second)++changes.counts[type];
        else if(inserted.first->second!=type) {
            changes.touch({key,nullptr,inserted.first->second},true);
            --changes.counts[inserted.first->second];++changes.counts[type];inserted.first->second=type;
        }
        changes.touch({key,object,type});
    };
    const std::string batchKey="__zeno_optix_prepared_matrices";
    const auto previous=objects.m_curr.find(batchKey);
    auto oldBatch=previous==objects.m_curr.end()?nullptr:std::dynamic_pointer_cast<zeno::PreparedMatrixBatch>(previous->second);
    auto batch=std::make_shared<zeno::PreparedMatrixBatch>();
    auto ins=objects.insertPass();
    bool inserted=false;
    std::map<std::string,std::shared_ptr<zeno::IObject>> nextLights;
    for(const auto& [sourceKey,sourceObject]:incoming) {
        auto key=sourceKey;auto obj=sourceObject;
        if(!obj)continue;
        if(dynamic_cast<const zeno::DummyObject*>(obj.get()) &&
            (obj->userData().get2<std::string>("objRunType","")=="material" || obj->userData().has("ShaderUniforms"))) {
            // A material-only rerun may change the stamp key. Later static
            // stubs still refer to the same shader producer, not the old key.
            const auto alias=shaderObjectKeys.find(owner(key));
            if(alias!=shaderObjectKeys.end()) {
                const auto previous=objects.m_curr.find(alias->second);
                if(previous!=objects.m_curr.end() && previous->second){key=alias->second;obj=previous->second;}
            }
        }
        if(packMatrices && key.find(":static:")==std::string::npos) {
            auto matrix=std::dynamic_pointer_cast<zeno::PreparedMatrix>(obj);
            if(matrix && !matrix->userData().has("ShaderUniforms") && !matrix->userData().get2<int>("isRealTimeObject",0)) {
                batch->matrices.emplace_back(key,std::move(matrix));continue;
            }
        }
        auto* primitive=dynamic_cast<zeno::PrimitiveObject*>(obj.get());
        if(primitive) {
            if(primitive->userData().get2<int>("isRealTimeObject",0))nextLights.emplace(key,obj);
        } else if(dynamic_cast<const zeno::DummyObject*>(obj.get())) {
            // Static cache stubs retain the last resolved value. Lights have
            // their own frame map, including live edits that need not replace
            // the ordinary static-object carrier.
            const auto previous=lightObjects.find(key);
            if(previous!=lightObjects.end())nextLights.emplace(key,previous->second);
        }
        if(!ins.may_emplace(key)) {
            if(materialOnly && shaderObject(obj.get()) && objects.m_next.m_curr.at(key)!=obj) {
                objects.m_next.m_curr[key]=obj;publish(key,obj.get());inserted=true;
            }
            // Ordinary descriptors/matrices may be edited in place. Prepared
            // playback snapshots are immutable; other carriers retain their
            // existing value-comparison fallback even when the key is stable.
            if(primitive && !materialOnly) {
                const auto previous=resourceKinds.find(key);
                if(previous!=resourceKinds.end() && (previous->second==SceneChanges::Hierarchy ||
                    (previous->second==SceneChanges::Metadata && !dynamic_cast<zeno::PreparedSceneTree*>(primitive)) ||
                    (previous->second==SceneChanges::Transform && !dynamic_cast<zeno::PreparedMatrix*>(primitive) &&
                     primitive->userData().get2<std::string>("stamp-change","TotalChange")!="UnChanged")))
                    publish(key,objects.m_next.m_curr.at(key).get());
            }
            continue;
        }
        const auto& ud=obj->userData();
        if(ud.get2<std::string>("ResourceType","")=="Mesh" && ud.has<std::string>("ObjectName"))
            cached_mesh[ud.get2<std::string>("ObjectName")]=obj;
        ins.try_emplace(key,obj);inserted=true;
        publish(key,obj.get());
    }
    if(!batch->matrices.empty()) {
        if(oldBatch && batch->matrices==oldBatch->matrices)batch=oldBatch;
        if(ins.may_emplace(batchKey))ins.try_emplace(batchKey,batch);
        else objects.m_next.m_curr[batchKey]=batch;
        inserted|=batch!=oldBatch;
        if(batch!=oldBatch)publish(batchKey,batch.get());
    } else inserted|=oldBatch!=nullptr && !materialOnly;
    // Retained pointers were moved into m_next by may_emplace. Only the
    // remaining non-null entries need removal lookup and publication.
    for(const auto& [key,object]:objects.m_curr.m_curr)if(object) {
        const auto previous=resourceKinds.find(key);
        if(previous==resourceKinds.end() || objects.m_next.m_curr.count(key))continue;
        changes.touch({key,nullptr,previous->second},true);
        const auto alias=shaderObjectKeys.find(owner(key));
        if(alias!=shaderObjectKeys.end() && alias->second==key)shaderObjectKeys.erase(alias);
        --changes.counts[previous->second];resourceKinds.erase(previous);
    }
    for(auto it=shaderObjectKeys.begin();it!=shaderObjectKeys.end();) {
        const auto current=objects.m_next.find(it->second);
        if(current==objects.m_next.end() || !shaderObject(current->second.get()))it=shaderObjectKeys.erase(it);
        else ++it;
    }
    if(runtype=="LoadAsset" || runtype=="RunAll" || runtype=="RunLightCamera")lightObjects=std::move(nextLights);
    else for(auto& [key,obj]:nextLights)lightObjects[key]=std::move(obj);
    return inserted;
}

void ObjectsManager::clear_objects() {
    changes.begin();
    for(const auto& [key,type]:resourceKinds)changes.touch({key,nullptr,type},true);
    resourceKinds.clear();changes.counts.fill(0);
    shaderObjectKeys.clear();
    objects.clear();
    lightObjects.clear();
}

std::optional<zeno::IObject* > ObjectsManager::get(std::string nid) {
    for (auto &[key, ptr]: this->pairs()) {
        if(auto* batch=dynamic_cast<zeno::PreparedMatrixBatch*>(ptr)) {
            for(const auto& [sourceKey,matrix]:batch->matrices)
                if(sourceKey==nid || matrix->matrixName==nid)return matrix.get();
            continue;
        }
        if (key != nid && ptr->userData().get2<std::string>("ObjectName", key) != nid) {
            continue;
        }
        return ptr;
    }
    if (cached_mesh.count(nid)) {
        return cached_mesh[nid].get();
    }

    return std::nullopt;
}

}
