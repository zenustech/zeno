#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zeno {struct IObject;}
namespace zenovis {

// Published on the scene owner thread after a complete object insertion pass.
// Source keys already carry cache stamps; unchanged resources keep their key.
struct SceneChanges {
    enum Kind : unsigned {Transform, Camera, Metadata, Hierarchy, Water, Geometry, Material, Light, Asset, MegaSurface, Count};
    struct Resource {std::string key;zeno::IObject* object=nullptr;Kind kind=Geometry;};
    uint64_t generation=0;
    std::array<uint64_t,Count> revisions{};
    std::array<size_t,Count> counts{};
    std::vector<Resource> changed,removed;
    unsigned mask=0;
    void begin() {++generation;changed.clear();removed.clear();mask=0;}
    void touch(Resource resource,bool removal=false) {
        const auto bit=1u<<resource.kind;
        if(!(mask&bit))++revisions[resource.kind];
        mask|=bit;(removal?removed:changed).push_back(std::move(resource));
    }
};
}
