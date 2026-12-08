#pragma once
#include "DlssMotionGpu.h"
#include <functional>
#include <string>
#include <optional>
#include <memory>

struct MeshObject;
namespace xinxinoptix {
// A view of the published native instance input. No AS readback is needed.
// Runtime-managed leaf arrays expose their immutable GPU input directly.
struct DlssNativeInstances {
    uint64_t identity = 0, revision = 0, transformRevision = 0;
    const OptixInstance *host = nullptr;
    const OptixInstance *device = nullptr;
    const uint64_t *placementIds = nullptr;
    unsigned count = 0;
    bool deviceLeaves = false, passthrough = false;
};
struct DlssNativeGeometry {
    std::string identity;
    std::shared_ptr<MeshObject> mesh;
    bool rigid = false;
};
class DlssInstanceGraph {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    using Resolve = std::function<std::optional<DlssNativeInstances>(OptixTraversableHandle)>;
    using Geometry = std::function<DlssNativeGeometry(OptixTraversableHandle)>;
    using Register = std::function<unsigned(const std::shared_ptr<MeshObject> &, const std::string &)>;
    DlssInstanceGraph();
    ~DlssInstanceGraph();
    void prepare(OptixDeviceContext, const DlssNativeInstances &root, bool staticRoot, float3 eye,
                 const Resolve &, const Geometry &, const Register &);
    OptixTraversableHandle handle() const;
    bool planChanged() const;
    bool changed() const;
    unsigned capacity() const;
    const std::vector<DlssIndexedJob> &jobs() const;
    const std::vector<DlssIndexedStep> &paths() const;
    const std::vector<DlssIndexedSource> &sources() const;
    const DlssMotionUpdates &updates() const;
    void addGeometryUpdates(unsigned geometry);
    const std::vector<std::shared_ptr<MeshObject>> &meshes() const;
};
} // namespace xinxinoptix
