#pragma once
#include "DlssLaunchParameters.h"
#include "RenderCamera.h"
#include "DlssInstanceGraph.h"
#include <array>
#include <memory>

struct MeshObject;
namespace xinxinoptix {
class DlssSceneMotion {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    DlssSceneMotion();
    ~DlssSceneMotion();
    DlssSceneMotion(DlssSceneMotion &&) noexcept;
    DlssSceneMotion &operator=(DlssSceneMotion &&) noexcept;
    bool prepareIndexed(OptixDeviceContext, const DlssNativeInstances &, bool staticRoot,
                        const DlssInstanceGraph::Resolve &, const DlssInstanceGraph::Geometry &,
                        const CameraInfo &, bool sceneChanged, DlssLaunchParameters &);
    OptixTraversableHandle handle() const;
    void commit();
    void clear();
};
} // namespace xinxinoptix
