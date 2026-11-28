#pragma once
#include "DlssLaunchParameters.h"
#include "RenderCamera.h"
#include <array>
#include <memory>
#include <string>
#include <vector>

struct MeshObject;
namespace xinxinoptix {
class DlssSceneMotion
{
public:
    struct Instance {
        std::string key;
        uint64_t gas;
        std::array<float, 12> transform;
        std::shared_ptr<MeshObject> mesh;
    };
    DlssSceneMotion();
    ~DlssSceneMotion();
    DlssSceneMotion(DlssSceneMotion &&) noexcept;
    DlssSceneMotion &operator=(DlssSceneMotion &&) noexcept;
    // Returns false for new/deleted instances or changed topology. The caller
    // resets RR in that case. Snapshots advance only after successful display.
    bool prepare(std::vector<Instance> instances, const CameraInfo &camera,
                 bool sceneChanged, DlssLaunchParameters &launch);
    void commit();
    void clear();
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
