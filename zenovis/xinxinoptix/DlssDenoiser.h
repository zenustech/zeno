#pragma once
#include "DlssLaunchParameters.h"
#include "RenderCamera.h"
#include <surface_types.h>
#include <memory>
#include <string>
#include <vector>

namespace xinxinoptix
{
// Explicit diagnostic readback, never called by the render loop. Input images
// and vectors use the same top-left convention that is submitted to NGX.
struct DlssGuideFrame {
    unsigned width{}, height{};
    CameraInfo camera{}, previousCamera{};
    float2 jitter{};
    bool historyValid{};
    unsigned outputWidth{}, outputHeight{};
    unsigned pathSampler{}, nextSampleIndex{}; // diagnostic sampler identity and next path index
    bool reflectionMotion{};
    std::vector<float2> specularMotion;
    std::vector<float2> motion;
    std::vector<float> depth;
    // Opt in when inspecting reconstruction artifacts. These are the exact
    // scene-linear inputs submitted to NGX, before display conversion. FP16
    // guide values are decoded to floats for inspection.
    bool includeInputs = false;
    std::vector<float3> output; // evaluated RR image, scene-linear, bottom-up
    std::vector<float4> color, diffuse, specular, normal; // normal.w is packed roughness
    std::vector<float> roughness, specularHitDistance;
};
bool getDlssGuideFrame(DlssGuideFrame &frame);

// Ray Reconstruction with optional viewport scaling. Resources belong to the owner
// CUDA context and must be destroyed before OptixUtil::resetAll().
class DlssDenoiser
{
  public:
    DlssDenoiser();
    ~DlssDenoiser();
    DlssDenoiser(const DlssDenoiser &) = delete;
    DlssDenoiser &operator=(const DlssDenoiser &) = delete;
    static bool compiled();
    bool reflectionMotionEnabled() const;
    // NGX RR preset IDs: Default=0, D=4, E=5, F=6. A change recreates history.
    // Zero output dimensions select native resolution.
    bool prepare(unsigned width, unsigned height, std::string &reason, unsigned preset = 5,
                 unsigned outputWidth = 0, unsigned outputHeight = 0);
    void beginFrame(const CameraInfo &camera, bool reset, DlssLaunchParameters &launch, CameraInfo &previous,
                    bool proceduralMotion=false, bool progressiveJitter=false, bool waterMotion=false);
    // A caller requesting deferred output must unpack the borrowed surface on
    // stream 0 before the next evaluation. This preserves the previous display.
    bool evaluate(const CameraInfo &camera, const ushort4 *normal, float3 *output, std::string &reason,
                  cudaSurfaceObject_t *deferredOutput = nullptr);
    // Diagnostic readback of the three material textures submitted to RR.
    void readMaterialGuides(std::vector<float4> &diffuse, std::vector<float4> &specular, std::vector<float4> &normal) const;
    void invalidate();
    void suspend();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace xinxinoptix
