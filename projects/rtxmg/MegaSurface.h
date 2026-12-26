#pragma once
#include "MegaSceneSource.h"
#include "MegaSurfaceDevice.h"
#include "WaterSurface.h"
#include "PublishedInstances.h"
#include "SnowContact.h"
#include <optix_types.h>
#include <functional>

struct SurfaceMotionInput;

namespace zeno::mega {
using ShadingTextureLoader = std::function<zeno_mega_surface::TextureTile(
    const std::filesystem::path&, bool srgb, bool clamp)>;
inline std::string surfaceShaderKey(const std::string &material) {
  return "__mega_surface__/" + material;
}
struct SnowSource {
  std::vector<Point> positions;
  std::vector<std::array<int,3>> triangles;
  std::string terrainMaterial;
  std::vector<UV> cornerUVs;
  bool terrain() const { return !terrainMaterial.empty(); }
  std::array<float,2> wind{};
  float depthScale = 1;
  unsigned seed = 0;
  bool coatReceiver = false;
  bool sameField(const SnowSource& b) const {
    return wind==b.wind && depthScale==b.depthScale && seed==b.seed &&
           coatReceiver==b.coatReceiver && terrainMaterial==b.terrainMaterial;
  }
};
// Swept contact in receiver space. Kept out of SnowSource so a step never
// invalidates the topology, limit patches or undisturbed deposition.
struct SnowContacts {
  std::vector<zeno::snow::Sweep> spans;
  std::vector<zeno::snow::Profile> profiles;
  // Cumulative settled depth, in the same units as the signed relief tiles.
  std::vector<unsigned> pressed;
  unsigned refill=0;
  float melt=0.f;
  void retireBuried(float depthScale);
  bool operator==(const SnowContacts& b) const {
    return refill==b.refill && melt==b.melt && pressed==b.pressed &&
           spans==b.spans && profiles==b.profiles;
  }
};
inline bool sameContacts(const std::shared_ptr<const SnowContacts>& a,
                         const std::shared_ptr<const SnowContacts>& b) {
  return a==b || (a && b && *a==*b);
}
struct SurfaceSettings {
  std::string source;
  float frame = 0, edgePixels = 2;
  unsigned budgetMiB = 1024, sbt = 0;
  bool subdivision = true, sourceMaterials = true;
  Playback playback = Playback::Loop;
  std::vector<InstancePlacement> instances;
  std::vector<Matrix> placements;
  std::shared_ptr<const SnowSource> snow;
  float snowCover = 0;
  std::shared_ptr<const SnowContacts> contacts;
  unsigned terrainSbt = 0;
  bool operator==(const SurfaceSettings &b) const;
};
struct SurfaceStats {
  uint64_t version = 0, bytes = 0;
  // Changes with the published pose/placements, independently of its LOD cut.
  uint64_t contentRevision = 0;
  unsigned objects = 0, clusters = 0, triangles = 0, maxSegments = 0;
  float evaluateMs = 0, selectMs = 0, tessellateMs = 0, clasMs = 0, gasMs = 0,
        iasMs = 0;
  double submitMs = 0;
  // Cumulative work per runtime, including work queued for the next bank.
  uint64_t evaluatedPoses = 0, comparedFaces = 0, changedFaces = 0,
           rebuiltClusters = 0;
  // Requested pose changes behind the displayed bank, and viewport updates
  // from the last publication's request to its publication, respectively.
  unsigned poseAgeUpdates = 0, publicationAgeUpdates = 0;
  bool pending = false, qualityLimited = false;
};
class SurfaceRuntime {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  SurfaceRuntime(const std::string &source, bool subdivision,
                 unsigned firstSlot = 0,
                 const std::vector<InstancePlacement> &instances = {},
                 ShadingTextureLoader textures = {},
                 const SnowSource* snow = nullptr);
  ~SurfaceRuntime();
  // Deferred interactive updates enqueue selection. Pair them with prepare()
  // after rendered(); initialization, offline and binding changes block.
  bool update(OptixDeviceContext, unsigned maxSbt, const SurfaceSettings &,
              water::View, bool interactive, bool deferBuild = false);
  // Prepare the next complete bank after rays have fenced the current bank.
  // Publication remains in update(), before the next frame is submitted.
  void prepare(OptixDeviceContext, unsigned maxSbt, const SurfaceSettings &,
                water::View);
  void rendered(cudaStream_t, bool auxiliary = false);
  static void resolveMotion(const SurfaceMotionInput&, SurfaceRuntime* const* sources,
                            size_t count);
  void commitMotion();
  void clearMotion();
  OptixTraversableHandle handle() const;
  unsigned depth() const;
  PublishedInstances publishedInstances() const;
  unsigned objectCount() const;
  void setFirstSlot(unsigned);
  const std::vector<zeno_mega_surface::Object> &objects() const;
  void appendSnowFields(const std::vector<Matrix> &placements,
                        std::vector<zeno_mega_surface::SnowPlacement> &fields) const;
  SurfaceStats statistics() const;
};
struct SceneSurface {
  std::string key;
  SurfaceSettings settings;
  bool visible = true;
};
struct SurfacePublication {
  std::string key;
  OptixTraversableHandle handle = 0;
  uint64_t version = 0;
  unsigned depth = 0;
  uint64_t contentVersion = 0;
  PublishedInstances instances{};
};
class SurfaceScene {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  explicit SurfaceScene(ShadingTextureLoader textures = {});
  ~SurfaceScene();
  bool update(OptixDeviceContext, unsigned maxSbt,
              const std::vector<SceneSurface> &, water::View, bool interactive,
              bool deferBuild = false);
  void prepare(OptixDeviceContext);
  void rendered(cudaStream_t, bool auxiliary = false);
  void resolveMotion(const SurfaceMotionInput&);
  void commitMotion();
  void clearMotion();
  zeno_mega_surface::Launch launch() const;
  const std::vector<SurfacePublication> &publications() const;
  SurfaceStats statistics() const;
};
} // namespace zeno::mega
