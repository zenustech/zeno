#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace zeno::mega {
using Point = std::array<float, 3>;
using UV = std::array<float, 2>;
using Matrix = std::array<float, 12>;
enum class Playback { Hold, Loop, PingPong };
inline Playback playbackMode(const std::string &name) {
  if (name == "Hold") return Playback::Hold;
  if (name == "Loop") return Playback::Loop;
  if (name == "PingPong") return Playback::PingPong;
  throw std::runtime_error("Unknown Mega Geometry playback mode: " + name);
}
struct FrameSample {
  unsigned first = 0, second = 0;
  float blend = 0;
};
inline FrameSample animationSample(double frame, unsigned count, Playback mode) {
  if (!count || !std::isfinite(frame))
    throw std::runtime_error("Invalid Mega Geometry animation sample");
  if (count == 1) return {};
  const double last = count - 1;
  if (mode == Playback::Hold) frame = std::clamp(frame, 0., last);
  else {
    const double period = mode == Playback::Loop ? count : 2 * last;
    frame = std::fmod(frame, period);
    if (frame < 0) frame += period;
    if (mode == Playback::PingPong && frame > last) frame = period - frame;
  }
  const auto a = unsigned(std::floor(frame));
  return {a, mode == Playback::Loop ? (a + 1) % count
                                    : std::min(a + 1, count - 1),
          float(frame - a)};
}
struct InstancePlacement {
  Matrix transform{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  float frameOffset = 0;
  bool operator==(const InstancePlacement &b) const {
    return transform == b.transform && frameOffset == b.frameOffset;
  }
};
inline bool sameInstancePoses(const std::vector<InstancePlacement> &a,
                              const std::vector<InstancePlacement> &b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].frameOffset != b[i].frameOffset) return false;
  return true;
}
struct SurfaceMaterial {
  std::string name;
  Point color{.7f, .7f, .7f}, emission{0, 0, 0};
  float roughness = .7f, metallic = 0, transmission = 0, ior = 1.5f,
        opacity = 1;
  std::filesystem::path colorMap, roughnessMap, metallicMap, normalMap,
      displacementMap;
  float displacementScale = 1, displacementBias = 0;
  bool flipV = true, packedMetallicRoughness = false, wavefrontMaps = false;
};
struct Crease {
  int a, b;
  float sharpness;
};
struct Corner {
  int vertex;
  float sharpness;
};
struct MeshSource {
  std::filesystem::path source;
  std::vector<std::vector<Point>> frames;
  std::vector<UV> uvs;
  std::vector<Point> normals;
  std::vector<int> counts, indices, uvIndices, normalIndices;
  std::vector<uint32_t> materials;
  std::vector<SurfaceMaterial> materialTable;
  std::vector<Crease> creases;
  std::vector<Corner> corners;
  std::vector<int> holes;
  int boundary = 1, fvarBoundary = 1;
  bool bilinear = false;
};
struct SceneInstance {
  std::string name;
  std::shared_ptr<const MeshSource> mesh;
  Matrix transform{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  float frameOffset = 0;
};
struct SourceScene {
  std::vector<SceneInstance> instances;
  Point eye{0, 0, 5}, target{0, 0, 0}, up{0, 1, 0};
  float fov = 45, frameRate = 24;
  uint32_t frameCount = 1;
  std::filesystem::path environment;
  float environmentRotation = 0;
};
// Read-only ingestion. Native sample .bin files are bounded and validated;
// input directories and their caches are never written by this reader.
MeshSource readMesh(const std::filesystem::path &path);
SourceScene readScene(const std::filesystem::path &path);
// Replicates the complete imported asset; immutable mesh/control data is shared.
SourceScene instanceScene(const SourceScene &,
                          const std::vector<InstancePlacement> &);
std::vector<std::filesystem::path>
sequenceFiles(const std::filesystem::path &path);
} // namespace zeno::mega
