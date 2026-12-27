#pragma once
#include "MegaSceneSource.h"
#include "MegaSurfaceDevice.h"

namespace zeno::mega {
struct Stencils {
  std::vector<int> offsets, indices;
  std::vector<float> weights;
  unsigned controls = 0;
  size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }
};
struct SurfaceTopology {
  Stencils quadrangulation, refinement;
  std::vector<zeno_mega_surface::Face> faces;
  std::vector<zeno_mega_surface::Patch> patches;
  std::vector<zeno_mega_surface::Node> nodes;
  std::vector<int> patchIndices;
  unsigned controlCount = 0, refinedCount = 0;
};
struct SnowSource;
SourceScene snowReceivers(const SnowSource&);
SurfaceTopology snowTopology(const MeshSource&);
// Builds immutable sparse stencils and the patch lookup once. Animated
// positions, patch evaluation and screen-space tessellation remain on CUDA.
SurfaceTopology makeSurfaceTopology(const MeshSource &source);
SurfaceTopology makeLinearTopology(const MeshSource &source);
} // namespace zeno::mega
