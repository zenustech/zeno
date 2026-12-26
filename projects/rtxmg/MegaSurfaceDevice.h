#pragma once
#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#endif

namespace zeno_mega_surface {
constexpr unsigned ObjectBits = 22, ObjectSpan = 1u << ObjectBits,
                   MaxObjects = 256;
constexpr unsigned MaxSegmentRate = 1024;
// Three face-local vertices preserve authored UV/normal/material seams while
// keeping the common indexed cluster topology within the 8-bit index limit.
constexpr unsigned RawClusterTriangles = 64;
struct Vertex {
  float3 normal;
};
struct Cluster {
  unsigned vertexOffset, face, tile;
  // segments == 0: tile triangles starting at face, with three vertices each.
  // Otherwise this is a subdivided grid tile at the selected face rate.
  unsigned short segments, rate;
};
struct EdgeSegment {
  int neighbor, edge;
  float begin, end, neighborBegin, neighborEnd;
};
struct Face {
  unsigned vertices[4], root, material;
  float2 uv[4];
  float3 normal[4];
  EdgeSegment edges[8];
  unsigned edgeCounts[4], cornerFace[4];
  float2 cornerUV[4];
  unsigned hole;
};
struct Patch {
  unsigned field0, field1, offset, type;
};
struct Node {
  int children[4], patch;
};
struct TextureTile {
  cudaTextureObject_t texture;
  float2 scale;
  int demandId = -1;
  unsigned width = 1, height = 1;
};
struct Texture {
  TextureTile tile;
  const TextureTile *udim;
  unsigned tileCount, flags;
};
enum TextureFlags : unsigned { NativeDDSCoordinates = 1u };
enum MaterialFlags : unsigned {
  FlipV = 1u,
  PackedMetallicRoughness = 2u,
  WavefrontMaps = 4u
};
struct Material {
  float3 color, emission;
  float roughness, metallic, transmission, ior, opacity;
  Texture colorMap, roughnessMap, metallicMap, normalMap, displacementMap;
  float displacementScale, displacementBias;
  unsigned flags;
};
struct Object {
  const Cluster *clusters;
  const Vertex *vertices;
  const Face *faces;
  const unsigned *rates;
  const Material *materials;
  // The snow prefix and optional terrain suffix share a single GAS and grid cut.
  unsigned clusterCount, materialCount, sourceMaterials, opaqueShadows, snowClusters;
};
// Fixed in receiver coordinates. One copy of the field serves all LOD cuts,
// both acceleration banks and every world placement of the receiver.
struct alignas(16) SnowCell {
  float height;
  short rise;
  unsigned short depth;
  short dx, dz;          // Support triangle derivatives for height rejection.
  short skinX, skinZ;    // Smooth surface derivatives including snow relief.
};
static_assert(sizeof(SnowCell)==16);
// Sparse receiver-local compression. Each 64-cell tile has duplicate edge
// samples and a one-sample halo for continuous centred differences.
struct SnowTracks {
  const unsigned short *tiles;
  const short *cuts; // Positive compression, negative piled snow.
  float left, back, scale;
  int width, height;
  unsigned refill;
  const unsigned *epochs; // Depth at last contact, one per occupied tile.
  float melt; // Lost supply in metres, before depthScale.
};
struct SnowDeposit {
  const SnowCell *layer;
  float left, back, scale;
  int side;
  SnowTracks tracks;
};
struct SnowPlacement {
  SnowDeposit field;
  float worldToField[12];
};
struct Launch {
  const Object *objects;
  unsigned count, opaqueShadows;
  const SnowPlacement *snow;
  unsigned snowCount;
};
} // namespace zeno_mega_surface
