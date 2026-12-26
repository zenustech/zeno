#include "ClusterRuntime.h"
#include "MegaSurface.h"
#include "MegaSurfaceResources.h"
#include <sutil/vec_math.h>
#include "MegaSurfaceSampling.h"
#include "MegaSurfaceTopology.h"
#include "SnowSurface.cuh"
#include "ScenePlacements.h"
#include "../../zenovis/xinxinoptix/SurfaceMotion.h"
#include <algorithm>
#include <chrono>
#include <cub/block/block_scan.cuh>
#include <map>
#include <mutex>
#include <optix_stubs.h>
#include <set>
#include <tuple>
#define OSD_PATCH_BASIS_CUDA
// clang-format off
#include <opensubdiv/osd/patchBasisCommonTypes.h>
#include <opensubdiv/osd/patchBasisCommon.h>
#include <opensubdiv/osd/patchBasisCommonEval.h>
// clang-format on

namespace zeno::mega {
using namespace surface;
using namespace zeno_mega_surface;
void SnowContacts::retireBuried(float depthScale) {
  // The supply bound includes the full wind, drift and hollow terms.
  // Drop fully buried stamps only from this frame's active set. Earlier
  // frames retain their own paths for seeking and camera-independent replay.
  using namespace zeno_water_device::accumulation;
  if(!refill && melt<.1f)return;
  const float limit=ceilf(fmaxf(BankReach,.1f*depthScale)*CutUnits);
  size_t kept=0;
  if(melt<.1f)for(size_t i=0;i<spans.size();++i) {
    if(float(refill-pressed[i])>=limit)continue;
    spans[kept]=spans[i];
    pressed[kept++]=pressed[i];
  }
  spans.resize(kept);
  pressed.resize(kept);
  if(!kept) {
    profiles.clear();
    refill=0;
  }
}

bool SurfaceSettings::operator==(const SurfaceSettings &b) const {
  return snowCover==b.snowCover && sameContacts(contacts,b.contacts) &&
         std::tie(source, frame, edgePixels, budgetMiB, sbt, terrainSbt, subdivision,
                  sourceMaterials, playback, instances, placements, snow) ==
         std::tie(b.source, b.frame, b.edgePixels, b.budgetMiB, b.sbt, b.terrainSbt,
                  b.subdivision, b.sourceMaterials, b.playback, b.instances, b.placements, b.snow);
}
namespace {
using Clock = std::chrono::steady_clock;
enum CountFlags : unsigned { RateCapped = 1u, RatesChanged = 2u };
constexpr float MaxReliefRatio = 3.f;
// Keep template sizing and instantiation in sync for per-pose grid builds.
constexpr auto GridBuildFlags = OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_BUILD;
struct Counts {
  uint64_t clusters = 0, vertices = 0, triangles = 0, clasBytes = 0;
  unsigned maxRate = 0, flags = 0, changedFaces = 0;
  uint64_t optionalBytes = 0;
  __host__ __device__ uint64_t bankBytes() const {
    return vertices * (sizeof(float3) + sizeof(Vertex)) + clasBytes +
           clusters * (sizeof(Cluster) + sizeof(CUdeviceptr) + 128);
  }
  __host__ __device__ Counts operator+(const Counts &b) const {
    return {clusters + b.clusters,
            vertices + b.vertices,
            triangles + b.triangles,
            clasBytes + b.clasBytes,
            maxRate > b.maxRate ? maxRate : b.maxRate,
            flags | b.flags,
            changedFaces + b.changedFaces, optionalBytes + b.optionalBytes};
  }
};
struct StencilGPU {
  Buffer offsets, indices, weights;
  unsigned count = 0;
  void upload(const Stencils &s, cudaStream_t stream) {
    count = unsigned(s.size());
    offsets.upload(s.offsets, stream);
    indices.upload(s.indices, stream);
    weights.upload(s.weights, stream);
  }
};
// The minimum rate is a property of the cage. Read the large face
// records once per topology instead of once per instance on each frame.
__global__ void initMinimumRates(const Face *faces, size_t count, unsigned char *rates) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto &f = faces[i];
  unsigned rate = 1;
  for (unsigned edge = 0; edge < 4; ++edge)
    if (f.edgeCounts[edge] > 1)
      rate = 2;
  rates[i] = f.hole ? 0 : rate;
}
// Inputs to an OpenSubdiv refinement stencil are always control points.
// Both the full-table kernel and the on-demand path use this summation order.
__device__ __forceinline__ float3 stencil(unsigned i, const int *offsets,
                                          const int *indices, const float *weights,
                                          const float3 *source) {
  float3 value{};
  for (int k = offsets[i]; k < offsets[i + 1]; ++k)
    value += weights[k] * source[indices[k]];
  return value;
}
struct DeferredStencils {
  const int *offsets = nullptr, *indices = nullptr;
  const float *weights = nullptr;
  unsigned controls = 0;
};
struct MeshGPU {
  std::shared_ptr<const MeshSource> mesh;
  SurfaceTopology topology;
  Buffer frames, faces, minimumRates, patches, nodes, indices, materials;
  Buffer terrainPoints;
  bool terrain = false, snowReceiver = false;
  StencilGPU quadrangulation, refinement;
  DeferredStencils deferred;
  bool linear = false, haveMaterials = false, opaqueShadows = false;
  std::vector<Material> materialSource;
  MeshGPU(std::shared_ptr<const MeshSource> source, bool subd,
          cudaStream_t stream,const SnowSource* snowSource)
      : mesh(std::move(source)), linear(!subd || mesh->bilinear) {
    terrain = snowSource && snowSource->terrain();
    snowReceiver = snowSource && !terrain;
    topology = snowSource && !terrain ? snowTopology(*mesh) :
               linear ? makeLinearTopology(*mesh) : makeSurfaceTopology(*mesh);
    if (topology.faces.empty())
      throw std::runtime_error("Mega surface contains no renderable faces");
    const auto bytes = mesh->frames[0].size() * sizeof(float3);
    frames.reserve(bytes * mesh->frames.size(), stream);
    for (size_t f = 0; f < mesh->frames.size(); ++f)
      check(cudaMemcpyAsync(ptr<char>(frames.p) + f * bytes,
                            mesh->frames[f].data(), bytes,
                            cudaMemcpyHostToDevice, stream));
    faces.upload(topology.faces, stream);
    if (!linear) {
      const size_t count = topology.faces.size();
      minimumRates.reserve(count, stream);
      initMinimumRates<<<(count + 127) / 128, 128, 0, stream>>>(
          ptr<Face>(faces.p), count, ptr<unsigned char>(minimumRates.p));
      check(cudaGetLastError());
    }
    patches.upload(topology.patches, stream);
    nodes.upload(topology.nodes, stream);
    indices.upload(topology.patchIndices, stream);
    quadrangulation.upload(topology.quadrangulation, stream);
    refinement.upload(topology.refinement, stream);
    // Each of the four LOD corners can read at most one 20-point Gregory
    // patch. For animated cages with even more stencils, resolve them at
    // the samples instead. Interior vertices and motion use the same basis.
    constexpr size_t maxCornerPoints = 4 * 20;
    if (mesh->frames.size() > 1 && topology.refinement.size() > maxCornerPoints * topology.faces.size()) {
      deferred = {ptr<int>(refinement.offsets.p), ptr<int>(refinement.indices.p),
                  ptr<float>(refinement.weights.p), topology.controlCount};
    }
  }
  unsigned pointCount() const {
    return deferred.offsets ? topology.controlCount : topology.refinedCount;
  }
};
struct Evaluation {
  const Face *faces;
  const Patch *patches;
  const Node *nodes;
  const int *indices;
  const float3 *points;
  const Material *materials;
  bool linear, animated, displace;
  DeferredStencils deferred;
};
struct CornerSample {
  float3 position, normal;
};
__device__ int cornerIndex(float2 uv) {
  return uv.x == 0 ? (uv.y == 0 ? 0 : uv.y == 1 ? 3 : -1)
       : uv.x == 1 ? (uv.y == 0 ? 1 : uv.y == 1 ? 2 : -1) : -1;
}
__device__ float3 project(const float *m, float3 p) {
  return make_float3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
                     m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                     m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
}
// Keep the common regular and Gregory basis sizes visible to the compiler.
// OpenSubdiv still computes the weights, including all boundary corrections.
template <int Type, int Count>
__device__ __forceinline__ void accumulatePatch(const Evaluation& e, const Patch& p,
                                               float2 uv, float3& position,
                                               float3& du, float3& dv) {
  const auto param = OsdPatchParamInit(p.field0, p.field1, 0);
  float w[20], wu[20], wv[20], wuu[20], wuv[20], wvv[20];
  const int n = OsdEvaluatePatchBasis(Count ? Type : int(p.type), param, uv.x, uv.y,
                                      w, wu, wv, wuu, wuv, wvv);
  for (int k = 0; k < (Count ? Count : n); ++k) {
    const int id = e.indices[p.offset + k];
    float3 q{};
    const auto &d = e.deferred;
    if (d.offsets && unsigned(id) >= d.controls) {
      // A zero position weight can still contribute to the shading normal.
      if (w[k] == 0 && wu[k] == 0 && wv[k] == 0)
        continue;
      q = stencil(unsigned(id) - d.controls, d.offsets, d.indices, d.weights, e.points);
    } else {
      q = e.points[id];
    }
    position += w[k] * q;
    du += wu[k] * q;
    dv += wv[k] * q;
  }
}

__device__ __forceinline__ int patchAt(const Evaluation &e, unsigned root, float2 uv) {
  int n = int(root);
  float u = fminf(uv.x, .99999994f), v = fminf(uv.y, .99999994f);
  for (unsigned level = 0; level < 16 && e.nodes[n].patch < 0; ++level) {
    const unsigned quadrant = (u >= .5f ? 1u : 0u) | (v >= .5f ? 2u : 0u);
    n = e.nodes[n].children[quadrant];
    if (n < 0)
      return -1;
    u = u * 2.f - floorf(u * 2.f);
    v = v * 2.f - floorf(v * 2.f);
  }
  return e.nodes[n].patch;
}

__device__ void evaluate(Evaluation e, unsigned face, float2 uv,
                         float3 &position, float3 &normal) {
  const auto f = e.faces[face];
  float3 du{}, dv{};
  position = make_float3(0);
  if (e.linear) {
    const auto a = e.points[f.vertices[0]], b = e.points[f.vertices[1]],
               c = e.points[f.vertices[2]], d = e.points[f.vertices[3]];
    position = (1 - uv.x) * (1 - uv.y) * a + uv.x * (1 - uv.y) * b +
               uv.x * uv.y * c + (1 - uv.x) * uv.y * d;
    du = (1 - uv.y) * (b - a) + uv.y * (c - d);
    dv = (1 - uv.x) * (d - a) + uv.x * (c - b);
    normal = normalize(cross(b - a, c - a));
    const auto n = (1 - uv.x) * (1 - uv.y) * f.normal[0] +
                   uv.x * (1 - uv.y) * f.normal[1] + uv.x * uv.y * f.normal[2] +
                   (1 - uv.x) * uv.y * f.normal[3];
    if (!e.animated && dot(n, n) > 1.e-12f)
      normal = normalize(n);
  } else {
    const auto index = patchAt(e, f.root, uv);
    if (index < 0) {
      position = make_float3(0);
      normal = make_float3(0, 1, 0);
      return;
    }
    const auto p = e.patches[index];
    if (p.type == OSD_PATCH_DESCRIPTOR_REGULAR)
      accumulatePatch<OSD_PATCH_DESCRIPTOR_REGULAR, 16>(e, p, uv, position, du, dv);
    else if (p.type == OSD_PATCH_DESCRIPTOR_GREGORY_BASIS)
      accumulatePatch<OSD_PATCH_DESCRIPTOR_GREGORY_BASIS, 20>(e, p, uv, position, du, dv);
    else
      accumulatePatch<0, 0>(e, p, uv, position, du, dv);
    const auto nrm = cross(du, dv);
    normal = dot(nrm, nrm) > 1.e-20f ? normalize(nrm) : make_float3(0, 1, 0);
  }
  if (e.displace && e.materials) {
    const auto m = e.materials[f.material];
    const float height = zeno_mega_surface::displacement(m, authoredUV(f, uv));
    position += height * normal;
    normal = displacementNormal(m, f, uv, normal, du, dv, height);
  }
}
// Sample the same limit patches used by the adaptive grids, once at a
// camera-independent rate. Only the projected heights and slopes survive.
// Each block owns one patch, including the Ptex sectors of non-quad faces.
__global__ void projectTerrain(Evaluation e, snow::Map map, snow::Hit* hits) {
  constexpr unsigned width = 8, stride = width + 1;
  __shared__ float3 points[stride*stride], normals[stride*stride];
  const unsigned face = blockIdx.x, i = threadIdx.x;
  if(e.faces[face].hole)return;
  if(i<stride*stride) {
    const auto uv=make_float2(float(i%stride)/width,float(i/stride)/width);
    evaluate(e,face,uv,points[i],normals[i]);
  }
  __syncthreads();
  if(i>=width*width)return;
  const unsigned a=i+i/width, b=a+1, c=b+stride, d=a+stride;
  snow::projectTriangle<true>(map,hits,0,points[a],points[b],points[c],normals[a],normals[b],normals[c]);
  snow::projectTriangle<true>(map,hits,0,points[a],points[c],points[d],normals[a],normals[c],normals[d]);
}

__global__ void evaluateCorners(Evaluation e, unsigned count,
                                 CornerSample *corners) {
  const unsigned face = blockIdx.x * 32 + threadIdx.x / 4;
  const unsigned corner = threadIdx.x & 3;
  if (face >= count)
    return;
  auto &sample = corners[size_t(face) * 4 + corner];
  if (e.faces[face].hole) {
    sample = {make_float3(0), make_float3(0, 1, 0)};
    return;
  }
  evaluate(e, face, edgeUV(corner, 0), sample.position, sample.normal);
}
__device__ void evaluateCached(Evaluation e, unsigned face, float2 uv,
                                const CornerSample *corners,
                                float3 &position, float3 &normal) {
  const int corner = cornerIndex(uv);
  if (corners && corner >= 0 && !e.faces[face].hole) {
    const auto sample = corners[size_t(face) * 4 + unsigned(corner)];
    position = sample.position;
    normal = sample.normal;
  } else {
    evaluate(e, face, uv, position, normal);
  }
}
__global__ void animate(const float3 *frames, unsigned count, unsigned a,
                        unsigned b, float blend, float3 *output) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = (1 - blend) * frames[size_t(a) * count + i] +
                blend * frames[size_t(b) * count + i];
}
__global__ void stencils(unsigned count, const int *offsets, const int *indices,
                         const float *weights, const float3 *source,
                         float3 *target) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  target[i] = stencil(i, offsets, indices, weights, source);
}
__device__ __forceinline__ unsigned selectRate(unsigned i, unsigned rate,
    const CornerSample *corners, const float *transforms, unsigned placements,
    float3 eye, float projection, float pixels, float sampleDensity,
    SnowTracks tracks, float reliefRatio, unsigned rateLimit, unsigned &refined) {
  if (!rate)
    return 0;
  float3 center{};
  float radius = 0, edge = 0;
  float3 p[4];
  for (unsigned k = 0; k < 4; ++k) {
    p[k] = corners[size_t(i) * 4 + k].position;
    center += .25f * p[k];
  }
  for (unsigned k = 0; k < 4; ++k) {
    radius = fmaxf(radius, length(p[k] - center));
    edge = fmaxf(edge, length(p[k] - p[(k + 1) & 3]));
  }
  float demand = 0;
  for (unsigned instance = 0; instance < placements; ++instance) {
    const auto m = transforms + instance * 12;
    const auto world = project(m, center);
    float scale = 0;
    for (int k = 0; k < 3; ++k)
      scale = fmaxf(scale, length(make_float3(m[k], m[4 + k], m[8 + k])));
    const float distance = fmaxf(length(world - eye) - radius * scale, 1.e-4f);
    demand = fmaxf(demand, projection * edge * scale / (distance * pixels));
  }
  // A near-plane crossing should not tessellate a snow patch many orders
  // of magnitude beyond the resolution of its physical height samples.
  float reliefDemand = 0;
  if(tracks.tiles) {
    // Only spend the contact allowance on patches overlapping the track.
    // A bounding sphere also catches many flat patches beside a diagonal rut.
    float2 lo=make_float2(p[0].x,p[0].z),hi=lo;
    for(int k=1;k<4;++k) {
      const float2 q=make_float2(p[k].x,p[k].z);
      lo=fminf(lo,q);
      hi=fmaxf(hi,q);
    }
    const float scale=tracks.scale/snow::TileCells;
    const int x0=max(0,int(floorf((lo.x-tracks.left)*scale)));
    const int z0=max(0,int(floorf((lo.y-tracks.back)*scale)));
    const int x1=min(tracks.width-1,int(floorf((hi.x-tracks.left)*scale)));
    const int z1=min(tracks.height-1,int(floorf((hi.y-tracks.back)*scale)));
    for(int z=z0;z<=z1 && sampleDensity<tracks.scale;++z)
      for(int x=x0;x<=x1;++x)if(tracks.tiles[z*tracks.width+x]){
        if (reliefRatio > 0.f) {
          // The projected edge of a flat patch misses steep tread and sole
          // walls. Aim for two samples per requested edge, up to one vertex
          // per six relief texels. This also covers tracks seen from above.
          const float requested = demand * reliefRatio;
          const float contact = fminf(2.f * requested, edge * tracks.scale / 6.f);
          const float detail = requested / fmaxf(1.f, edge * sampleDensity);
          // Protect the shoulder through the first budget retries, then
          // coarsen it with the rest of the mesh. For close views the scan
          // can restore one level if both banks still fit.
          const float priority = fminf(reliefRatio, MaxReliefRatio);
          demand *= fminf(priority, fmaxf(1.f, detail));
          demand = fmaxf(demand, contact * (priority / reliefRatio));
          if (detail > MaxReliefRatio)
            reliefDemand = contact;
        }
        sampleDensity=tracks.scale;
        break;
      }
  }
  if(sampleDensity>0.f)demand=fminf(demand,edge*sampleDensity);
  // Start at the topology minimum even when the budget limit is lower.
  // In particular, edges split between two neighbours still need two segments.
  while (float(rate) < demand && rate < rateLimit)
    rate *= 2;
  if (float(rate) < reliefDemand && rate < rateLimit)
    refined = rate * 2;
  return rate | (demand > MaxSegmentRate ? 0x80000000u : 0u);
}
// Descriptors need only three offsets per face. Keep the full 64-bit
// budget and change statistics per block, including for rejected cuts.
constexpr unsigned ScanFaces = 128;
struct FaceOffset {
  unsigned clusters, vertices;
  uint64_t clasBytes;
};
static_assert(uint64_t(ScanFaces) * ((MaxSegmentRate + 7) / 8) *
              ((MaxSegmentRate + 7) / 8) * 81 <= 0xffffffffu);
__device__ __forceinline__ Counts faceCounts(unsigned rate,
    const unsigned *templateSizes, unsigned i, const unsigned *previousRates) {
  const auto n = rate & 0x7fffffffu;
  const unsigned changed = previousRates && rate != previousRates[i]
                               ? RatesChanged : 0u;
  if (!n)
    return {0, 0, 0, 0, 0, changed, changed != 0};
  const auto side = (n + 7) / 8, segments = min(n, 8u), clusters = side * side;
  return {
      clusters,  clusters * (segments + 1) * (segments + 1),
      n * n * 2, uint64_t(clusters) * templateSizes[__ffs(int(segments)) - 1],
      n,         (rate >> 31) | changed, changed != 0};
}
__global__ void selectFaces(const unsigned char *minimumRates, const CornerSample *corners,
    const float *transforms, unsigned placements, float3 eye, float projection,
    float pixels, unsigned *rates, const unsigned *templateSizes, unsigned count,
    FaceOffset *offsets, Counts *blocks, const unsigned *previousRates,
    float sampleDensity, SnowTracks tracks, float reliefRatio, unsigned rateLimit, bool refineTracks) {
  using Scan = cub::BlockScan<Counts, ScanFaces>;
  __shared__ Scan::TempStorage temp;
  const unsigned i = blockIdx.x * ScanFaces + threadIdx.x;
  Counts item{};
  if (i < count) {
    unsigned refined = 0;
    unsigned rate = selectRate(i, minimumRates[i], corners, transforms, placements,
                               eye, projection, pixels, sampleDensity, tracks, reliefRatio, rateLimit, refined);
    if (refineTracks && refined)
      rate = refined;
    rates[i] = rate;
    item = faceCounts(rate, templateSizes, i, previousRates);
    if (!refineTracks && refined)
      item.optionalBytes = faceCounts(refined, templateSizes, i, nullptr).bankBytes() - item.bankBytes();
  }
  Counts before, total;
  Scan(temp).ExclusiveSum(item, before, total);
  if (i < count)
    offsets[i] = {unsigned(before.clusters), unsigned(before.vertices), before.clasBytes};
  if (threadIdx.x == 0)
    blocks[blockIdx.x] = total;
}
struct SelectionReceipt {
  Counts *prefix;
  unsigned blocks;
  bool paired;
  Counts total;
};
// A block owns one model's block totals. This lets the whole scene share
// one GPU scan launch and one readback, including on budget retries.
__global__ void scanModels(SelectionReceipt *receipts) {
  using Scan = cub::BlockScan<Counts, ScanFaces>;
  __shared__ Scan::TempStorage temp;
  auto &model = receipts[blockIdx.x];
  if (!model.blocks)
    return; // Reused poses and raw triangles already have CPU totals.
  Counts carry{};
  for (unsigned start = 0; start < model.blocks; start += ScanFaces) {
    const unsigned i = start + threadIdx.x;
    const Counts input = i < model.blocks ? model.prefix[i] : Counts{};
    Counts prefix, total;
    Scan(temp).InclusiveSum(input, prefix, total);
    if (i < model.blocks)
      model.prefix[i] = carry + prefix;
    carry = carry + total;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // Prefixes describe the one grid we evaluate. Budget, allocation and
    // publication must all account for both physical copies exactly once.
    if (model.paired) {
      carry.clusters *= 2;
      carry.vertices *= 2;
      carry.triangles *= 2;
      carry.clasBytes *= 2;
      carry.optionalBytes *= 2;
    }
    model.total = carry;
  }
}
__global__ void describeClusters(unsigned faceCount, const unsigned *rates,
                                 const FaceOffset *offsets, const Counts *prefix,
                                 const CUdeviceptr *templates, unsigned idBase,
                                 unsigned sbt, float3 *positions,
                                 Cluster *clusters,
                                 OptixClusterAccelBuildInputTemplatesArgs *args,
                                 const unsigned *templateSizes,
                                 CUdeviceptr clas, CUdeviceptr *destinations) {
  const unsigned face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount)
    return;
  const auto rate = rates[face] & 0x7fffffffu;
  if (!rate)
    return;
  const auto block = face / ScanFaces;
  const auto baseOffset = block ? prefix[block - 1] : Counts{};
  const auto local = offsets[face];
  const FaceOffset begin{unsigned(baseOffset.clusters) + local.clusters,
                         unsigned(baseOffset.vertices) + local.vertices,
                         baseOffset.clasBytes + local.clasBytes};
  const unsigned width = min(rate, 8u), side = (rate + 7) / 8,
                 vertices = (width + 1) * (width + 1);
  for (unsigned tile = 0; tile < side * side; ++tile) {
    const unsigned id = begin.clusters + tile,
                   base = begin.vertices + tile * vertices;
    clusters[id] = {base, face, tile, static_cast<unsigned short>(width),
                    static_cast<unsigned short>(rate)};
    OptixClusterAccelBuildInputTemplatesArgs a{};
    a.clusterIdOffset = idBase + id;
    a.sbtIndexOffset = sbt;
    a.clusterTemplate = templates[__ffs(int(width)) - 1];
    a.vertexBuffer = reinterpret_cast<CUdeviceptr>(positions + base);
    a.vertexStrideInBytes = sizeof(float3);
    args[id] = a;
    destinations[id] = clas + begin.clasBytes +
                       uint64_t(tile) * templateSizes[__ffs(int(width)) - 1];
  }
}
// Append an identically stitched receiver behind the snow in the same GAS.
// Both halves use one rate buffer, one CLAS batch and one publication fence.
__global__ void describeTerrain(unsigned count, unsigned vertices, uint64_t clasBytes,
                               unsigned sbt, Cluster* clusters,
                               OptixClusterAccelBuildInputTemplatesArgs* args,
                               CUdeviceptr* destinations) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=count)return;
  auto cluster=clusters[i];
  cluster.vertexOffset+=vertices;
  clusters[count+i]=cluster;
  auto arg=args[i];
  arg.clusterIdOffset+=count;
  arg.sbtIndexOffset=sbt;
  arg.vertexBuffer+=size_t(vertices)*sizeof(float3);
  args[count+i]=arg;
  destinations[count+i]=destinations[i]+clasBytes;
}
__global__ void describeTriangles(unsigned faceCount, unsigned idBase,
                                  unsigned sbt, CUdeviceptr indices,
                                  float3 *positions, Cluster *clusters,
                                  OptixClusterAccelBuildInputTrianglesArgs *args,
                                  CUdeviceptr clas, size_t clasStride,
                                  CUdeviceptr *destinations) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned face = id * RawClusterTriangles;
  if (face >= faceCount)
    return;
  const unsigned count = min(RawClusterTriangles, faceCount - face);
  clusters[id] = {3 * face, face, count, 0, 1};
  OptixClusterAccelBuildInputTrianglesArgs a{};
  a.clusterId = idBase + id;
  a.triangleCount = count;
  a.vertexCount = 3 * count;
  a.indexFormat = OPTIX_CLUSTER_ACCEL_INDICES_FORMAT_8BIT;
  a.basePrimitiveInfo.sbtIndex = sbt;
  a.basePrimitiveInfo.primitiveFlags =
      OPTIX_CLUSTER_ACCEL_PRIMITIVE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
  a.indexBuffer = indices;
  a.vertexBuffer = reinterpret_cast<CUdeviceptr>(positions + 3 * face);
  a.vertexBufferStrideInBytes = sizeof(float3);
  args[id] = a;
  destinations[id] = clas + size_t(id) * clasStride;
}
__global__ void fillTrianglePoints(Evaluation e, unsigned faceCount,
                                    float3 *positions, Vertex *attributes) {
  const unsigned vertex = blockIdx.x * blockDim.x + threadIdx.x;
  if (vertex >= 3 * faceCount)
    return;
  float3 position, normal;
  evaluate(e, vertex / 3, edgeUV(vertex % 3, 0), position, normal);
  positions[vertex] = position;
  attributes[vertex].normal = normal;
}
template <unsigned Lanes>
__global__ void fillClusterPoints(Evaluation e, unsigned count,
                                  const CornerSample *corners,
                                  const unsigned *rates,
                                  const Cluster *clusters, float3 *positions,
                                  Vertex *attributes) {
  // A small grid needs only four or nine vertices. Subgroups keep those
  // common grids from leaving most of a warp idle, while larger grids loop.
  const unsigned id = blockIdx.x * blockDim.y + threadIdx.y;
  if (id >= count)
    return;
  const auto cluster = clusters[id];
  const unsigned face = cluster.face, base = cluster.vertexOffset,
                 width = cluster.segments, rate = cluster.rate,
                 side = (rate + 7) / 8, vertices = (width + 1) * (width + 1),
                 tile = cluster.tile;
  const auto& f = e.faces[face];
  // A one-segment grid has only endpoints (split edges require rate >= 2).
  // Use the stitch owner's position and this face's normal, just as below.
  // An owner at a non-corner UV still needs the general patch evaluator.
  if (rate == 1 && corners) {
    static_assert(Lanes >= 4);
    const unsigned v = threadIdx.x;
    if (v >= 4)
      return;
    const unsigned corner = v < 2 ? v : 5 - v;
    const unsigned owner = f.cornerFace[corner];
    const int k = cornerIndex(f.cornerUV[corner]);
    if (k >= 0 && !e.faces[owner].hole) {
      positions[base + v] = corners[size_t(owner) * 4 + unsigned(k)].position;
      attributes[base + v] = {corners[size_t(face) * 4 + corner].normal};
      return;
    }
  }
  for (unsigned v = threadIdx.x; v < vertices; v += Lanes) {
    const auto x = (tile % side) * 8 + v % (width + 1),
               y = (tile / side) * 8 + v / (width + 1);
    const auto uv = snappedUV(f, rates, x, y, rate);
    float3 position, normal;
    evaluateCached(e, face, uv, corners, position, normal);
    {
      const int corner = cornerIndex(uv);
      if (corner >= 0) {
        float3 ignored;
        evaluateCached(e, f.cornerFace[corner], f.cornerUV[corner], corners,
                        position, ignored);
      } else {
        const int edge = uv.y == 0   ? 0
                         : uv.x == 1 ? 1
                         : uv.y == 1 ? 2
                         : uv.x == 0 ? 3
                                     : -1;
        if (edge >= 0) {
          const float t = edge == 0   ? uv.x
                          : edge == 1 ? uv.y
                          : edge == 2 ? 1 - uv.x
                                      : 1 - uv.y;
          const auto segment = boundary(f, unsigned(edge), t);
          if (segment.neighbor >= 0 && unsigned(segment.neighbor) < face) {
            const float other =
                segment.neighborBegin +
                (t - segment.begin) / (segment.end - segment.begin) *
                    (segment.neighborEnd - segment.neighborBegin);
            float3 ignored;
            evaluateCached(e, unsigned(segment.neighbor),
                            edgeUV(unsigned(segment.edge), other), corners,
                            position, ignored);
          }
        }
      }
    }
    positions[base + v] = position;
    attributes[base + v] = {normal};
  }
}
__global__ void
templateSizeArguments(const CUdeviceptr *templates,
                      OptixClusterAccelBuildInputTemplatesArgs *args) {
  const unsigned i = threadIdx.x;
  if (i < 4) {
    OptixClusterAccelBuildInputTemplatesArgs value{};
    value.clusterTemplate = templates[i];
    args[i] = value;
  }
}
struct HandleCopy {
  CUdeviceptr source = 0, destination = 0;
  unsigned count = 0;
};
__global__ void copyHandles(const HandleCopy *copies) {
  const auto copy = copies[blockIdx.y];
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < copy.count)
    reinterpret_cast<CUdeviceptr *>(copy.destination)[i] =
        reinterpret_cast<const CUdeviceptr *>(copy.source)[i];
}
__global__ void gatherHandles(const CUdeviceptr *sources, CUdeviceptr *handles,
                              unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    handles[i] = *reinterpret_cast<const CUdeviceptr *>(sources[i]);
}
__global__ void instanceHandles(OptixInstance *instances,
                                const unsigned *models,
                                const CUdeviceptr *handles, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    instances[i].traversableHandle = handles[models[i]];
}
void evalStencils(const StencilGPU &s, const Buffer &input, Buffer &output,
                  size_t offset, cudaStream_t stream) {
  if (s.count)
    stencils<<<(s.count + 127) / 128, 128, 0, stream>>>(
        s.count, ptr<int>(s.offsets.p), ptr<int>(s.indices.p),
        ptr<float>(s.weights.p), ptr<float3>(input.p),
        ptr<float3>(output.p) + offset);
}
void evaluatePoints(const MeshGPU& mesh,FrameSample sample,Buffer& control,
                    Buffer& quad,Buffer& points,cudaStream_t stream,BuildPool* pool=nullptr) {
  const auto& topology=mesh.topology;
  const auto count=unsigned(mesh.mesh->frames[0].size());
  control.reserve(size_t(count)*sizeof(float3),stream,pool);
  animate<<<(count+127)/128,128,0,stream>>>(ptr<float3>(mesh.frames.p),count,
      sample.first,sample.second,sample.blend,ptr<float3>(control.p));
  points.reserve(size_t(mesh.pointCount())*sizeof(float3),stream,pool);
  const Buffer* input=&control;
  if(topology.quadrangulation.size()) {
    quad.reserve(size_t(topology.controlCount)*sizeof(float3),stream,pool);
    evalStencils(mesh.quadrangulation,control,quad,0,stream);input=&quad;
  }
  check(cudaMemcpyAsync(ptr<void>(points.p),ptr<void>(input->p),
      size_t(topology.controlCount)*sizeof(float3),cudaMemcpyDeviceToDevice,stream));
  if (!mesh.deferred.offsets)
    evalStencils(mesh.refinement,*input,points,topology.controlCount,stream);
}
struct MotionDescriptor {
  Evaluation current,previous;
  unsigned valid;
};
// Both poses share topology and the same parametric hit. For an
// undisplaced limit surface, only positions contribute to the motion.
__device__ float3 previousHit(const MotionDescriptor &object, unsigned face, float2 uv, float3 hit) {
  const auto &e = object.current;
  const auto index = patchAt(e, e.faces[face].root, uv);
  if (index < 0)
    return hit;
  const auto p = e.patches[index];
  const auto param = OsdPatchParamInit(p.field0, p.field1, 0);
  float w[20], wu[20], wv[20], wuu[20], wuv[20], wvv[20];
  const int n = OsdEvaluatePatchBasis(int(p.type), param, uv.x, uv.y,
                                      w, wu, wv, wuu, wuv, wvv);
  const auto d = e.deferred;
  float3 current{}, previous{};
  for (int k = 0; k < n; ++k) {
    if (w[k] == 0)
      continue;
    const unsigned id = e.indices[p.offset + k];
    float3 a{}, b{};
    if (id < d.controls) {
      a = e.points[id];
      b = object.previous.points[id];
    } else {
      const unsigned i = id - d.controls;
      for (int j = d.offsets[i]; j < d.offsets[i + 1]; ++j) {
        const int source = d.indices[j];
        a += d.weights[j] * e.points[source];
        b += d.weights[j] * object.previous.points[source];
      }
    }
    current += w[k] * a;
    previous += w[k] * b;
  }
  return previous + (hit - current);
}
// Index the existing GPU descriptors by the same scene slots used by hits.
// Passing this small table by value avoids a per-frame allocation and upload.
struct MotionDirectory {
  const MotionDescriptor* objects[MaxObjects];
};
static_assert(sizeof(MotionDirectory) + sizeof(SurfaceMotionInput) <= 4096);
__global__ void resolveSurfaceMotion(SurfaceMotionInput input,
                                     const __grid_constant__ MotionDirectory directory) {
  const auto pixel = blockIdx.x * blockDim.x + threadIdx.x;
  if (pixel >= input.width * input.height)
    return;
  const unsigned slot = input.hits[pixel].object & ~SurfaceMotionRefracted;
  if (slot >= MaxObjects || !directory.objects[slot])
    return;
  const auto hit = input.hits[pixel];
  const bool refracted=(hit.object & SurfaceMotionRefracted)!=0;
  const auto& object = *directory.objects[slot];
  if(!object.valid || hit.transform==SurfaceMotionInvalid) {
    if (refracted) return;
    input.output[pixel]=make_float2(1.e9f);return;
  }
  // A refracted hit already includes rigid motion. Evaluate the deformation
  // as a vector so object rotation never rotates the optical offset.
  const float3 origin=refracted?make_float3(0.f):hit.point;
  float3 previous=origin;
  if(object.current.animated && object.current.points!=object.previous.points) {
    const unsigned face=hit.face&~SurfaceMotionRaw;
    if(hit.face&SurfaceMotionRaw) {
      const auto f=object.current.faces[face];
      if(object.previous.displace && hasTexture(object.previous.materials[f.material].displacementMap)) {
        // Raw CLAS displaces its three corners before interpolation. Use the
        // same evaluator as construction so motion follows the actual surface.
        float3 a,b,c,normal;
        evaluate(object.previous,face,edgeUV(0,0),a,normal);
        evaluate(object.previous,face,edgeUV(1,0),b,normal);
        evaluate(object.previous,face,edgeUV(2,0),c,normal);
        previous=(1-hit.uv.x-hit.uv.y)*a+hit.uv.x*b+hit.uv.y*c;
      } else previous=(1-hit.uv.x-hit.uv.y)*object.previous.points[f.vertices[0]]+
          hit.uv.x*object.previous.points[f.vertices[1]]+hit.uv.y*object.previous.points[f.vertices[2]];
      if (refracted) {
        float3 a,b,c,normal;
        evaluate(object.current,face,edgeUV(0,0),a,normal);
        evaluate(object.current,face,edgeUV(1,0),b,normal);
        evaluate(object.current,face,edgeUV(2,0),c,normal);
        previous-=(1-hit.uv.x-hit.uv.y)*a+hit.uv.x*b+hit.uv.y*c;
      }
    } else if (object.current.deferred.offsets &&
               (!object.current.displace || !object.current.materials ||
                !hasTexture(object.current.materials[object.current.faces[face].material].displacementMap))) {
      previous = previousHit(object, face, hit.uv, origin);
    } else {
      float3 current,normal;
      evaluate(object.current,face,hit.uv,current,normal);
      evaluate(object.previous,face,hit.uv,previous,normal);
      // Move material displacement with the deformed frame, while preserving
      // the residual between the tessellated hit and the evaluated surface.
      previous+=origin-current;
    }
  }
  if (refracted) {
    const auto* m=input.transforms[hit.transform].previous;
    const float3 delta=make_float3(m[0]*previous.x+m[1]*previous.y+m[2]*previous.z,
                                  m[4]*previous.x+m[5]*previous.y+m[6]*previous.z,
                                  m[8]*previous.x+m[9]*previous.y+m[10]*previous.z);
    surfaceMotionProject(input,pixel,hit.point+delta);
  } else surfaceMotionWrite(input,pixel,hit,previous);
}
} // namespace
struct SurfaceRuntime::Impl {
  struct ModelBank;
  struct MotionPose {
    Buffer points[2],control,quad;
    FrameSample samples[2]{};
    bool valid[2]{};
    int previous=-1,current=-1;
  };
  struct PoseCorners {
    Buffer samples;
    FrameSample sample{};
    bool valid = false, sourceMaterials = false;
  };
  struct Model {
    std::shared_ptr<MeshGPU> mesh;
    float offset = 0;
    std::vector<Matrix> transforms;
    std::shared_ptr<ModelBank> snapshots[2];
    std::unique_ptr<PoseCorners> corners;
    std::unique_ptr<MotionPose> motion;
  };
  struct SnowLayer {
    Buffer storage;
    snow::Deposit field{};
    float cover = -1.f;
  };
  struct ModelBank {
    std::shared_ptr<SnowLayer> snow;
    bool paired = false;
    snow::TrackMap tracks;
    Buffer control, quad, refined, rates, offsets, prefix, transforms, storage;
    struct Span {
      CUdeviceptr p = 0;
      size_t bytes = 0;
    } attributes, clusters, clas, clasHandles, gas;
    size_t requiredStorage = 0;
    Counts total;
    OptixAccelBufferSizes gasSizes{};
    unsigned allocatedClusters = 0, sbtLimit = ~0u;
    std::vector<float> transformUpload;
    unsigned placementCount = 0;
    Buffer gasHandle;
    Event read, auxiliary;
    bool wasRead = false, wasAuxiliary = false;
    static bool excessStorage(size_t capacity, size_t required) {
      return zeno::gpu_memory::excessCapacity(capacity, required) ||
          (zeno::gpu_memory::rendererMemoryPressure.load(std::memory_order_relaxed) > .70f &&
           capacity > required && capacity - required >= zeno::gpu_memory::MiB);
    }
    void layout() {
      size_t bytes = 0;
      const auto place = [&](Span &span, size_t size) {
        bytes = (bytes + OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT - 1) &
                ~(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT - 1);
        span = {CUdeviceptr(bytes), size};
        bytes += size;
      };
      place(attributes, size_t(total.vertices) * sizeof(Vertex));
      place(clusters, size_t(total.clusters) * sizeof(Cluster));
      place(clasHandles, size_t(total.clusters) * sizeof(CUdeviceptr));
      place(clas, size_t(total.clasBytes));
      place(gas, gasSizes.outputSizeInBytes);
      requiredStorage = bytes;
    }
    void allocate(cudaStream_t stream, BuildPool* pool) {
      // Retire a whole pose together. Separately resized arrays can pin large
      // partially free pool blocks after an animation or a close-up.
      storage.resizeForBuild(requiredStorage, stream, pool);
      for (auto *span : {&attributes, &clusters, &clasHandles, &clas, &gas})
        span->p += storage.p;
    }
    void releaseExcess(const ModelBank &front, cudaStream_t stream) {
      if (excessStorage(storage.bytes, front.requiredStorage))
        storage.release(stream);
    }
  };
  struct AccelBatch {
    Buffer args, destinations, copies;
    std::vector<HandleCopy> copyUpload;
    std::vector<OptixClusterAccelBuildInputClustersArgs> gasUpload;
    std::vector<CUdeviceptr> destinationUpload;
    void clear() {
      copyUpload.clear();
      gasUpload.clear();
      destinationUpload.clear();
    }
    size_t bytes() const {
      return args.bytes + destinations.bytes + copies.bytes;
    }
    void release(cudaStream_t stream) {
      args.release(stream);
      destinations.release(stream);
      copies.release(stream);
    }
  };
  struct Bank {
    std::vector<std::shared_ptr<ModelBank>> models;
    std::vector<bool> reused, compareRates, evaluated;
    Buffer gasHandles, handleSources, instances, instanceModels, ias, temp{true};
    AccelBatch clasBuild, triangleBuild, gasBuild;
    std::vector<CUdeviceptr> handleSourceUpload;
    OptixTraversableHandle handle = 0;
    Pinned<SelectionReceipt> receipts;
    Buffer deviceReceipts;
    Pinned<CUdeviceptr> singleHandle;
    Event deferredEvaluateBegin{true}, deferredEvaluateEnd{true};
    bool deferredEvaluation = false;
    Event selected{true}, selectBegin{true}, done, read, auxiliary, begin{true}, evaluateEnd{true},
        selectEnd{true}, tessellateEnd{true}, clasEnd{true}, gasEnd{true},
        iasEnd{true};
    bool wasRead = false, wasAuxiliary = false;
    SurfaceStats stats;
    uint64_t requestedUpdate = 0, poseGeneration = 0;
    std::vector<Matrix> placements;
    std::vector<InstancePlacement> authoredInstances;
    float frame = 0;
    Playback playback = Playback::Loop;
    bool isIAS = false;
    std::vector<Object> objects;
    std::vector<OptixInstance> instanceUpload;
  };
  cudaStream_t stream{};
  // Keep transient construction data out of the ray-visible allocation pool.
  // Otherwise small persistent allocations can strand GiB of free build data
  // in the same physical backing pages after a close-up or animation playback.
  BuildPool buildPool;
  // Back-bank resizes must not make renderer allocations in the default pool
  // wait for an unrelated tessellation/build through allocator reuse fences.
  BuildPool outputPool{128 * zeno::gpu_memory::MiB};
  SourceScene prototype, source;
  std::vector<InstancePlacement> authoredInstances;
  std::vector<Model> models;
  std::vector<unsigned> instanceModels;
  unsigned firstSlot = 0;
  Bank banks[2];
  Buffer motionDescriptors;
  int motionActive=-1;
  Pinned<MotionDescriptor> motionUpload;
  Event motionCopied;
  bool haveMotionCopy=false,haveMotionHistory=false,retainMotionPoints=false;
  bool motionSourceMaterials=false,previousMotionSourceMaterials=false;
  int active = -1, pending = -1;
  uint64_t revision = 0, contentRevision = 0;
  uint64_t updates = 0, evaluatedPoses = 0, comparedFaces = 0,
           changedFaces = 0, rebuiltClusters = 0;
  uint64_t poseGeneration = 0;
  float requestedFrame = 0;
  Playback requestedPlayback = Playback::Loop;
  unsigned maxSbt = ~0u;
  Buffer buildPositions, templateData, templateHandles, templateArgs, templateSizes,
      templateSizeArgs, scratch, rawIndices;
  std::vector<unsigned char> rawIndexUpload;
  size_t rawClusterBytes = 0;
  Pinned<OptixClusterAccelBuildInputGridsArgs> templateUpload;
  Textures textures;
  SurfaceSettings planned;
  water::View plannedView{};
  bool havePlan = false;
  struct Selection {
    int bank = -1;
    unsigned maxSbt = 0, rateLimit = MaxSegmentRate;
    bool refineTracks = false;
    float effective = 2;
    double submitMs = 0;
    SurfaceSettings settings;
    water::View view{};
  } selection;
  Evaluation evaluation(const Bank &, size_t, bool) const;
  CornerSample *cornerSamples(size_t) const;
  void evaluatePose(Bank &, size_t, const SurfaceSettings &, bool);
  void queueSelection();
  void prepareMotion(MotionDirectory&);
  void finishSelection(OptixDeviceContext, bool wait = true);
  explicit Impl(const std::string &path, bool subdivision, unsigned slot,
                const std::vector<InstancePlacement> &instances,
                ShadingTextureLoader shadingTextures,const SnowSource* snowSource)
      : prototype(snowSource ? snowReceivers(*snowSource) : readScene(std::filesystem::u8path(path))),
        source(instanceScene(prototype, instances)), authoredInstances(instances),
        textures(std::move(shadingTextures)), firstSlot(slot) {
    // Keep OptiX scratch in separate arenas from build arguments and vertices.
    scratch.dedicatedScratch = true;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::map<const MeshSource *, std::shared_ptr<MeshGPU>> meshes;
    for (const auto &instance : source.instances) {
      auto &mesh = meshes[instance.mesh.get()];
      if (!mesh)
        mesh = std::make_shared<MeshGPU>(instance.mesh, subdivision, stream,snowSource);
      unsigned index = 0;
      for (; index < models.size(); ++index)
        if (models[index].mesh == mesh &&
            models[index].offset == instance.frameOffset)
          break;
      if (index == models.size())
        models.push_back({mesh, instance.frameOffset, {}});
      models[index].transforms.push_back(instance.transform);
      instanceModels.push_back(index);
    }
    if (firstSlot + models.size() > MaxObjects)
      throw std::runtime_error(
          "Mega surfaces exceed their cluster-ID directory");
    // Resolve roles and the complete UV domain before loading any table.
    // Dense compatibility shading can share a full mip chain with height;
    // streamed shading keeps geometry-critical height residency independent.
    for (const auto& [_, mesh] : meshes)
      textures.prepare(mesh->mesh->materialTable,&mesh->topology.faces);
    check(cudaStreamSynchronize(stream));
  }
  ~Impl() {
    if (stream)
      cudaStreamSynchronize(stream);
    for (auto &b : banks) {
      if (b.wasRead)
        cudaEventSynchronize(b.read.event);
      if (b.wasAuxiliary)
        cudaEventSynchronize(b.auxiliary.event);
    }
    models.clear();
    if (stream)
      cudaStreamDestroy(stream);
  }
  bool needsIAS() const {
    return source.instances.size() != 1 ||
           source.instances.front().transform != Identity;
  }
  void build(OptixDeviceContext context, OptixClusterAccelBuildInput input,
             CUdeviceptr args, Buffer &output, CUdeviceptr handles,
             const OptixAccelBufferSizes *cached = nullptr) {
    OptixAccelBufferSizes sizes{};
    if (cached)
      sizes = *cached;
    else
      check(optixClusterAccelComputeMemoryUsage(
          context, OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS, &input,
          &sizes));
    output.reserve(sizes.outputSizeInBytes, stream);
    scratch.reserve(sizes.tempSizeInBytes, stream, &buildPool);
    OptixClusterAccelBuildModeDesc mode{};
    mode.mode = OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS;
    mode.implicitDest.outputBuffer = output.p;
    mode.implicitDest.outputBufferSizeInBytes = output.bytes;
    mode.implicitDest.tempBuffer = scratch.p;
    mode.implicitDest.tempBufferSizeInBytes = scratch.bytes;
    mode.implicitDest.outputHandlesBuffer = handles;
    check(optixClusterAccelBuild(context, stream, &mode, &input, args, 0, 0));
  }
  void templates(OptixDeviceContext context, unsigned sbt) {
    if (templateData.p && sbt == maxSbt)
      return;
    templateUpload.reserve(4);
    for (unsigned i = 0; i < 4; ++i) {
      auto &a = templateUpload.data[i];
      a = {};
      a.dimensions[0] = a.dimensions[1] = 1u << i;
      a.basePrimitiveInfo.primitiveFlags =
          OPTIX_CLUSTER_ACCEL_PRIMITIVE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
    }
    templateArgs.reserve(4 * sizeof(*templateUpload.data), stream);
    templateHandles.reserve(4 * sizeof(CUdeviceptr), stream);
    check(cudaMemcpyAsync(ptr<void>(templateArgs.p), templateUpload.data,
                          4 * sizeof(*templateUpload.data),
                          cudaMemcpyHostToDevice, stream));
    OptixClusterAccelBuildInput input{};
    input.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_TEMPLATES_FROM_GRIDS;
    input.grids.flags = GridBuildFlags;
    input.grids.maxArgCount = 4;
    input.grids.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.grids.maxWidth = input.grids.maxHeight = 8;
    input.grids.maxSbtIndexValue = sbt;
    build(context, input, templateArgs.p, templateData, templateHandles.p);
    // Template instantiation sizes are topology dependent. Query four grid
    // sizes once, then use their exact sizes for every animated instance.
    templateSizes.reserve(4 * sizeof(unsigned), stream);
    templateSizeArgs.reserve(
        4 * sizeof(OptixClusterAccelBuildInputTemplatesArgs), stream);
    templateSizeArguments<<<1, 4, 0, stream>>>(
        ptr<CUdeviceptr>(templateHandles.p),
        ptr<OptixClusterAccelBuildInputTemplatesArgs>(templateSizeArgs.p));
    input = {};
    input.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TEMPLATES;
    input.triangles.flags = GridBuildFlags;
    input.triangles.maxArgCount = 4;
    input.triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangles.maxSbtIndexValue = sbt;
    input.triangles.maxUniqueSbtIndexCountPerArg = 1;
    input.triangles.maxTriangleCountPerArg = 128;
    input.triangles.maxVertexCountPerArg = 81;
    OptixAccelBufferSizes sizes{};
    check(optixClusterAccelComputeMemoryUsage(
        context, OPTIX_CLUSTER_ACCEL_BUILD_MODE_GET_SIZES, &input, &sizes));
    scratch.reserve(sizes.tempSizeInBytes, stream, &buildPool);
    OptixClusterAccelBuildModeDesc mode{};
    mode.mode = OPTIX_CLUSTER_ACCEL_BUILD_MODE_GET_SIZES;
    mode.getSize.outputSizesBuffer = templateSizes.p;
    mode.getSize.outputSizesStrideInBytes = sizeof(unsigned);
    mode.getSize.tempBuffer = scratch.p;
    mode.getSize.tempBufferSizeInBytes = scratch.bytes;
    check(optixClusterAccelBuild(context, stream, &mode, &input,
                                 templateSizeArgs.p, 0, 0));
    // All raw clusters use the same immutable face-local indexed topology.
    // Size the full cluster conservatively; the final partial cluster can use
    // the same allocation stride without a per-animation sizing readback.
    if (!rawIndices.p) {
      rawIndexUpload.resize(3 * RawClusterTriangles);
      for (unsigned i = 0; i < rawIndexUpload.size(); ++i)
        rawIndexUpload[i] = static_cast<unsigned char>(i);
      rawIndices.upload(rawIndexUpload, stream);
    }
    input = triangleInput(1, RawClusterTriangles, 3 * RawClusterTriangles, sbt);
    check(optixClusterAccelComputeMemoryUsage(
        context, OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS, &input, &sizes));
    rawClusterBytes = (sizes.outputSizeInBytes + OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT - 1) &
                      ~(size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT) - 1);
    maxSbt = sbt;
  }
  static OptixClusterAccelBuildInput triangleInput(unsigned count, unsigned triangles,
                                                   unsigned vertices, unsigned sbt) {
    OptixClusterAccelBuildInput input{};
    input.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TRIANGLES;
    auto &t = input.triangles;
    t.flags = OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
    t.maxArgCount = count;
    t.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    t.maxSbtIndexValue = sbt;
    t.maxUniqueSbtIndexCountPerArg = 1;
    t.maxTriangleCountPerArg = RawClusterTriangles;
    t.maxVertexCountPerArg = 3 * RawClusterTriangles;
    t.maxTotalTriangleCount = triangles;
    t.maxTotalVertexCount = vertices;
    return input;
  }
  void buildBatch(OptixDeviceContext context,
                  const OptixClusterAccelBuildInput &input, AccelBatch &batch) {
    if (batch.copyUpload.empty())
      return;
    OptixAccelBufferSizes sizes{};
    check(optixClusterAccelComputeMemoryUsage(
        context, OPTIX_CLUSTER_ACCEL_BUILD_MODE_EXPLICIT_DESTINATIONS, &input,
        &sizes));
    scratch.reserve(sizes.tempSizeInBytes, stream, &buildPool);
    OptixClusterAccelBuildModeDesc mode{};
    mode.mode = OPTIX_CLUSTER_ACCEL_BUILD_MODE_EXPLICIT_DESTINATIONS;
    mode.explicitDest.tempBuffer = scratch.p;
    mode.explicitDest.tempBufferSizeInBytes = scratch.bytes;
    mode.explicitDest.destAddressesBuffer = batch.destinations.p;
    // The destination array becomes the handles array, matching optix-subd.
    mode.explicitDest.destAddressesStrideInBytes = sizeof(CUdeviceptr);
    mode.explicitDest.outputHandlesBuffer = batch.destinations.p;
    mode.explicitDest.outputHandlesStrideInBytes = sizeof(CUdeviceptr);
    check(optixClusterAccelBuild(context, stream, &mode, &input, batch.args.p,
                                 0, 0));
    // Copies preserve per-pose ownership. Reused static poses can retain their
    // CLAS/GAS across later batches without pinning an entire old batch arena.
    batch.copies.upload(batch.copyUpload, stream, &buildPool);
    unsigned count = 0;
    for (const auto &copy : batch.copyUpload)
      count = std::max(count, copy.count);
    copyHandles<<<dim3((count + 127) / 128, unsigned(batch.copyUpload.size())),
                  128, 0, stream>>>(ptr<HandleCopy>(batch.copies.p));
  }
  void publish() {
    auto &b = banks[pending];
    // Normal publication already observed this event ready. Synchronizing the
    // ready event also lets CUDA retire the stream's frees for pool reclamation.
    // Initial/binding-change publication retains its existing blocking rule.
    check(cudaEventSynchronize(b.done.event));
    buildPool.maintain(true);
    outputPool.maintain(true);
    if (active < 0 || b.poseGeneration != banks[active].poseGeneration ||
        b.placements != banks[active].placements ||
        b.authoredInstances != banks[active].authoredInstances)
      ++contentRevision;
    b.stats.contentRevision = contentRevision;
    active = pending;
    pending = -1;
    if (!b.isIAS)
      b.handle = *b.singleHandle.data;
    b.stats.version = ++revision;
    b.stats.publicationAgeUpdates = unsigned(updates - b.requestedUpdate);
    b.stats.pending = false;
    check(cudaEventElapsedTime(&b.stats.evaluateMs, b.begin.event,
                               b.evaluateEnd.event));
    if (b.deferredEvaluation) {
      float lateMs = 0;
      check(cudaEventElapsedTime(&lateMs, b.deferredEvaluateBegin.event, b.deferredEvaluateEnd.event));
      b.stats.evaluateMs += lateMs;
    }
    check(cudaEventElapsedTime(&b.stats.tessellateMs, b.selectEnd.event,
                               b.tessellateEnd.event));
    check(cudaEventElapsedTime(&b.stats.clasMs, b.tessellateEnd.event,
                               b.clasEnd.event));
    check(
        cudaEventElapsedTime(&b.stats.gasMs, b.clasEnd.event, b.gasEnd.event));
    check(cudaEventElapsedTime(&b.stats.iasMs, b.gasEnd.event, b.iasEnd.event));
  }
};
SurfaceRuntime::SurfaceRuntime(const std::string &path, bool subd,
                               unsigned slot,
                               const std::vector<InstancePlacement> &instances,
                               ShadingTextureLoader textures,const SnowSource* snowSource)
    : impl(std::make_unique<Impl>(path, subd, slot, instances, std::move(textures),snowSource)) {}
SurfaceRuntime::~SurfaceRuntime() = default;

Evaluation SurfaceRuntime::Impl::evaluation(const Bank &b, size_t i, bool displace) const {
  const auto &mesh = *models[i].mesh;
  const auto &m = *b.models[i];
  return {ptr<Face>(mesh.faces.p), ptr<Patch>(mesh.patches.p), ptr<Node>(mesh.nodes.p),
          ptr<int>(mesh.indices.p), ptr<float3>(mesh.terrain ? mesh.terrainPoints.p : m.refined.p), ptr<Material>(mesh.materials.p),
          mesh.linear || mesh.snowReceiver, mesh.mesh->frames.size() > 1, displace, mesh.deferred};
}
CornerSample *SurfaceRuntime::Impl::cornerSamples(size_t i) const {
  const auto &cache = models[i].corners;
  return cache ? ptr<CornerSample>(cache->samples.p) : nullptr;
}
void SurfaceRuntime::Impl::evaluatePose(Bank &b, size_t i, const SurfaceSettings &settings, bool withCorners) {
  auto &p = *this;
  auto &model = p.models[i];
  auto &mesh = *model.mesh;
  auto &m = *b.models[i];
  const auto &t = mesh.topology;
  const auto sample = animationSample(double(settings.frame) + model.offset,
                                      unsigned(mesh.mesh->frames.size()), settings.playback);
  const auto faces = unsigned(t.faces.size());
  if(!mesh.terrain || !mesh.terrainPoints.p) {
    ++p.evaluatedPoses;
    evaluatePoints(mesh, sample, m.control, m.quad, m.refined, p.stream, &p.buildPool);
    if(mesh.terrain)
      mesh.terrainPoints.swap(m.refined);
  }
  if (withCorners && !mesh.linear) {
    if (!model.corners)
      model.corners = std::make_unique<Impl::PoseCorners>();
    auto &cache = *model.corners;
    if (!cache.valid || !cache.samples.p ||
        cache.sample.first != sample.first || cache.sample.second != sample.second ||
        cache.sample.blend != sample.blend ||
        cache.sourceMaterials != settings.sourceMaterials) {
      // Pose-local endpoints are shared by both ray banks and do not depend
      // on the camera's grid rates. Keep one copy across camera-only updates.
      cache.samples.reserve(size_t(faces) * 4 * sizeof(CornerSample), p.stream,
                             &p.outputPool);
      evaluateCorners<<<(faces + 31) / 32, 128, 0, p.stream>>>(
          p.evaluation(b, i, settings.sourceMaterials), faces, p.cornerSamples(i));
      cache.sample = sample;
      cache.sourceMaterials = settings.sourceMaterials;
      cache.valid = true;
    }
  }
  b.evaluated[i] = true;
}
void SurfaceRuntime::Impl::queueSelection() {
  auto &p = *this;
  auto &b = p.banks[p.selection.bank];
  const auto view = p.selection.view;
  const float effective = p.selection.effective;
  b.selectBegin.record(p.stream);
  bool needsScan = false;
  for (size_t i = 0; i < p.models.size(); ++i) {
    auto &receipt = b.receipts.data[i];
    receipt = {};
    if (b.reused[i]) {
      receipt.total = b.models[i]->total;
      continue;
    }
    auto &m = *b.models[i];
    const auto count = unsigned(p.models[i].mesh->topology.faces.size());
    if (p.models[i].mesh->linear) {
      // Raw topology is camera independent and identical for every pose. No
      // face-rate array, scan or GPU-to-host selection receipt is necessary.
      const uint64_t clusters = (uint64_t(count) + RawClusterTriangles - 1) / RawClusterTriangles;
      receipt.total = {clusters, uint64_t(count) * 3, count,
                       clusters * p.rawClusterBytes, 1, 0, 0};
      continue;
    }
    const unsigned blocks = (count + ScanFaces - 1) / ScanFaces;
    auto *prefix = ptr<Counts>(m.prefix.p);
    const float reliefRatio = m.tracks.relief.p
        ? effective / p.selection.settings.edgePixels : 0.f;
    selectFaces<<<blocks, ScanFaces, 0, p.stream>>>(
        ptr<unsigned char>(p.models[i].mesh->minimumRates.p), p.cornerSamples(i),
        ptr<float>(m.transforms.p), m.placementCount,
        make_float3(view.eye[0], view.eye[1], view.eye[2]), view.projection,
        effective, ptr<unsigned>(m.rates.p), ptr<unsigned>(p.templateSizes.p), count,
        ptr<FaceOffset>(m.offsets.p), prefix, p.active >= 0
            ? ptr<unsigned>(p.banks[p.active].models[i]->rates.p) : nullptr,
        m.snow ? m.snow->field.scale : 0.f, m.tracks.field, reliefRatio, p.selection.rateLimit,
        p.selection.refineTracks);
    receipt.prefix = prefix;
    receipt.blocks = blocks;
    receipt.paired = m.paired;
    needsScan = true;
  }
  if (needsScan) {
    const size_t bytes = p.models.size() * sizeof(SelectionReceipt);
    b.deviceReceipts.reserve(bytes, p.stream);
    auto *device = ptr<SelectionReceipt>(b.deviceReceipts.p);
    check(cudaMemcpyAsync(device, b.receipts.data, bytes, cudaMemcpyHostToDevice, p.stream));
    scanModels<<<unsigned(p.models.size()), ScanFaces, 0, p.stream>>>(device);
    check(cudaMemcpyAsync(b.receipts.data, device, bytes, cudaMemcpyDeviceToHost, p.stream));
  }
  b.selected.record(p.stream);
}
void SurfaceRuntime::Impl::finishSelection(OptixDeviceContext context, bool wait) {
  auto &p = *this;
  if (p.selection.bank < 0)
    return;
  if (!wait) {
    const auto ready = cudaEventQuery(p.banks[p.selection.bank].selected.event);
    if (ready == cudaErrorNotReady)
      return;
    check(ready);
  }
  struct ClearSelection {
    Impl &p;
    bool keep = false;
    ~ClearSelection() {
      if (!keep)
        p.selection.bank = -1;
    }
  } clear{p};
  const auto start = Clock::now();
  std::unique_lock<std::recursive_mutex> guard(cluster::renderSubmissionMutex());
  const int next = p.selection.bank;
  auto &b = p.banks[next];
  const auto &settings = p.selection.settings;
  const auto view = p.selection.view;
  const unsigned maxSbt = p.selection.maxSbt;
  for (;;) {
    guard.unlock();
    if (wait)
      check(cudaEventSynchronize(b.selected.event));
    guard.lock();
    float selectionMs = 0;
    check(cudaEventElapsedTime(&selectionMs, b.selectBegin.event, b.selected.event));
    b.stats.selectMs += selectionMs;
    uint64_t estimated = 0, optional = 0;
    bool minimum = true;
    for (size_t i = 0; i < p.models.size(); ++i) {
      const auto count = b.receipts.data[i].total;
      // GET_SIZES accounts for the selected grid template as well as raw
      // triangles. Dense grids can require several times the old 704-byte
      // per-cluster estimate, so use the receipt's actual CLAS storage.
      estimated += 2 * count.bankBytes();
      if (!b.reused[i])
        optional += 2 * count.optionalBytes;
      minimum &= count.maxRate <= 1;
    }
    const uint64_t budget = uint64_t(settings.budgetMiB) << 20;
    if (estimated <= budget) {
      // Re-scan only if the entire upgrade fits. Keep every other face at
      // its accepted rate and let the normal stitching pass join the edges.
      if (!optional || optional > budget - estimated || p.selection.refineTracks)
        break;
      p.selection.refineTracks = true;
    } else {
      if (minimum || p.selection.rateLimit == 1)
        throw std::runtime_error("Mega surface budget cannot hold a complete coarsest surface");
      // Inside a face's bounding sphere its projected demand can stay saturated
      // through many pixel-error retries. Once the 3x relief allowance is spent,
      // shrink the largest allowed grid too. A limit of one selects the actual
      // topology minima, so only an over-budget minimum can fail.
      if (p.selection.effective >= MaxReliefRatio * settings.edgePixels)
        p.selection.rateLimit /= 2;
      p.selection.effective *= 1.5f;
      b.stats.qualityLimited = true;
    }
    p.queueSelection();
    if (!wait) {
      // A budget retry is another asynchronous selection, not a reason to
      // stall the viewport. Keep this single job and the complete front bank.
      clear.keep = true;
      return;
    }
  }
  for (size_t i = 0; i < p.models.size(); ++i) {
    if (!b.reused[i] && p.active >= 0) {
      p.comparedFaces += p.models[i].mesh->topology.faces.size();
      p.changedFaces += b.receipts.data[i].total.changedFaces;
    }
    if (b.reused[i] || !b.compareRates[i] ||
        (b.receipts.data[i].total.flags & RatesChanged))
      continue;
    // A camera move need not change the quantized grid. With the same pose
    // and every face rate unchanged, its CLAS, normals and stitched UVs are
    // identical. Keep the complete published mesh and retire selection inputs.
    auto &m = *b.models[i];
    m.control.release(p.stream);
    m.quad.release(p.stream);
    m.refined.release(p.stream);
    m.offsets.release(p.stream);
    m.prefix.release(p.stream);
    m.transforms.release(p.stream);
    // Selection has completed after this bank's reader fences. Reusing the
    // front must not pin an oversized inactive bank left by a close-up.
    m.releaseExcess(*p.banks[p.active].models[i], p.stream);
    b.models[i] = p.banks[p.active].models[i];
    b.reused[i] = true;
  }
  if (std::all_of(b.reused.begin(), b.reused.end(),
                  [](bool reused) { return reused; })) {
    p.planned = settings;
    p.plannedView = view;
    return;
  }
  Counts buildTotals{}, gridTotals{}, triangleTotals{};
  unsigned buildModels = 0, maxModelClusters = 0;
  for (size_t i = 0; i < p.models.size(); ++i) {
    auto &m = *b.models[i];
    m.total = b.receipts.data[i].total;
    if (!m.total.clusters || m.total.clusters >= ObjectSpan ||
        m.total.vertices > UINT32_MAX || m.total.triangles > UINT32_MAX)
      throw std::runtime_error(
          "Mega surface exceeds its complete-cut cluster capacity");
    b.stats.qualityLimited |= (m.total.flags & RateCapped) != 0;
    b.stats.clusters += unsigned(m.total.clusters);
    b.stats.triangles += unsigned(m.total.triangles);
    b.stats.maxSegments = std::max(b.stats.maxSegments, m.total.maxRate);
    if (!b.reused[i]) {
      buildTotals = buildTotals + m.total;
      auto &totals = p.models[i].mesh->linear ? triangleTotals : gridTotals;
      totals = totals + m.total;
      ++buildModels;
      maxModelClusters = std::max(maxModelClusters, unsigned(m.total.clusters));
    }
  }
  if (buildTotals.clusters > UINT32_MAX || buildTotals.triangles > UINT32_MAX ||
      buildTotals.vertices > UINT32_MAX)
    throw std::runtime_error(
        "Mega surface batch exceeds the OptiX build limits");
  p.rebuiltClusters += buildTotals.clusters;
  bool retiredStorage = false;
  for (size_t i = 0; i < p.models.size(); ++i) {
    if (b.reused[i])
      continue;
    auto &m = *b.models[i];
    const auto count = unsigned(m.total.clusters);
    if (m.allocatedClusters != count || m.sbtLimit != maxSbt) {
      OptixClusterAccelBuildInput gas{};
      gas.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_GASES_FROM_CLUSTERS;
      gas.clusters.flags = OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
      gas.clusters.maxArgCount = 1;
      gas.clusters.maxTotalClusterCount = gas.clusters.maxClusterCountPerArg = count;
      check(optixClusterAccelComputeMemoryUsage(
          context, OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS, &gas,
          &m.gasSizes));
      m.allocatedClusters = count;
      m.sbtLimit = maxSbt;
    }
    m.layout();
    if (m.storage.p &&
        (m.requiredStorage > m.storage.bytes ||
         Impl::ModelBank::excessStorage(m.storage.bytes, m.requiredStorage))) {
      m.storage.release(p.stream);
      retiredStorage = true;
    }
  }
  if (retiredStorage) {
    // Selection already fenced the old bank's readers. Retire all replaced
    // poses before allocating any new output, rather than interleaving frees
    // with each preceding pose's tessellation. Only these completed inputs
    // and frees are on the build stream here; current rays use the front bank.
    guard.unlock();
    check(cudaStreamSynchronize(p.stream));
    guard.lock();
  }
  b.deferredEvaluateBegin.record(p.stream);
  for (size_t i = 0; i < p.models.size(); ++i)
    if (!b.reused[i] && !b.evaluated[i]) {
      p.evaluatePose(b, i, settings, false);
      b.deferredEvaluation = true;
    }
  b.deferredEvaluateEnd.record(p.stream);
  b.selectEnd.record(p.stream);
  auto &clasBatch = b.clasBuild;
  auto &triangleBatch = b.triangleBuild;
  auto &gasBatch = b.gasBuild;
  clasBatch.clear();
  triangleBatch.clear();
  gasBatch.clear();
  clasBatch.args.reserve(size_t(gridTotals.clusters) *
                             sizeof(OptixClusterAccelBuildInputTemplatesArgs),
                         p.stream, &p.buildPool);
  clasBatch.destinations.reserve(
      size_t(gridTotals.clusters) * sizeof(CUdeviceptr), p.stream, &p.buildPool);
  triangleBatch.args.reserve(size_t(triangleTotals.clusters) * sizeof(OptixClusterAccelBuildInputTrianglesArgs),
                              p.stream, &p.buildPool);
  triangleBatch.destinations.reserve(size_t(triangleTotals.clusters) * sizeof(CUdeviceptr),
                                      p.stream, &p.buildPool);
  gasBatch.destinations.reserve(size_t(buildModels) * sizeof(CUdeviceptr),
                                p.stream, &p.buildPool);
  p.buildPositions.reserve(size_t(buildTotals.vertices) * sizeof(float3),p.stream, &p.buildPool);
  size_t positionOffset = 0;
  unsigned clusterOffset = 0, triangleOffset = 0;
  b.objects.clear();
  b.handleSourceUpload.clear();
  for (size_t i = 0; i < p.models.size(); ++i) {
    auto &m = *b.models[i];
    const auto &mesh = *p.models[i].mesh;
    const auto count = unsigned(m.total.clusters);
    if (!b.reused[i]) {
      m.gasHandle.reserve(sizeof(CUdeviceptr), p.stream);
      const auto positions=p.buildPositions.p+positionOffset;
      positionOffset+=size_t(m.total.vertices)*sizeof(float3);
      m.allocate(p.stream, &p.outputPool);
      const auto faceCount = unsigned(mesh.topology.faces.size());
      auto &batch = mesh.linear ? triangleBatch : clasBatch;
      auto &offset = mesh.linear ? triangleOffset : clusterOffset;
      if (mesh.linear) {
        describeTriangles<<<(count + 127) / 128, 128, 0, p.stream>>>(
            faceCount, (p.firstSlot + unsigned(i)) * ObjectSpan, settings.sbt,
            p.rawIndices.p, ptr<float3>(positions), ptr<Cluster>(m.clusters.p),
            ptr<OptixClusterAccelBuildInputTrianglesArgs>(batch.args.p) + offset,
            m.clas.p, p.rawClusterBytes, ptr<CUdeviceptr>(batch.destinations.p) + offset);
        fillTrianglePoints<<<(3 * faceCount + 127) / 128, 128, 0, p.stream>>>(
            p.evaluation(b, i, settings.sourceMaterials), faceCount, ptr<float3>(positions), ptr<Vertex>(m.attributes.p));
      } else {
        const bool terrainOnly = mesh.terrain && !m.paired;
        describeClusters<<<(faceCount + 127) / 128, 128, 0, p.stream>>>(
            faceCount, ptr<unsigned>(m.rates.p), ptr<FaceOffset>(m.offsets.p), ptr<Counts>(m.prefix.p),
            ptr<CUdeviceptr>(p.templateHandles.p),
            (p.firstSlot + unsigned(i)) * ObjectSpan, terrainOnly ? settings.terrainSbt : settings.sbt,
            ptr<float3>(positions), ptr<Cluster>(m.clusters.p),
            ptr<OptixClusterAccelBuildInputTemplatesArgs>(clasBatch.args.p) +
                clusterOffset,
            ptr<unsigned>(p.templateSizes.p), m.clas.p,
            ptr<CUdeviceptr>(clasBatch.destinations.p) + clusterOffset);
        const unsigned grids=m.paired ? count/2 : count;
        const unsigned vertices=unsigned(m.paired ? m.total.vertices/2 : m.total.vertices);
        if(m.paired) {
          describeTerrain<<<(grids+127)/128,128,0,p.stream>>>(grids,vertices,m.total.clasBytes/2,
              settings.terrainSbt,ptr<Cluster>(m.clusters.p),
              ptr<OptixClusterAccelBuildInputTemplatesArgs>(clasBatch.args.p)+clusterOffset,
              ptr<CUdeviceptr>(clasBatch.destinations.p)+clusterOffset);
        }
        fillClusterPoints<8><<<(grids + 15) / 16, dim3(8, 16), 0, p.stream>>>(
            p.evaluation(b, i, settings.sourceMaterials), grids, p.cornerSamples(i),
            ptr<unsigned>(m.rates.p),
            ptr<Cluster>(m.clusters.p),
            ptr<float3>(positions), ptr<Vertex>(m.attributes.p));
        if(m.snow && !terrainOnly) {
          auto deposit=m.snow->field;
          deposit.tracks=m.tracks.field;
          snow::displace<<<(vertices+127)/128,128,0,p.stream>>>(
              deposit,vertices,ptr<float3>(positions),ptr<Vertex>(m.attributes.p),m.paired);
          check(cudaGetLastError());
        }
      }
      // Release construction inputs after their last consumers on this stream.
      // Keep refined animated points only until motion resolution takes ownership;
      // otherwise both banks pin every character's high-water allocation.
      // Rates remain for stitched UV reconstruction.
      m.control.release(p.stream);
      m.quad.release(p.stream);
      if(!p.retainMotionPoints || mesh.mesh->frames.size()<2)m.refined.release(p.stream);
      m.offsets.release(p.stream);
      m.prefix.release(p.stream);
      m.transforms.release(p.stream);
      batch.copyUpload.push_back(
          {batch.destinations.p +
               size_t(offset) * sizeof(CUdeviceptr),
           m.clasHandles.p, count});
      const auto gasIndex = gasBatch.gasUpload.size();
      gasBatch.gasUpload.push_back({count, 0, m.clasHandles.p});
      gasBatch.destinationUpload.push_back(m.gas.p);
      gasBatch.copyUpload.push_back(
          {gasBatch.destinations.p + gasIndex * sizeof(CUdeviceptr),
           m.gasHandle.p, 1});
      offset += count;
    }
    b.handleSourceUpload.push_back(m.gasHandle.p);
    b.objects.push_back({ptr<Cluster>(m.clusters.p),
                         ptr<Vertex>(m.attributes.p), ptr<Face>(mesh.faces.p),
                         ptr<unsigned>(m.rates.p),
                         ptr<Material>(mesh.materials.p), count,
                         unsigned(mesh.mesh->materialTable.size()),
                         unsigned(settings.sourceMaterials),
                         unsigned(settings.sourceMaterials && mesh.opaqueShadows),
                         mesh.terrain ? (m.paired ? count/2 : 0u) : (m.snow ? count : 0u)});
  }
  b.tessellateEnd.record(p.stream);
  if (gridTotals.clusters) {
    OptixClusterAccelBuildInput input{};
    input.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TEMPLATES;
    input.triangles.flags = GridBuildFlags;
    input.triangles.maxArgCount = unsigned(gridTotals.clusters);
    input.triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangles.maxSbtIndexValue = maxSbt;
    input.triangles.maxUniqueSbtIndexCountPerArg = 1;
    input.triangles.maxTriangleCountPerArg = 128;
    input.triangles.maxVertexCountPerArg = 81;
    input.triangles.maxTotalTriangleCount = unsigned(gridTotals.triangles);
    input.triangles.maxTotalVertexCount = unsigned(gridTotals.vertices);
    p.buildBatch(context, input, clasBatch);
  }
  if (triangleTotals.clusters)
    p.buildBatch(context, p.triangleInput(unsigned(triangleTotals.clusters),
        unsigned(triangleTotals.triangles), unsigned(triangleTotals.vertices), maxSbt), triangleBatch);
  // CLAS owns its built vertex data. Rays use retained normals and shared UVs,
  // so positions need survive only until this stream completes the CLAS build.
  p.buildPositions.release(p.stream);
  b.clasEnd.record(p.stream);
  if (buildModels) {
    gasBatch.args.upload(gasBatch.gasUpload, p.stream, &p.buildPool);
    gasBatch.destinations.upload(gasBatch.destinationUpload, p.stream, &p.buildPool);
    OptixClusterAccelBuildInput input{};
    input.type = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_GASES_FROM_CLUSTERS;
    input.clusters.flags = OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
    input.clusters.maxArgCount = buildModels;
    input.clusters.maxTotalClusterCount = unsigned(buildTotals.clusters);
    input.clusters.maxClusterCountPerArg = maxModelClusters;
    p.buildBatch(context, input, gasBatch);
  }
  b.handleSources.upload(b.handleSourceUpload, p.stream);
  gatherHandles<<<(unsigned(p.models.size()) + 127) / 128, 128, 0, p.stream>>>(
      ptr<CUdeviceptr>(b.handleSources.p), ptr<CUdeviceptr>(b.gasHandles.p),
      unsigned(p.models.size()));
  b.gasEnd.record(p.stream);
  b.isIAS = p.needsIAS();
  if (b.isIAS) {
    auto &instances = b.instanceUpload;
    instances.clear();
    for (size_t i = 0; i < p.source.instances.size(); ++i) {
      OptixInstance instance{};
      std::copy(p.source.instances[i].transform.begin(),
                p.source.instances[i].transform.end(), instance.transform);
      instance.instanceId = unsigned(i);
      instance.visibilityMask = 255;
      instances.push_back(instance);
    }
    b.instances.upload(instances, p.stream);
    b.instanceModels.upload(p.instanceModels, p.stream);
    instanceHandles<<<(unsigned(instances.size()) + 127) / 128, 128, 0,
                      p.stream>>>(
        ptr<OptixInstance>(b.instances.p), ptr<unsigned>(b.instanceModels.p),
        ptr<CUdeviceptr>(b.gasHandles.p), unsigned(instances.size()));
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances = b.instances.p;
    input.instanceArray.numInstances = unsigned(instances.size());
    OptixAccelBuildOptions options{};
    options.operation = OPTIX_BUILD_OPERATION_BUILD;
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    OptixAccelBufferSizes sizes{};
    check(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes));
    b.ias.reserve(sizes.outputSizeInBytes, p.stream);
    b.temp.reserve(sizes.tempSizeInBytes, p.stream, &p.buildPool);
    check(optixAccelBuild(context, p.stream, &options, &input, 1, b.temp.p,
                          b.temp.bytes, b.ias.p, b.ias.bytes, &b.handle,
                          nullptr, 0));
  } else {
    b.singleHandle.reserve(1);
    check(cudaMemcpyAsync(b.singleHandle.data, ptr<void>(b.gasHandles.p),
                          sizeof(CUdeviceptr), cudaMemcpyDeviceToHost,
                          p.stream));
  }
  b.iasEnd.record(p.stream);
  clasBatch.release(p.stream);
  triangleBatch.release(p.stream);
  gasBatch.release(p.stream);
  p.scratch.release(p.stream);
  b.temp.release(p.stream);
  check(cudaGetLastError());
  b.done.record(p.stream);
  b.stats.submitMs =
      p.selection.submitMs + std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  p.pending = next;
  p.planned = settings;
  p.plannedView = view;
  p.havePlan = true;
}
bool SurfaceRuntime::update(OptixDeviceContext context, unsigned maxSbt,
                            const SurfaceSettings &inputSettings,
                            water::View view, bool interactive, bool deferBuild) {
  auto settings = inputSettings;
  if (impl->source.frameCount <= 1)
    settings.frame = 0;
  auto &p = *impl;
  const bool contactChange=settings.snowCover!=p.planned.snowCover ||
                           !sameContacts(settings.contacts,p.planned.contacts);
  bool newPose = p.updates == 0 || contactChange;
  for (const auto &model : p.models) {
    const auto frames = unsigned(model.mesh->mesh->frames.size());
    const auto a = animationSample(double(settings.frame) + model.offset, frames, settings.playback);
    const auto b = animationSample(double(p.requestedFrame) + model.offset, frames, p.requestedPlayback);
    newPose |= a.first != b.first || a.second != b.second || a.blend != b.blend;
  }
  if (newPose)
    ++p.poseGeneration;
  ++p.updates;
  p.requestedFrame = settings.frame;
  p.requestedPlayback = settings.playback;
  p.buildPool.maintain();
  p.outputPool.maintain();
  bool changed = false;
  const bool blocking = !interactive || p.active < 0 || contactChange ||
                        settings.sbt != p.planned.sbt ||
                        settings.terrainSbt != p.planned.terrainSbt ||
                        settings.sourceMaterials != p.planned.sourceMaterials ||
                        maxSbt != p.maxSbt;
  if (!std::isfinite(settings.frame) || !std::isfinite(settings.edgePixels) ||
      settings.edgePixels <= 0 || settings.budgetMiB < 64)
    throw std::runtime_error(
        "Invalid Mega surface animation, screen-space error or memory budget");
  if (settings.sbt > maxSbt || settings.terrainSbt > maxSbt)
    throw std::runtime_error("Mega surface material is outside the SBT range");
  if (p.selection.bank >= 0) {
    if (deferBuild && !blocking)
      return changed;
    p.finishSelection(context);
  }
  if (p.pending >= 0) {
    auto status = cudaEventQuery(p.banks[p.pending].done.event);
    // A camera-only cut can wait. During playback publish the preceding
    // pose before starting the next one, so independent characters cannot
    // silently skip a time step when one build finishes later than another.
    const bool advancing = newPose && p.active >= 0 &&
        p.banks[p.pending].poseGeneration != p.banks[p.active].poseGeneration;
    if (status == cudaErrorNotReady && !blocking && !advancing)
      return false;
    if (status == cudaErrorNotReady)
      check(cudaEventSynchronize(p.banks[p.pending].done.event));
    else
      check(status);
    p.publish();
    changed = true;
  }
  // Selection depends on distance and projection, including every placement.
  if (settings.instances != p.authoredInstances) {
    if (!sameInstancePoses(settings.instances, p.authoredInstances))
      throw std::runtime_error("Mega Geometry instance poses changed without source reconfiguration");
    p.source = instanceScene(p.prototype, settings.instances);
    for (auto &model : p.models) model.transforms.clear();
    for (size_t i = 0; i < p.source.instances.size(); ++i)
      p.models[p.instanceModels[i]].transforms.push_back(p.source.instances[i].transform);
    p.authoredInstances = settings.instances;
  }
  // Rotating a fixed eye does not change this complete, uncullled surface.
  const bool viewDependent = std::any_of(
      p.models.begin(), p.models.end(),
      [](const auto &model) { return !model.mesh->linear; });
  const bool sameView = p.havePlan &&
      (!viewDependent || (view.eye == p.plannedView.eye &&
                          view.projection == p.plannedView.projection));
  if (p.havePlan && sameView && settings == p.planned && maxSbt == p.maxSbt) {
    // A held pose needs only the complete front bank. Under physical memory
    // pressure, return its unused back-bank cache once every reader is done.
    // The next changed cut rebuilds that bank; no current geometry is retired.
    if (zeno::gpu_memory::rendererMemoryPressure.load(std::memory_order_relaxed) > .85f)
      for (size_t i = 0; i < p.models.size(); ++i)
        for (const auto &snapshot : p.models[i].snapshots) {
          if (!snapshot || snapshot == p.banks[p.active].models[i] || !snapshot->storage.p)
            continue;
          const auto ready = [](const Event &event, bool recorded) {
            if (!recorded) return true;
            const auto status = cudaEventQuery(event.event);
            if (status == cudaErrorNotReady) return false;
            check(status);
            return true;
          };
          if (ready(snapshot->read, snapshot->wasRead) &&
              ready(snapshot->auxiliary, snapshot->wasAuxiliary))
            snapshot->storage.release(p.stream);
        }
    return changed;
  }
  const auto start = Clock::now();
  const std::lock_guard<std::recursive_mutex> guard(
      cluster::renderSubmissionMutex());
  const int next = p.active < 0 ? 0 : 1 - p.active;
  auto &b = p.banks[next];
  if (b.wasRead)
    check(cudaStreamWaitEvent(p.stream, b.read.event, 0));
  if (b.wasAuxiliary)
    check(cudaStreamWaitEvent(p.stream, b.auxiliary.event, 0));
  p.templates(context, maxSbt);
  b.stats = {};
  b.requestedUpdate = p.updates;
  b.poseGeneration = p.poseGeneration;
  b.placements = settings.placements;
  b.authoredInstances = settings.instances;
  b.frame = settings.frame;
  b.playback = settings.playback;
  b.stats.objects = unsigned(p.models.size());
  b.stats.pending = true;
  b.begin.record(p.stream);
  const bool compatible =
      p.havePlan && !contactChange && settings.edgePixels == p.planned.edgePixels &&
      settings.budgetMiB == p.planned.budgetMiB &&
      settings.sbt == p.planned.sbt &&
      settings.terrainSbt == p.planned.terrainSbt &&
      settings.sourceMaterials == p.planned.sourceMaterials &&
      settings.instances == p.planned.instances &&
      settings.placements == p.planned.placements;
  b.models.resize(p.models.size());
  b.reused.assign(p.models.size(), false);
  b.compareRates.assign(p.models.size(), false);
  b.evaluated.assign(p.models.size(), false);
  b.deferredEvaluation = false;
  for (size_t i = 0; i < p.models.size(); ++i) {
    auto &model = p.models[i];
    const auto front = p.active < 0 ? std::shared_ptr<Impl::ModelBank>{}
                                    : p.banks[p.active].models[i];
    const auto frames = unsigned(model.mesh->mesh->frames.size());
    const auto sample = animationSample(double(settings.frame) + model.offset,
                                        frames, settings.playback);
    const auto previous = animationSample(double(p.planned.frame) + model.offset,
                                          frames, p.planned.playback);
    const bool samePose = sample.first == previous.first &&
                          sample.second == previous.second &&
                          sample.blend == previous.blend;
    b.compareRates[i] = front && compatible && samePose;
    if (b.compareRates[i] && (sameView || model.mesh->linear)) {
      b.models[i] = front;
      b.reused[i] = true;
      continue;
    }
    for (auto &snapshot : model.snapshots)
      if (snapshot != front || !snapshot) {
        if (!snapshot)
          snapshot = std::make_shared<Impl::ModelBank>();
        b.models[i] = snapshot;
        break;
      }
    auto &m = *b.models[i];
    if (m.wasRead)
      check(cudaStreamWaitEvent(p.stream, m.read.event, 0));
    if (m.wasAuxiliary)
      check(cudaStreamWaitEvent(p.stream, m.auxiliary.event, 0));
  }
  if (p.havePlan && std::all_of(b.reused.begin(), b.reused.end(),
                               [](bool reused) { return reused; })) {
    // A held or wrapped clip can select exactly the already published poses.
    // Preserve that publication instead of rebuilding an identical IAS.
    p.planned = settings;
    p.plannedView = view;
    return changed;
  }
  b.receipts.reserve(p.models.size());
  b.gasHandles.reserve(p.models.size() * sizeof(CUdeviceptr), p.stream);
  for (size_t i = 0; i < p.models.size(); ++i) {
    auto &model = p.models[i];
    auto &mesh = *model.mesh;
    auto &m = *b.models[i];
    const auto &t = mesh.topology;
    if (b.reused[i])
      continue;
    if (settings.sourceMaterials && !mesh.haveMaterials) {
      mesh.materialSource = p.textures.load(mesh.mesh->materialTable);
      mesh.opaqueShadows = !mesh.materialSource.empty() &&
          std::all_of(mesh.materialSource.begin(), mesh.materialSource.end(), castsOpaqueShadow);
      mesh.materials.upload(mesh.materialSource, p.stream);
      mesh.haveMaterials = true;
    }
    const auto sample = animationSample(double(settings.frame) + model.offset,
        unsigned(mesh.mesh->frames.size()), settings.playback);
    const auto &cache = model.corners;
    const bool cached = !mesh.linear && cache && cache->valid && cache->samples.p &&
        cache->sample.first == sample.first && cache->sample.second == sample.second &&
        cache->sample.blend == sample.blend && cache->sourceMaterials == settings.sourceMaterials;
    // Rate selection only needs cached endpoints. Reconstruct a held pose's
    // refined points after selection, and only if its grid really changes.
    // Linear topology has no selection dependency. Prepare an advancing raw
    // pose before rays, retaining overlap rather than adding display latency.
    if (mesh.linear || !cached)
      p.evaluatePose(b, i, settings, !mesh.linear);
    if (settings.snow) {
      // A changing cover affects deposition and contact depths, not the
      // subdivision cage. Share a constant field, but never overwrite one
      // still visible to rays tracing the front bank.
      const float cover = settings.snowCover;
      m.paired = mesh.terrain && cover > 0 && settings.snow->depthScale > 0;
      const bool dirty = !m.snow || m.snow->cover != cover;
      if (dirty) {
        const auto front = p.active < 0 ? nullptr : p.banks[p.active].models[i]->snow;
        if (front && front->cover == cover) {
          m.snow = front;
        } else {
          if (!m.snow || m.snow == front)
            m.snow = std::make_shared<Impl::SnowLayer>();
          auto &layer = *m.snow;
          const auto count = unsigned(t.faces.size());
          if (mesh.terrain) {
            layer.field = snow::prepareField(*settings.snow,cover,*mesh.mesh,layer.storage,
                mesh.frames,mesh.faces,p.stream,[&](snow::Map map,snow::Hit* hits) {
                  projectTerrain<<<count,96,0,p.stream>>>(p.evaluation(b,i,false),map,hits);
                });
          } else {
            layer.field = snow::prepare(*settings.snow,cover,*mesh.mesh,layer.storage,
                mesh.frames,mesh.faces,count,p.stream);
          }
          layer.cover = cover;
        }
      }
      m.tracks.update(m.snow->field,settings.contacts,p.stream,dirty);
    }
    if (mesh.linear)
      continue;
    const auto faces = unsigned(t.faces.size());
    m.rates.reserve(faces * sizeof(unsigned), p.stream);
    m.offsets.reserve(faces * sizeof(FaceOffset), p.stream, &p.buildPool);
    m.prefix.reserve(((faces + ScanFaces - 1) / ScanFaces) * sizeof(Counts), p.stream, &p.buildPool);
    auto &transforms = m.transformUpload;
    transforms.clear();
    for (const auto &world : settings.placements)
      for (const auto &local : model.transforms) {
        const auto transform = compose(world, local);
        transforms.insert(transforms.end(), transform.begin(), transform.end());
      }
    if (transforms.empty())
      for (const auto &local : model.transforms)
        transforms.insert(transforms.end(), local.begin(), local.end());
    m.placementCount = unsigned(transforms.size() / 12);
    m.transforms.upload(transforms, p.stream, &p.buildPool);
  }
  b.evaluateEnd.record(p.stream);
  p.selection.bank = next;
  p.selection.maxSbt = maxSbt;
  p.selection.settings = settings;
  p.selection.view = view;
  p.selection.effective = settings.edgePixels;
  p.selection.rateLimit = MaxSegmentRate;
  p.selection.refineTracks = false;
  try {
    p.queueSelection();
  } catch (...) {
    p.selection.bank = -1;
    throw;
  }
  p.selection.submitMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  if (deferBuild && !blocking)
    return changed;
  p.finishSelection(context);
  if (blocking && p.pending >= 0) {
    check(cudaEventSynchronize(p.banks[p.pending].done.event));
    p.publish();
    changed = true;
  }
  return changed;
}
void SurfaceRuntime::prepare(OptixDeviceContext context, unsigned maxSbt,
                              const SurfaceSettings &settings, water::View view) {
  auto &p = *impl;
  // Never publish or replace bindings after rays have captured this frame's
  // directory. Initial/binding changes were handled synchronously by update.
  if (p.pending >= 0 || p.active < 0 || maxSbt != p.maxSbt ||
      settings.sbt != p.planned.sbt ||
      settings.terrainSbt != p.planned.terrainSbt ||
      settings.sourceMaterials != p.planned.sourceMaterials)
    return;
  // Poll held poses, but do not turn animation into a growing display delay.
  // An advancing pose keeps the existing single-frame build pipeline; a
  // camera-only selection can retain the last complete cut until ready.
  const bool advancing = p.selection.bank >= 0 &&
      p.banks[p.selection.bank].poseGeneration != p.banks[p.active].poseGeneration;
  p.finishSelection(context, advancing);
#ifdef _WIN32
  // On WDDM a small back-bank build can otherwise stay batched until
  // the next frame, even while the GPU is idle. Nudge submission once.
  // The bank's done event still controls publication in update().
  if (p.pending >= 0) {
    const auto status = cudaStreamQuery(p.stream);
    if (status != cudaErrorNotReady)
      check(status);
  }
#endif
}
void SurfaceRuntime::rendered(cudaStream_t stream, bool auxiliary) {
  auto &p = *impl;
  if (p.active < 0)
    return;
  auto &b = p.banks[p.active];
  if (auxiliary) {
    b.auxiliary.record(stream);
    b.wasAuxiliary = true;
  } else {
    b.read.record(stream);
    b.wasRead = true;
  }
  for (const auto &model : b.models) {
    if (auxiliary) {
      model->auxiliary.record(stream);
      model->wasAuxiliary = true;
    } else {
      model->read.record(stream);
      model->wasRead = true;
    }
  }
}
OptixTraversableHandle SurfaceRuntime::handle() const {
  return impl->active < 0 ? 0 : impl->banks[impl->active].handle;
}
PublishedInstances SurfaceRuntime::publishedInstances() const {
  if(impl->active<0)return {};
  const auto& bank=impl->banks[impl->active];
  if(!bank.isIAS)return {};
  return {ptr<const OptixInstance>(bank.instances.p),uint32_t(bank.instanceUpload.size()),1};
}
unsigned SurfaceRuntime::depth() const {
  return impl->active < 0 ? (impl->needsIAS() ? 2u : 1u)
                          : (impl->banks[impl->active].isIAS ? 2u : 1u);
}
unsigned SurfaceRuntime::objectCount() const {
  return unsigned(impl->models.size());
}
void SurfaceRuntime::setFirstSlot(unsigned slot) {
  if (impl->active >= 0 || slot + impl->models.size() > MaxObjects)
    throw std::runtime_error("Invalid Mega surface directory reassignment");
  impl->firstSlot = slot;
}
void SurfaceRuntime::Impl::prepareMotion(MotionDirectory& directory) {
  auto& p = *this;
  p.motionActive=p.active;p.retainMotionPoints=true;
  const auto& bank=p.banks[p.active];
  p.motionSourceMaterials=bank.objects.front().sourceMaterials!=0;
  if(p.haveMotionCopy)check(cudaEventSynchronize(p.motionCopied.event));
  p.motionUpload.reserve(p.models.size());
  for(size_t i=0;i<p.models.size();++i) {
    auto& model=p.models[i];const auto& mesh=*model.mesh;
    MotionDescriptor descriptor{};
    descriptor.valid=p.haveMotionHistory && p.motionSourceMaterials==p.previousMotionSourceMaterials;
    descriptor.current=p.evaluation(bank,i,p.motionSourceMaterials);
    descriptor.current.points=nullptr;
    descriptor.previous=descriptor.current;
    if(descriptor.current.animated) {
      if(!model.motion)model.motion=std::make_unique<Impl::MotionPose>();
      auto& motion=*model.motion;
      const auto sample=animationSample(double(bank.frame)+model.offset,unsigned(mesh.mesh->frames.size()),bank.playback);
      const auto same=[&](int slot){return slot>=0 && motion.valid[slot] &&
          motion.samples[slot].first==sample.first && motion.samples[slot].second==sample.second && motion.samples[slot].blend==sample.blend;};
      motion.current=same(motion.previous)?motion.previous:(motion.previous==0?1:0);
      if(!same(motion.current)) {
        auto& built=bank.models[i]->refined;
        if(built.p)built.swap(motion.points[motion.current]);
        else {
          // First enable, or a cut built before motion tracking was enabled.
          evaluatePoints(mesh,sample,motion.control,motion.quad,motion.points[motion.current],0);
          motion.control.release(0);motion.quad.release(0);
        }
        motion.samples[motion.current]=sample;motion.valid[motion.current]=true;
      }
      // This is either the displaced old history buffer after the swap, or a
      // redundant build of an already cached held pose. Its AS readers finished
      // before this bank was published; current/previous RR points stay owned.
      bank.models[i]->refined.release(0);
      descriptor.current.points=ptr<float3>(motion.points[motion.current].p);
      descriptor.previous.points=motion.previous<0?descriptor.current.points:ptr<float3>(motion.points[motion.previous].p);
      descriptor.valid&=motion.previous>=0;
    }
    p.motionUpload.data[i]=descriptor;
  }
  const auto bytes=p.models.size()*sizeof(MotionDescriptor);
  p.motionDescriptors.reserve(bytes,0);
  check(cudaMemcpyAsync(ptr<void>(p.motionDescriptors.p),p.motionUpload.data,bytes,cudaMemcpyHostToDevice,0));
  p.motionCopied.record(0);p.haveMotionCopy=true;
  for (size_t i = 0; i < p.models.size(); ++i)
    directory.objects[p.firstSlot + i] = ptr<MotionDescriptor>(p.motionDescriptors.p) + i;
}

void SurfaceRuntime::resolveMotion(const SurfaceMotionInput& input,
                                   SurfaceRuntime* const* sources, size_t count) {
  if (!input.hits || !count)
    return;
  MotionDirectory directory{};
  for (size_t i = 0; i < count; ++i)
    if (sources[i]->impl->active >= 0)
      sources[i]->impl->prepareMotion(directory);
  if (input.historyValid) {
    resolveSurfaceMotion<<<(input.width * input.height + 127) / 128, 128>>>(input, directory);
    check(cudaGetLastError());
  }
  // The shared pass must precede every participating bank's reuse fence.
  for (size_t i = 0; i < count; ++i)
    if (sources[i]->impl->active >= 0)
      sources[i]->rendered(0, true);
}
void SurfaceRuntime::commitMotion() {
  auto& p=*impl;if(p.motionActive<0)return;
  for(auto& model:p.models)if(model.motion)model.motion->previous=model.motion->current;
  p.haveMotionHistory=true;
  p.previousMotionSourceMaterials=p.motionSourceMaterials;
}
void SurfaceRuntime::clearMotion() {
  auto& p=*impl;if(!p.retainMotionPoints && !p.haveMotionHistory && !p.haveMotionCopy)return;
  check(cudaStreamSynchronize(0));
  p.retainMotionPoints=false;
  for(int bank=0;bank<2;++bank) {
    // Deferred selection may have evaluated a new pose whose fill has not yet
    // been submitted. Those points are construction inputs, even after RR is
    // disabled; finishSelection releases them after their last GPU consumer.
    if(bank==p.selection.bank)continue;
    for(auto& model:p.banks[bank].models)if(model)model->refined.release(p.stream);
  }
  for(auto& model:p.models)model.motion.reset();
  p.motionDescriptors.release(0);
  p.motionActive=-1;p.haveMotionHistory=false;p.haveMotionCopy=false;
}
const std::vector<Object> &SurfaceRuntime::objects() const {
  static const std::vector<Object> empty;
  return impl->active < 0 ? empty : impl->banks[impl->active].objects;
}
void SurfaceRuntime::appendSnowFields(const std::vector<Matrix> &placements,
                                      std::vector<SnowPlacement> &fields) const {
  if (impl->active < 0) return;
  for (size_t i=0;i<impl->models.size();++i) {
    const auto &model=impl->models[i];
    const auto &bank=*impl->banks[impl->active].models[i];
    if (!bank.snow) continue;
    auto field=bank.snow->field;
    field.tracks=bank.tracks.field;
    for (const auto &local : model.transforms) {
      auto append = [&](const Matrix &world) {
        if (!visible(world)) return;
        const auto transform = inverse(world);
        SnowPlacement placement{field, {}};
        std::copy(transform.begin(), transform.end(), placement.worldToField);
        fields.push_back(placement);
      };
      if (placements.empty()) append(local);
      for (const auto &parent : placements) append(compose(parent, local));
    }
  }
}
SurfaceStats SurfaceRuntime::statistics() const {
  const auto &p = *impl;
  auto s = p.active < 0 ? SurfaceStats{} : p.banks[p.active].stats;
  s.pending = p.pending >= 0 || p.selection.bank >= 0;
  s.evaluatedPoses = p.evaluatedPoses;
  s.comparedFaces = p.comparedFaces;
  s.changedFaces = p.changedFaces;
  s.rebuiltClusters = p.rebuiltClusters;
  if (p.active >= 0) {
    const auto &front = p.banks[p.active];
    for (const auto &model : p.models) {
      const auto frames = unsigned(model.mesh->mesh->frames.size());
      const auto a = animationSample(double(p.requestedFrame) + model.offset,
                                      frames, p.requestedPlayback);
      const auto b = animationSample(double(front.frame) + model.offset,
                                      frames, front.playback);
      if (a.first != b.first || a.second != b.second || a.blend != b.blend) {
        s.poseAgeUpdates = unsigned(p.poseGeneration - front.poseGeneration);
        break;
      }
    }
  }
  s.bytes = p.textures.bytes() + p.buildPositions.bytes + p.scratch.bytes + p.templateData.bytes +
            p.templateHandles.bytes + p.templateArgs.bytes +
            p.templateSizes.bytes + p.templateSizeArgs.bytes + p.rawIndices.bytes;
  s.bytes+=p.motionDescriptors.bytes;
  for (const auto &b : p.banks)
    s.bytes += b.gasHandles.bytes + b.handleSources.bytes + b.instances.bytes +
               b.instanceModels.bytes + b.ias.bytes + b.temp.bytes + b.deviceReceipts.bytes +
               b.clasBuild.bytes() + b.triangleBuild.bytes() + b.gasBuild.bytes();
  std::set<const MeshGPU *> seen;
  std::set<const Impl::SnowLayer *> layers;
  for (const auto &model : p.models) {
    if (model.corners)
      s.bytes += model.corners->samples.bytes;
    if(model.motion)s.bytes+=model.motion->points[0].bytes+model.motion->points[1].bytes+
        model.motion->control.bytes+model.motion->quad.bytes;
    const auto &mesh = *model.mesh;
    if (seen.insert(&mesh).second)
      s.bytes += mesh.frames.bytes + mesh.faces.bytes + mesh.minimumRates.bytes +
                 mesh.patches.bytes + mesh.terrainPoints.bytes +
                 mesh.nodes.bytes + mesh.indices.bytes + mesh.materials.bytes +
                 mesh.quadrangulation.offsets.bytes +
                 mesh.quadrangulation.indices.bytes +
                 mesh.quadrangulation.weights.bytes +
                 mesh.refinement.offsets.bytes + mesh.refinement.indices.bytes +
                 mesh.refinement.weights.bytes;
    for (const auto &m : model.snapshots)
      if (m) {
        if (m->snow && layers.insert(m->snow.get()).second) s.bytes += m->snow->storage.bytes;
        s.bytes += m->control.bytes + m->quad.bytes + m->refined.bytes +
                   m->rates.bytes + m->offsets.bytes + m->prefix.bytes +
                   m->transforms.bytes + m->tracks.directory.bytes + m->tracks.depths.bytes + m->tracks.relief.bytes +
                   m->tracks.epochs.bytes +
                   m->storage.bytes + m->gasHandle.bytes;
      }
  }
  return s;
}
} // namespace zeno::mega
