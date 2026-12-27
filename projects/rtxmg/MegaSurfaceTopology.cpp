#include "MegaSurfaceTopology.h"
#if ZENO_MEGA_SUBDIV_ENABLED
#include <opensubdiv/far/patchTableFactory.h>
#include <opensubdiv/far/ptexIndices.h>
#include <opensubdiv/far/stencilTableFactory.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <opensubdiv/far/topologyRefinerFactory.h>
#endif
#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>

namespace zeno::mega {
#if ZENO_MEGA_SUBDIV_ENABLED
namespace {
using namespace OpenSubdiv;
using Refiner = std::unique_ptr<Far::TopologyRefiner>;
using Table = std::unique_ptr<const Far::StencilTable>;
struct Topology {
  unsigned vertices;
  std::vector<int> counts, indices, creaseIndices, cornerIndices, holes;
  std::vector<float> creaseWeights, cornerWeights;
};
Refiner refiner(const Topology &t, int boundary) {
  Far::TopologyDescriptor d;
  d.numVertices = int(t.vertices);
  d.numFaces = int(t.counts.size());
  d.numVertsPerFace = t.counts.data();
  d.vertIndicesPerFace = t.indices.data();
  d.numCreases = int(t.creaseWeights.size());
  d.creaseVertexIndexPairs = t.creaseIndices.data();
  d.creaseWeights = t.creaseWeights.data();
  d.numCorners = int(t.cornerWeights.size());
  d.cornerVertexIndices = t.cornerIndices.data();
  d.cornerWeights = t.cornerWeights.data();
  d.numHoles = int(t.holes.size());
  d.holeIndices = t.holes.data();
  Sdc::Options o;
  o.SetVtxBoundaryInterpolation(boundary == 2
                                    ? Sdc::Options::VTX_BOUNDARY_EDGE_AND_CORNER
                                    : Sdc::Options::VTX_BOUNDARY_EDGE_ONLY);
  auto *r = Far::TopologyRefinerFactory<Far::TopologyDescriptor>::Create(
      d, Far::TopologyRefinerFactory<Far::TopologyDescriptor>::Options(
             Sdc::SCHEME_CATMARK, o));
  if (!r)
    throw std::runtime_error("Cannot construct Catmull-Clark topology");
  return Refiner(r);
}
Stencils copyStencils(const Far::StencilTable &table) {
  Stencils out;
  out.controls = table.GetNumControlVertices();
  out.offsets.push_back(0);
  for (int i = 0; i < table.GetNumStencils(); ++i) {
    const auto s = table[i];
    out.indices.insert(out.indices.end(), s.GetVertexIndices(),
                       s.GetVertexIndices() + s.GetSize());
    out.weights.insert(out.weights.end(), s.GetWeights(),
                       s.GetWeights() + s.GetSize());
    out.offsets.push_back(int(out.indices.size()));
  }
  return out;
}
zeno_mega_surface::Node node() { return {{-1, -1, -1, -1}, -1}; }
} // namespace
SurfaceTopology makeSurfaceTopology(const MeshSource &source) {
  using namespace OpenSubdiv;
  using namespace zeno_mega_surface;
  SurfaceTopology out;
  Topology t;
  t.vertices = unsigned(source.frames[0].size());
  t.counts = source.counts;
  t.indices = source.indices;
  t.holes = source.holes;
  for (auto c : source.creases) {
    t.creaseIndices.insert(t.creaseIndices.end(), {c.a, c.b});
    t.creaseWeights.push_back(c.sharpness);
  }
  for (auto c : source.corners) {
    t.cornerIndices.push_back(c.vertex);
    t.cornerWeights.push_back(c.sharpness);
  }
  auto r = refiner(t, source.boundary);
  const auto &level = r->GetLevel(0);
  Far::PtexIndices ptex(*r);
  out.controlCount = t.vertices;
  out.faces.resize(ptex.GetNumFaces());
  out.nodes.resize(ptex.GetNumFaces(), node());
  for (unsigned i = 0; i < out.faces.size(); ++i) {
    out.faces[i].root = i;
    out.faces[i].hole = 1;
  }
  struct Edge {
    unsigned face, edge;
    float begin, end;
    uint64_t from, to;
  };
  struct Owner {
    unsigned face;
    float2 uv;
  };
  std::map<std::pair<uint64_t, uint64_t>, std::vector<Edge>> edgeUses;
  std::map<uint64_t, Owner> owners;
  std::vector<std::array<uint64_t, 4>> keys(out.faces.size());
  auto uvCorner = [](unsigned i) {
    return float2{i == 1 || i == 2 ? 1.f : 0.f, i >= 2 ? 1.f : 0.f};
  };
  auto own = [&](uint64_t key, unsigned face, float2 uv) {
    auto it = owners.find(key);
    if (it == owners.end() || face < it->second.face)
      owners[key] = {face, uv};
  };
  auto edge = [&](uint64_t from, uint64_t to, unsigned face, unsigned e,
                  float begin, float end) {
    edgeUses[std::minmax(from, to)].push_back({face, e, begin, end, from, to});
  };
  auto midpoint = [&](unsigned edge) { return uint64_t(t.vertices) + edge; };
  const uint64_t faceKeyBase = uint64_t(t.vertices) + level.GetNumEdges();
  size_t offset = 0;
  for (int face = 0; face < level.GetNumFaces(); ++face) {
    const auto vertices = level.GetFaceVertices(face),
               edges = level.GetFaceEdges(face);
    const unsigned n = vertices.size();
    const int first = ptex.GetFaceId(face);
    std::vector<float2> uv(n);
    float2 center{};
    for (unsigned i = 0; i < n; ++i) {
      if (!source.uvIndices.empty()) {
        const auto p = source.uvs[source.uvIndices[offset + i]];
        uv[i] = {p[0], p[1]};
      }
      center.x += uv[i].x / n;
      center.y += uv[i].y / n;
    }
    if (first >= 0)
      for (unsigned sub = 0; sub < (n == 4 ? 1u : n); ++sub) {
        const unsigned id = unsigned(first) + sub;
        auto &f = out.faces[id];
        f.material = source.materials[face];
        f.hole = level.IsFaceHole(face);
        if (n == 4) {
          for (unsigned k = 0; k < 4; ++k) {
            f.vertices[k] = vertices[k];
            f.uv[k] = uv[k];
            keys[id][k] = vertices[k];
          }
        } else {
          const unsigned previous = (sub + n - 1) % n, next = (sub + 1) % n;
          f.vertices[0] = vertices[sub];
          f.vertices[1] = vertices[next];
          f.vertices[2] = vertices[next];
          f.vertices[3] = vertices[previous];
          keys[id] = {uint64_t(vertices[sub]), midpoint(edges[sub]),
                      faceKeyBase + face, midpoint(edges[previous])};
          f.uv[0] = uv[sub];
          f.uv[1] = {(uv[sub].x + uv[next].x) * .5f,
                     (uv[sub].y + uv[next].y) * .5f};
          f.uv[2] = center;
          f.uv[3] = {(uv[sub].x + uv[previous].x) * .5f,
                     (uv[sub].y + uv[previous].y) * .5f};
        }
        if (f.hole)
          continue;
        for (unsigned k = 0; k < 4; ++k)
          own(keys[id][k], id, uvCorner(k));
        if (n == 4) {
          for (unsigned k = 0; k < 4; ++k) {
            const auto mid = midpoint(edges[k]);
            const auto a = uvCorner(k), b = uvCorner((k + 1) & 3);
            own(mid, id, {(a.x + b.x) * .5f, (a.y + b.y) * .5f});
            edge(keys[id][k], mid, id, k, 0, .5f);
            edge(mid, keys[id][(k + 1) & 3], id, k, .5f, 1);
          }
        } else
          for (unsigned k = 0; k < 4; ++k)
            edge(keys[id][k], keys[id][(k + 1) & 3], id, k, 0, 1);
      }
    offset += n;
  }
  // Work in half-edge intervals so quad/nonquad boundaries share the same
  // samples without subdividing every ordinary quad of the entire mesh.
  for (const auto &[key, uses] : edgeUses)
    for (const auto &use : uses) {
      auto &f = out.faces[use.face];
      auto &count = f.edgeCounts[use.edge];
      if (count >= 2)
        throw std::runtime_error(
            "Nonmanifold Ptex edge has more than two intervals");
      auto &segment = f.edges[use.edge * 2 + count++];
      segment = {-1, -1, use.begin, use.end, 0, 1};
      if (uses.size() == 2) {
        const auto &other = &uses[0] == &use ? uses[1] : uses[0];
        segment.neighbor = int(other.face);
        segment.edge = int(other.edge);
        segment.neighborBegin =
            use.from == other.from ? other.begin : other.end;
        segment.neighborEnd = use.from == other.from ? other.end : other.begin;
      }
    }
  for (unsigned i = 0; i < out.faces.size(); ++i) {
    auto &f = out.faces[i];
    for (unsigned k = 0; k < 4; ++k) {
      auto &count = f.edgeCounts[k];
      auto *segments = f.edges + k * 2;
      if (!count) {
        count = 1;
        segments[0] = {-1, -1, 0, 1, 0, 1};
      }
      if (count == 2) {
        if (segments[0].begin > segments[1].begin)
          std::swap(segments[0], segments[1]);
        if (segments[0].neighbor == segments[1].neighbor &&
            segments[0].edge == segments[1].edge) {
          segments[0].end = segments[1].end;
          segments[0].neighborEnd = segments[1].neighborEnd;
          count = 1;
        }
      }
      const auto found = owners.find(keys[i][k]);
      if (found == owners.end()) {
        f.cornerFace[k] = i;
        f.cornerUV[k] = uvCorner(k);
      } else {
        f.cornerFace[k] = found->second.face;
        f.cornerUV[k] = found->second.uv;
      }
    }
  }
  constexpr int isolation = 5;
  Far::PatchTableFactory::Options po(isolation);
  po.endCapType = Far::PatchTableFactory::Options::ENDCAP_GREGORY_BASIS;
  po.generateVaryingTables = false;
  po.useSingleCreasePatch = false;
  po.useInfSharpPatch = true;
  Far::TopologyRefiner::AdaptiveOptions ao(isolation);
  ao.useSingleCreasePatch = false;
  ao.useInfSharpPatch = true;
  r->RefineAdaptive(ao);
  std::unique_ptr<Far::PatchTable> table(
      Far::PatchTableFactory::Create(*r, po));
  if (!table)
    throw std::runtime_error("Cannot create subdivision patch table");
  Far::StencilTableFactory::Options so;
  so.generateOffsets = true;
  Table stencils(Far::StencilTableFactory::Create(*r, so));
  if (table->GetNumLocalPoints()) {
    Table combined(Far::StencilTableFactory::AppendLocalPointStencilTable(
        *r, stencils.get(), table->GetLocalPointStencilTable()));
    stencils = std::move(combined);
  }
  out.refinement = copyStencils(*stencils);
  out.refinedCount = out.controlCount + unsigned(out.refinement.size());
  for (int a = 0; a < table->GetNumPatchArrays(); ++a)
    for (int p = 0; p < table->GetNumPatches(a); ++p) {
      const auto param = table->GetPatchParam(a, p);
      const auto indices = table->GetPatchVertices(a, p);
      const int patch = int(out.patches.size());
      out.patches.push_back(
          {param.field0, param.field1, unsigned(out.patchIndices.size()),
           unsigned(table->GetPatchArrayDescriptor(a).GetType())});
      out.patchIndices.insert(out.patchIndices.end(), indices.begin(),
                              indices.end());
      const int depth = int(param.GetDepth()) - (param.NonQuadRoot() ? 1 : 0);
      unsigned n = param.GetFaceId();
      for (int d = depth - 1; d >= 0; --d) {
        const auto quadrant =
            ((param.GetU() >> d) & 1u) | (((param.GetV() >> d) & 1u) << 1u);
        if (out.nodes[n].children[quadrant] < 0) {
          const auto child = int(out.nodes.size());
          out.nodes[n].children[quadrant] = child;
          out.nodes.push_back(node());
        }
        n = unsigned(out.nodes[n].children[quadrant]);
      }
      out.nodes[n].patch = patch;
    }
  return out;
}
#else
SurfaceTopology makeSurfaceTopology(const MeshSource &) {
  throw std::runtime_error("Mega Geometry subdivision requires a build with "
                           "ZENO_WITH_MeshSubdiv=ON");
}
#endif
SurfaceTopology makeLinearTopology(const MeshSource &source) {
  SurfaceTopology out;
  out.controlCount = unsigned(source.frames[0].size());
  out.refinedCount = out.controlCount;
  size_t offset = 0;
  for (unsigned face = 0; face < source.counts.size(); ++face) {
    for (int i = 1; i + 1 < source.counts[face]; ++i) {
      zeno_mega_surface::Face f{};
      const size_t corners[4] = {offset, offset + size_t(i),
                                 offset + size_t(i + 1),
                                 offset + size_t(i + 1)};
      f.material = source.materials[face];
      for (int k = 0; k < 4; ++k) {
        f.vertices[k] = unsigned(source.indices[corners[k]]);
        if (!source.uvIndices.empty()) {
          const auto uv = source.uvs[source.uvIndices[corners[k]]];
          f.uv[k] = {uv[0], uv[1]};
        }
        if (!source.normalIndices.empty()) {
          const auto n = source.normals[source.normalIndices[corners[k]]];
          f.normal[k] = {n[0], n[1], n[2]};
        }
        f.edgeCounts[k] = 1;
        f.edges[k * 2] = {-1, -1, 0, 1, 0, 1};
        f.cornerFace[k] = unsigned(out.faces.size());
        f.cornerUV[k] = {k == 1 || k == 2 ? 1.f : 0.f, k >= 2 ? 1.f : 0.f};
      }
      out.faces.push_back(f);
    }
    offset += source.counts[face];
  }
  return out;
}
} // namespace zeno::mega
