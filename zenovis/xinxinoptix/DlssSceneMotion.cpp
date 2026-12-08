#include "DlssSceneMotion.h"
#include "DlssMotionGpu.h"
#include "optixTriMesh.h"
#include <atomic>
#include <algorithm>
#include <limits>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace xinxinoptix {
namespace {
std::atomic<uint64_t> nextMotionTracker{1};

} // namespace
struct DlssSceneMotion::Impl {
    struct Geometry {
        std::shared_ptr<MeshObject> mesh;
        std::string identity;
        uint32_t topology = 0;
        bool snapshotValid = false;
        uint64_t seen{}, revision{}, materialRevision{};
        uint32_t snapshotCount{};
        raii<CUdeviceptr> vertices;
    };
    const uint64_t tracker = nextMotionTracker.fetch_add(1, std::memory_order_relaxed);
    uint64_t generation = 0;
    uint32_t nextTopology = 1;
    std::vector<std::unique_ptr<Geometry>> geometries;
    std::vector<unsigned> active, freeGeometry;
    std::unordered_map<const MeshObject *, unsigned> lookup;
    std::unordered_map<std::string, unsigned> geometryNames;
    std::vector<DlssMotionGeometry, CudaPinnedAllocator<DlssMotionGeometry>> uploadGeometry;
    std::vector<float3, CudaPinnedAllocator<float3>> vertexStaging;
    CudaUploadFence uploadedVertices;
    DlssInstanceGraph graph;
    bool hasPrevious{}, hadMotion = true, prepared = false, motionThisDraw = false;
    std::unique_ptr<DlssMotionGpu> gpu = std::make_unique<DlssMotionGpu>();

    unsigned geometry(const std::shared_ptr<MeshObject> &mesh, const std::string &identity = {}) {
        const auto owner = mesh->motionTracker.load(std::memory_order_acquire);
        unsigned slot = mesh->motionGeometry.load(std::memory_order_relaxed);
        if (owner != tracker || slot >= geometries.size() || !geometries[slot] ||
            geometries[slot]->mesh != mesh) {
            const auto found = lookup.find(mesh.get());
            if (found != lookup.end())
                slot = found->second;
            else {
                const auto named = geometryNames.find(identity);
                if (!identity.empty() && named != geometryNames.end() &&
                    geometries[named->second]->seen != generation) {
                    // Frame-cache replacement may create another MeshObject for
                    // the same source geometry. Keep its last rendered vertices.
                    slot = named->second;
                    auto &g = *geometries[slot];
                    lookup.erase(g.mesh.get());
                    g.revision = g.materialRevision = ~uint64_t(0);
                } else if (freeGeometry.empty()) {
                    slot = unsigned(geometries.size());
                    geometries.push_back(std::make_unique<Geometry>());
                } else {
                    slot = freeGeometry.back();
                    freeGeometry.pop_back();
                    geometries[slot] = std::make_unique<Geometry>();
                }
                if (!geometries[slot]->topology) {
                    if (!nextTopology)
                        throw std::runtime_error("DLSS geometry generation overflow");
                    geometries[slot]->topology = nextTopology++;
                }
                geometries[slot]->mesh = mesh;
                geometries[slot]->identity = identity;
                if (!identity.empty())
                    geometryNames[identity] = slot;
                lookup.emplace(mesh.get(), slot);
            }
            mesh->motionGeometry.store(slot, std::memory_order_relaxed);
            mesh->motionTracker.store(tracker, std::memory_order_release);
        }
        auto &g = *geometries[slot];
        if (g.seen != generation) {
            g.seen = generation;
            active.push_back(slot);
        }
        return slot;
    }
};
DlssSceneMotion::DlssSceneMotion() : impl(std::make_unique<Impl>()) {}
DlssSceneMotion::~DlssSceneMotion() = default;
DlssSceneMotion::DlssSceneMotion(DlssSceneMotion &&) noexcept = default;
DlssSceneMotion &DlssSceneMotion::operator=(DlssSceneMotion &&) noexcept = default;
void DlssSceneMotion::clear() {
    impl = std::make_unique<Impl>();
}

bool DlssSceneMotion::prepareIndexed(OptixDeviceContext context, const DlssNativeInstances &root,
                                     bool staticRoot, const DlssInstanceGraph::Resolve &resolve,
                                     const DlssInstanceGraph::Geometry &geometry, const CameraInfo &camera,
                                     bool sceneChanged, DlssLaunchParameters &launch) {
    auto &s = *impl;
    s.prepared = false;
    s.active.clear();
    ++s.generation;
    s.graph.prepare(context, root, staticRoot, camera.eye, resolve, geometry,
                    [&](const auto &mesh, const auto &identity) { return s.geometry(mesh, identity); });
    for (const auto &mesh : s.graph.meshes())
        s.geometry(mesh);
    // Jobs reference current geometry slots directly, so disappeared geometry
    // cannot be consumed by this draw. Retire it before rays/NGX are submitted:
    // cudaFreeHost can otherwise wait for all that newly queued GPU work.
    for (size_t i = 0; i < s.geometries.size(); ++i)
        if (s.geometries[i] && s.geometries[i]->seen != s.generation) {
            auto &g = *s.geometries[i];
            s.lookup.erase(g.mesh.get());
            const auto named = s.geometryNames.find(g.identity);
            if (named != s.geometryNames.end() && named->second == i)
                s.geometryNames.erase(named);
            s.geometries[i].reset();
            s.freeGeometry.push_back(unsigned(i));
        }
    s.motionThisDraw = sceneChanged || s.graph.changed() || s.graph.planChanged();
    // World-space history does not change during camera-only movement.
    if (s.hasPrevious && !s.motionThisDraw && !s.hadMotion) {
        launch.instances = s.gpu->records();
        launch.instanceCount = s.gpu->count();
        return true;
    }
    s.uploadGeometry.resize(s.geometries.size());
    for (const auto index : s.active) {
        auto &g = *s.geometries[index];
        if (g.mesh->vertices.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("DLSS mesh is too large");
        if (g.mesh->indices.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("DLSS topology is too large");
    }
    size_t uploadVertices = 0;
    for (const auto index : s.active) {
        const auto &g = *s.geometries[index];
        if (!g.snapshotValid || g.revision != g.mesh->motionRevision) {
            if (g.mesh->vertices.size() > s.vertexStaging.max_size() - uploadVertices)
                throw std::runtime_error("DLSS vertex history upload is too large");
            uploadVertices += g.mesh->vertices.size();
        }
    }
    s.uploadedVertices.wait();
    if (uploadVertices > s.vertexStaging.capacity())
        s.vertexStaging.reserve(
            std::max(uploadVertices, s.vertexStaging.capacity() + s.vertexStaging.capacity() / 2));
    s.vertexStaging.resize(uploadVertices);
    for (size_t i = 0; i < s.geometries.size(); ++i) {
        const auto &g = s.geometries[i];
        auto &info = s.uploadGeometry[i];
        info = {};
        if (g)
            info = {reinterpret_cast<const float3 *>(g->vertices.handle),
                    g->snapshotCount,
                    g->topology,
                    unsigned(g->snapshotValid),
                    unsigned(!g->snapshotValid || g->revision != g->mesh->motionRevision ||
                             g->materialRevision != g->mesh->motionMaterialRevision),
                    reinterpret_cast<const uint3 *>(g->mesh->d_idx.handle),
                    uint32_t(g->mesh->indices.size()),
                    uint32_t(g->mesh->vertices.size())};
    }
    s.gpu->prepareIndexed(s.graph.jobs(), s.graph.paths(), s.graph.sources(), s.graph.dirty(),
                          s.graph.capacity(), s.graph.planChanged(), s.uploadGeometry.data(),
                          unsigned(s.uploadGeometry.size()), camera.eye, sceneChanged);
    s.prepared = true;
    launch.instances = s.gpu->records();
    launch.instanceCount = s.gpu->count();
    return s.hasPrevious;
}
OptixTraversableHandle DlssSceneMotion::handle() const {
    return impl->graph.handle();
}
void DlssSceneMotion::commit() {
    auto &s = *impl;
    s.uploadedVertices.wait();
    bool uploaded = false;
    size_t vertexOffset = 0;
    for (const auto index : s.active) {
        auto &g = *s.geometries[index];
        const auto &mesh = *g.mesh;
        if (!g.snapshotValid || g.revision != mesh.motionRevision) {
            const auto count = mesh.vertices.size();
            auto *staging = count ? s.vertexStaging.data() + vertexOffset : nullptr;
            if (count)
                std::memcpy(staging, mesh.vertices.data(), count * sizeof(float3));
            vertexOffset += count;
            g.vertices.resize(count * sizeof(float3));
            if (count) {
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void *>(g.vertices.handle), staging,
                                           count * sizeof(float3), cudaMemcpyHostToDevice, 0));
                uploaded = true;
            }
            g.snapshotCount = uint32_t(count);
            g.snapshotValid = true;
            g.revision = mesh.motionRevision;
        }
        g.materialRevision = mesh.motionMaterialRevision;
    }
    if (uploaded)
        s.uploadedVertices.record(0);
    if (s.prepared)
        s.gpu->commit();
    s.hadMotion = s.motionThisDraw;
    s.hasPrevious = true;
}
} // namespace xinxinoptix
