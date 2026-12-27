#include "DlssSceneMotion.h"
#include "DlssMotionGpu.h"
#include "optixTriMesh.h"
#include "AllocatorBudget.h"
#include <atomic>
#include <algorithm>
#include <limits>
#include <list>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace xinxinoptix {
namespace {
std::atomic<uint64_t> nextMotionTracker{1};

// A placement can disappear while its source mesh lives on. Retain only the
// device positions. Placement validity, transforms and topology generations
// always follow the active graph.
class RetiredPositions {
    struct Entry {
        std::weak_ptr<MeshObject> owner;
        const MeshObject* key;
        uint64_t revision;
        uint32_t count;
        size_t bytes;
        raii<CUdeviceptr> buffer;
    };
    static constexpr size_t byteLimit = 96 * zeno::gpu_memory::MiB;
    static constexpr size_t entryLimit = 4096;
    std::list<Entry> oldestFirst;
    std::unordered_map<const MeshObject*, std::list<Entry>::iterator> byMesh;
    size_t bytes = 0;
    bool suspended = false;

    void erase(std::list<Entry>::iterator it) {
        bytes -= it->bytes;
        byMesh.erase(it->key);
        oldestFirst.erase(it);
    }
public:
    void updatePressure(float pressure) {
        if (pressure >= .85f && !suspended) {
            suspended = true;
            byMesh.clear();
            oldestFirst.clear(); // buffer destruction enqueues stream-ordered frees
            bytes = 0;
        } else if (pressure <= .70f) {
            suspended = false;
        }
    }

    void retain(const std::shared_ptr<MeshObject>& mesh, uint64_t revision, uint32_t count,
                raii<CUdeviceptr>& buffer) {
        if (suspended || !buffer.handle || buffer.capacity > byteLimit ||
            revision != mesh->motionRevision || count != mesh->vertices.size())
            return;
        const auto existing = byMesh.find(mesh.get());
        if (existing != byMesh.end())
            erase(existing->second);
        while (bytes > byteLimit - buffer.capacity || oldestFirst.size() >= entryLimit)
            erase(oldestFirst.begin());
        auto it = oldestFirst.insert(oldestFirst.end(), {mesh, mesh.get(), revision, count, buffer.capacity, {}});
        try {
            byMesh.emplace(mesh.get(), it);
        } catch (...) {
            oldestFirst.erase(it);
            throw;
        }
        bytes += it->bytes;
        it->buffer.swap(buffer);
    }

    bool take(const std::shared_ptr<MeshObject>& mesh, raii<CUdeviceptr>& buffer) {
        if (byMesh.empty() || buffer.handle)
            return false;
        const auto pos = byMesh.find(mesh.get());
        if (pos == byMesh.end())
            return false;
        const auto it = pos->second;
        // A new object may occupy the same address and start at the same revision.
        const bool match = !it->owner.owner_before(mesh) && !mesh.owner_before(it->owner) &&
                           it->revision == mesh->motionRevision && it->count == mesh->vertices.size();
        if (match)
            it->buffer.swap(buffer);
        erase(it);
        return match;
    }
};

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

        bool needsPositionUpload() const {
            return (!snapshotValid && !vertices.handle) || revision != mesh->motionRevision ||
                   snapshotCount != mesh->vertices.size();
        }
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
    RetiredPositions retiredPositions;
    DlssInstanceGraph graph;
    bool reuseHitVertices = true;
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
    s.retiredPositions.updatePressure(zeno::gpu_memory::rendererMemoryPressure.load(std::memory_order_relaxed));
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
            if (g.snapshotValid)
                s.retiredPositions.retain(g.mesh, g.revision, g.snapshotCount, g.vertices);
            s.lookup.erase(g.mesh.get());
            const auto named = s.geometryNames.find(g.identity);
            if (named != s.geometryNames.end() && named->second == i)
                s.geometryNames.erase(named);
            s.geometries[i].reset();
            s.freeGeometry.push_back(unsigned(i));
        }
    const auto changedGeometry = [&](size_t index) {
        const auto &g = *s.geometries[index];
        return !g.snapshotValid || g.needsPositionUpload() ||
               g.materialRevision != g.mesh->motionMaterialRevision;
    };
    // The optional reflection guide is sensitive to roundoff from changing the vertex source.
    // Refresh affected records once if the guide changes, including when the scene is held.
    const bool reuseHitVertices = !launch.reflectionMotion;
    const bool policyChanged = s.reuseHitVertices != reuseHitVertices;
    s.reuseHitVertices = reuseHitVertices;
    s.motionThisDraw = policyChanged || sceneChanged || s.graph.changed() || s.graph.planChanged() ||
                       std::any_of(s.active.begin(), s.active.end(), changedGeometry);
    // World-space history does not change during camera-only movement.
    if (s.hasPrevious && !s.motionThisDraw && !s.hadMotion) {
        launch.instances = s.gpu->records();
        launch.instanceCount = s.gpu->count();
        return true;
    }
    s.uploadGeometry.resize(s.geometries.size());
    if (sceneChanged) s.graph.addGeometryUpdates(DlssNoGeometry);
    for (const auto index : s.active) {
        auto &g = *s.geometries[index];
        if (policyChanged || changedGeometry(index)) s.graph.addGeometryUpdates(index);
        if (g.mesh->vertices.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("DLSS mesh is too large");
        if (g.mesh->indices.size() > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("DLSS topology is too large");
    }
    size_t uploadVertices = 0;
    for (const auto index : s.active) {
        auto &g = *s.geometries[index];
        if (!g.snapshotValid && s.retiredPositions.take(g.mesh, g.vertices)) {
            g.revision = g.mesh->motionRevision;
            g.snapshotCount = uint32_t(g.mesh->vertices.size());
        }
        if (g.needsPositionUpload()) {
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
            info = {g->snapshotValid ? reinterpret_cast<const float3 *>(g->vertices.handle) : nullptr,
                    g->snapshotValid ? g->snapshotCount : 0u,
                    g->topology,
                    unsigned(g->snapshotValid),
                    unsigned(changedGeometry(i)),
                    reinterpret_cast<const uint3 *>(g->mesh->d_idx.handle),
                    uint32_t(g->mesh->indices.size()),
                    uint32_t(g->mesh->vertices.size())};
    }
    s.gpu->prepareIndexed(s.graph.jobs(), s.graph.paths(), s.graph.sources(), s.graph.updates(),
                          s.graph.capacity(), s.uploadGeometry.data(),
                          unsigned(s.uploadGeometry.size()), camera.eye, sceneChanged, reuseHitVertices);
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
        if (g.needsPositionUpload()) {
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
            g.revision = mesh.motionRevision;
        }
        g.snapshotValid = true;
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
