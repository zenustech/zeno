#include "DlssSceneMotion.h"
#include "DlssMotion.h"
#include "optixTriMesh.h"
#include <map>
#include <unordered_map>
#include <cstdlib>
#include <iostream>

namespace xinxinoptix {
struct DlssSceneMotion::Impl {
    struct Geometry {
        std::shared_ptr<MeshObject> mesh;
        uint64_t revision;
        std::vector<uint3> indices;
        std::vector<uint16_t> materials;
        raii<CUdeviceptr> vertices;
    };
    struct Snapshot {
        Instance instance;
        std::shared_ptr<Geometry> geometry;
    };
    std::map<std::string, Snapshot> previous;
    std::vector<Instance> pending;
    CameraInfo camera{}, previousCamera{};
    bool hasPrevious{}, changed{};
    raii<CUdeviceptr> records;
};
DlssSceneMotion::DlssSceneMotion() : impl(std::make_unique<Impl>()) {}
DlssSceneMotion::~DlssSceneMotion() = default;
DlssSceneMotion::DlssSceneMotion(DlssSceneMotion &&) noexcept = default;
DlssSceneMotion &DlssSceneMotion::operator=(DlssSceneMotion &&) noexcept = default;
void DlssSceneMotion::clear() { impl = std::make_unique<Impl>(); }

bool DlssSceneMotion::prepare(std::vector<Instance> instances, const CameraInfo &camera,
                             bool sceneChanged, DlssLaunchParameters &launch)
{
    auto &s = *impl;
    s.changed = sceneChanged;
    if (sceneChanged) s.pending = std::move(instances);
    s.camera = camera;
    bool compatible = s.hasPrevious && s.pending.size() == s.previous.size();
    const char *diagnostic = std::getenv("ZENO_DLSS_DIAGNOSTICS");
    const bool diagnostics = diagnostic && diagnostic[0] == '1';
    std::vector<DlssMotionRecord> records;
    records.reserve(s.pending.size());
    std::unordered_map<const MeshObject *, std::unordered_map<const Impl::Geometry *, bool>> geometryChecks;
    for (const auto &i : s.pending) {
        auto it = s.previous.find(i.key);
        if (it == s.previous.end()) {
            if (diagnostics) std::clog << "DLSS motion: new instance " << i.key << '\n';
            compatible = false; continue;
        }
        const auto &prev = it->second;
        if (bool(i.mesh) != bool(prev.geometry)) { compatible = false; continue; }
        const float3 *vertices = nullptr;
        uint32_t vertexCount = 0;
        if (i.mesh) {
            const auto &g = *prev.geometry;
            if (sceneChanged) {
                // Check each geometry pair once, even if a large mesh has
                // thousands of instances. Camera-only frames reuse the result.
                auto &checks = geometryChecks[i.mesh.get()];
                auto [check, inserted] = checks.emplace(prev.geometry.get(), true);
                if (inserted) {
                    check->second = g.vertices.size == i.mesh->vertices.size()*sizeof(float3) &&
                        g.materials.size() == i.mesh->mat_idx.size() &&
                        std::equal(g.materials.begin(), g.materials.end(), i.mesh->mat_idx.begin());
                    if (check->second && (g.revision != i.mesh->motionRevision || g.mesh != i.mesh))
                        check->second = g.indices.size() == i.mesh->indices.size() &&
                            (g.indices.empty() || !memcmp(g.indices.data(), i.mesh->indices.data(), g.indices.size()*sizeof(uint3)));
                }
                if (!check->second) {
                    if (diagnostics) std::clog << "DLSS motion: changed topology or material assignment " << i.key << '\n';
                    compatible = false;
                    continue;
                }
            }
            vertices = reinterpret_cast<const float3 *>(g.vertices.handle);
            vertexCount = static_cast<uint32_t>(i.mesh->vertices.size());
        } else if (sceneChanged) {
            if (diagnostics) std::clog << "DLSS motion: unsupported deformation " << i.key << '\n';
            // Curves, volumes and procedural geometry have no vertex
            // correspondence yet. Never invent deformation motion for them.
            compatible = false;
        }
        DlssMotionRecord r{};
        r.gas = i.gas;
        r.vertices = vertices;
        r.vertexCount = vertexCount;
        std::copy(i.transform.begin(), i.transform.end(), r.current);
        std::copy(prev.instance.transform.begin(), prev.instance.transform.end(), r.previous);
        r.current[3] -= camera.eye.x; r.current[7] -= camera.eye.y; r.current[11] -= camera.eye.z;
        r.previous[3] -= s.previousCamera.eye.x; r.previous[7] -= s.previousCamera.eye.y; r.previous[11] -= s.previousCamera.eye.z;
        records.push_back(r);
    }
    std::sort(records.begin(), records.end(), [](const auto &a, const auto &b) {
        return a.gas < b.gas || (a.gas == b.gas && a.current[3] < b.current[3]);
    });
    if (!records.empty()) {
        s.records.resize(records.size()*sizeof(DlssMotionRecord));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(s.records.handle), records.data(),
                              s.records.size, cudaMemcpyHostToDevice));
    }
    launch.instances = reinterpret_cast<const DlssMotionRecord *>(s.records.handle);
    launch.instanceCount = static_cast<uint32_t>(records.size());
    return compatible;
}

void DlssSceneMotion::commit()
{
    auto &s = *impl;
    if (!s.changed && s.hasPrevious) { s.previousCamera = s.camera; return; }
    std::map<std::string, Impl::Snapshot> next;
    std::unordered_map<const MeshObject *, std::shared_ptr<Impl::Geometry>> geometries;
    for (const auto &i : s.pending) {
        std::shared_ptr<Impl::Geometry> geometry;
        if (i.mesh) {
            auto &cached = geometries[i.mesh.get()];
            if (!cached) {
                auto old = s.previous.find(i.key);
                if (old != s.previous.end() && old->second.geometry &&
                    old->second.geometry->mesh == i.mesh && old->second.geometry->revision == i.mesh->motionRevision)
                {
                    cached = old->second.geometry;
                    cached->materials.assign(i.mesh->mat_idx.begin(), i.mesh->mat_idx.end());
                }
                else {
                    cached = std::make_shared<Impl::Geometry>();
                    cached->mesh = i.mesh;
                    cached->revision = i.mesh->motionRevision;
                    cached->indices.assign(i.mesh->indices.begin(), i.mesh->indices.end());
                    cached->materials.assign(i.mesh->mat_idx.begin(), i.mesh->mat_idx.end());
                    cached->vertices.resize(i.mesh->vertices.size()*sizeof(float3));
                    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void *>(cached->vertices.handle), i.mesh->vertices.data(),
                                          cached->vertices.size, cudaMemcpyHostToDevice));
                }
            }
            geometry = cached;
        }
        next.emplace(i.key, Impl::Snapshot{i, geometry});
    }
    s.previous.swap(next);
    s.previousCamera = s.camera;
    s.hasPrevious = true;
}
}
