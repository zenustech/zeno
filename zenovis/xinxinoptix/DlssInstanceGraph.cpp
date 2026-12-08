#include "DlssInstanceGraph.h"
#include "optixCommon.h"
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace xinxinoptix {
struct DlssInstanceGraph::Impl {
    struct Node;
    struct MeshUse {
        unsigned slot = DlssNoGeometry, refs = 0;
        std::shared_ptr<MeshObject> mesh;
        std::string identity;
    };
    struct Child {
        std::unique_ptr<Node> nested;
        OptixTraversableHandle original = 0;
        std::string geometryIdentity;
        MeshUse *binding = nullptr;
        unsigned slot = ~0u, generation = 0, originalId = ~0u;
        uint64_t placementId = 0, moved = 0, rebound = 0;
        std::array<float, 12> local{};
        bool rigid = false;
    };
    struct Node {
        uint64_t identity = 0, revision = ~0ull, transformRevision = ~0ull;
        unsigned source = ~0u, path = 0, depth = 0;
        uint64_t visited = 0, deviceTransforms = 0;
        bool staticRoot = false, deviceLeaves = false;
        SceneNode as;
        std::vector<Child> children, childScratch;
        std::unordered_map<uint64_t, unsigned> placementLookup;
        std::vector<uint32_t, CudaPinnedAllocator<uint32_t>> ids;
        raii<CUdeviceptr> deviceIds, staticTransform;
        CudaUploadFence idsCopied, transformCopied;
        std::vector<OptixStaticTransform, CudaPinnedAllocator<OptixStaticTransform>> transformUpload;
    };
    struct Source {
        uint64_t identity = 0, revision = ~0ull;
        DlssIndexedSource view{};
        unsigned users = 0;
        raii<CUdeviceptr> owned;
        std::vector<OptixInstance, CudaPinnedAllocator<OptixInstance>> upload;
        CudaUploadFence copied;
    };
    std::unique_ptr<Node> root;
    std::vector<std::unique_ptr<Source>> sourceStorage;
    std::unordered_map<uint64_t, unsigned> sourceIds;
    std::vector<DlssIndexedSource> sourceViews;
    std::vector<DlssIndexedJob> jobs;
    std::vector<DlssIndexedStep> paths;
    DlssMotionUpdates changes;
    std::vector<unsigned> freeSources, freePaths[32], memberIndex, untracked;
    std::vector<std::vector<unsigned>> geometryMembers;
    std::unordered_map<MeshObject *, MeshUse> meshUses;
    std::vector<std::shared_ptr<MeshObject>> meshes;
    std::vector<unsigned> generations, freeSlots;
    raii<CUdeviceptr> buildInstances, buildScratch;
    uint32_t maxId = 0;
    bool meshSetChanged = false;
    uint64_t draw = 0;
    float3 camera{};
    Resolve resolve;
    Geometry geometry;
    Register registerGeometry;
    std::unordered_map<OptixTraversableHandle, std::optional<DlssNativeInstances>> resolved;
    std::unordered_map<OptixTraversableHandle, DlssNativeGeometry> geometryViews;

    const std::optional<DlssNativeInstances> &resolveInput(OptixTraversableHandle handle) {
        const auto entry = resolved.try_emplace(handle);
        if (entry.second)
            entry.first->second = resolve(handle);
        return entry.first->second;
    }
    const DlssNativeGeometry &geometryInput(OptixTraversableHandle handle) {
        const auto entry = geometryViews.try_emplace(handle);
        if (entry.second)
            entry.first->second = geometry(handle);
        return entry.first->second;
    }

    // Every specialized IAS build uses stream 0. Its input and scratch can be
    // reused by the next build on that stream; only the AS output must survive.
    // Keep size-query caches on each node, without retaining a workspace per IAS.
    struct WorkspaceLease {
        IASBuildWorkspace &workspace;
        raii<CUdeviceptr> &instances, &scratch;
        WorkspaceLease(IASBuildWorkspace &workspace, raii<CUdeviceptr> &instances, raii<CUdeviceptr> &scratch)
            : workspace(workspace), instances(instances), scratch(scratch) {
            workspace.instances.swap(instances);
            workspace.temp.swap(scratch);
        }
        ~WorkspaceLease() {
            workspace.instances.swap(instances);
            workspace.temp.swap(scratch);
        }
    };

    void dropSource(unsigned index) {
        if (index == ~0u || --sourceStorage[index]->users) return;
        sourceIds.erase(sourceStorage[index]->identity);
        sourceStorage[index].reset();
        sourceViews[index] = {};
        freeSources.push_back(index);
    }
    unsigned source(const DlssNativeInstances &input, unsigned previous) {
        auto found = sourceIds.find(input.identity);
        unsigned index;
        if (found == sourceIds.end()) {
            if (freeSources.empty()) {
                index = unsigned(sourceStorage.size());
                sourceStorage.emplace_back();
                sourceViews.emplace_back();
            } else {
                index = freeSources.back();
                freeSources.pop_back();
            }
            sourceIds.emplace(input.identity, index);
            sourceStorage[index] = std::make_unique<Source>();
        } else
            index = found->second;
        auto &out = *sourceStorage[index];
        if (previous != index) {
            ++out.users;
            dropSource(previous);
        }
        if (input.device)
            out.view = {input.device, input.count, 0};
        else if (out.revision != input.revision || out.view.count != input.count ||
                 out.view.instances != (const OptixInstance *)out.owned.handle) {
            out.copied.wait();
            if (input.count)
                out.upload.assign(input.host, input.host + input.count);
            else
                out.upload.clear();
            reserveDeviceBuffer(out.owned, out.upload.size() * sizeof(OptixInstance));
            if (!out.upload.empty())
                CUDA_CHECK(cudaMemcpyAsync((void *)out.owned.handle, out.upload.data(),
                                           out.upload.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice,
                                           0));
            out.copied.record(0);
            out.view = {(const OptixInstance *)out.owned.handle, input.count, 0};
        }
        out.revision = input.revision;
        out.identity = input.identity;
        sourceViews[index] = out.view;
        return index;
    }
    void bindMesh(Child &child, const std::shared_ptr<MeshObject> &mesh, const std::string &identity) {
        if (child.binding ? child.binding->mesh == mesh : !mesh) return;
        if (child.binding) {
            if (--child.binding->refs == 0) {
                meshUses.erase(child.binding->mesh.get());
                meshSetChanged = true;
            }
        }
        child.binding = nullptr;
        if (mesh) {
            auto entry = meshUses.try_emplace(mesh.get());
            if (entry.second) {
                entry.first->second.mesh = mesh;
                entry.first->second.identity = identity;
                meshSetChanged = true;
            }
            ++entry.first->second.refs;
            child.binding = &entry.first->second;
        }
    }
    std::vector<unsigned> *members(const DlssIndexedJob &job) {
        if (!job.generation) return nullptr;
        if (job.geometry == DlssNoGeometry)
            return job.flags & DlssIndexedRigid ? nullptr : &untracked;
        if (geometryMembers.size() <= job.geometry) geometryMembers.resize(size_t(job.geometry) + 1);
        return &geometryMembers[job.geometry];
    }
    bool setJob(const DlssIndexedJob &job) {
        auto &old = jobs[job.slot];
        static_assert(sizeof(job) == 8 * sizeof(uint32_t));
        if (std::memcmp(&old, &job, sizeof(job)) == 0) return false;
        if (auto *slots = members(old)) {
            const unsigned i = memberIndex[old.slot], last = slots->back();
            (*slots)[i] = last;
            memberIndex[last] = i;
            slots->pop_back();
        }
        if (auto *slots = members(job)) {
            memberIndex[job.slot] = unsigned(slots->size());
            slots->push_back(job.slot);
        }
        old = job;
        dlssAppendRange(changes.jobs, job.slot);
        dlssAppendRange(changes.records, job.slot);
        if (job.generation) dlssAppendRange(changes.transforms, job.slot);
        return true;
    }
    void dropNode(Node &node) {
        for (auto &item : node.children) release(item);
        if (node.depth) freePaths[node.depth].push_back(node.path);
        dropSource(node.source);
    }
    void release(Child &child) {
        if (child.nested) {
            dropNode(*child.nested);
            child.nested.reset();
        }
        if (child.slot != ~0u) {
            DlssIndexedJob empty{};
            empty.slot = child.slot;
            setJob(empty);
            freeSlots.push_back(child.slot);
            child.slot = ~0u;
        }
        bindMesh(child, {}, {});
    }
    void allocate(Child &child) {
        if (child.slot != ~0u)
            return;
        if (freeSlots.empty()) {
            if (generations.size() > maxId)
                throw std::runtime_error("DLSS placement IDs exceed the device instance-ID limit");
            child.slot = unsigned(generations.size());
            generations.push_back(0);
            jobs.emplace_back();
            memberIndex.emplace_back();
        } else {
            child.slot = freeSlots.back();
            freeSlots.pop_back();
        }
        child.generation = ++generations[child.slot];
        if (!child.generation)
            throw std::runtime_error("DLSS placement generation overflow");
    }
    static std::array<float, 12> matrix(const OptixInstance &instance, bool root, float3 eye) {
        std::array<float, 12> out;
        std::copy(instance.transform, instance.transform + 12, out.begin());
        if (root) {
            out[3] += eye.x;
            out[7] += eye.y;
            out[11] += eye.z;
        }
        return out;
    }
    void resize(Node &node, unsigned count) {
        if (node.children.size() == count)
            return;
        for (size_t i = count; i < node.children.size(); ++i)
            release(node.children[i]);
        node.children.resize(count);
        node.placementLookup.clear();
    }
    void reorder(Node &node, const DlssNativeInstances &input) {
        const auto id = [&](unsigned i) {
            return input.placementIds ? input.placementIds[i] : uint64_t(i) + 1;
        };
        bool same = node.children.size() == input.count;
        if (same)
            for (unsigned i = 0; i < input.count; ++i)
                if (node.children[i].placementId != id(i)) {
                    same = false;
                    break;
                }
        if (same)
            return;
        // A device-owned array has no host placement tags. If it changes into
        // a tagged host array, its ordinal IDs cannot establish correspondence.
        if (node.placementLookup.empty() && !node.children.empty()) {
            for (auto &child : node.children)
                release(child);
            node.children.clear();
        }
        auto &next = node.childScratch;
        next.clear();
        next.reserve(input.count);
        for (unsigned i = 0; i < input.count; ++i) {
            const auto key = id(i);
            const auto entry = node.placementLookup.try_emplace(key, ~0u);
            if (!entry.second) {
                if (entry.first->second == ~0u)
                    throw std::runtime_error("Duplicate published DLSS placement identity");
                auto &previous = node.children[entry.first->second];
                next.push_back(std::move(previous));
                previous.slot = ~0u;
                previous.binding = nullptr; // The placement and mesh reference moved together.
                entry.first->second = ~0u;
            } else
                next.emplace_back();
            next.back().placementId = key;
        }
        for (auto &child : node.children)
            release(child);
        for (auto it = node.placementLookup.begin(); it != node.placementLookup.end();)
            if (it->second != ~0u)
                it = node.placementLookup.erase(it);
            else
                ++it;
        node.children.swap(next);
        for (unsigned i = 0; i < node.children.size(); ++i)
            node.placementLookup.at(node.children[i].placementId) = i;
    }
    void staticBuild(OptixDeviceContext context, Node &node) {
        if (node.as.hostInstances.size() != 1)
            throw std::runtime_error("A direct DLSS root must contain one placement");
        node.transformCopied.wait();
        node.transformUpload.resize(1);
        auto &out = node.transformUpload.front();
        out = {};
        const auto &input = node.as.hostInstances.front();
        out.child = input.traversableHandle;
        std::copy(input.transform, input.transform + 12, out.transform);
        const auto *m = input.transform;
        const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9],
                     i = m[10];
        const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if (!std::isfinite(det) || std::abs(det) < 1.e-30)
            throw std::runtime_error("Singular DLSS root transform");
        float *v = out.invTransform;
        v[0] = float((e * i - f * h) / det);
        v[1] = float((c * h - b * i) / det);
        v[2] = float((b * f - c * e) / det);
        v[4] = float((f * g - d * i) / det);
        v[5] = float((a * i - c * g) / det);
        v[6] = float((c * d - a * f) / det);
        v[8] = float((d * h - e * g) / det);
        v[9] = float((b * g - a * h) / det);
        v[10] = float((a * e - b * d) / det);
        for (unsigned r = 0; r < 3; ++r)
            v[r * 4 + 3] = -(v[r * 4] * m[3] + v[r * 4 + 1] * m[7] + v[r * 4 + 2] * m[11]);
        if (!node.staticTransform.handle) {
            node.staticTransform.resize(sizeof(out));
            OPTIX_CHECK(optixConvertPointerToTraversableHandle(context, node.staticTransform.handle,
                                                               OPTIX_TRAVERSABLE_TYPE_STATIC_TRANSFORM,
                                                               &node.as.handle));
        }
        CUDA_CHECK(cudaMemcpyAsync((void *)node.staticTransform.handle, &out, sizeof(out),
                                   cudaMemcpyHostToDevice, 0));
        node.transformCopied.record(0);
        ++node.as.revision;
    }
    bool update(OptixDeviceContext context, Node &node, const DlssNativeInstances &input, bool isRoot,
                unsigned depth = 0) {
        if (depth >= 32)
            throw std::runtime_error("DLSS native instance graph exceeds its depth limit");
        if (node.identity == input.identity && node.revision == input.revision && node.as.handle)
            return false;
        node.visited = draw;
        const bool identityChanged = node.identity && node.identity != input.identity;
        if (identityChanged) {
            for (auto &child : node.children)
                release(child);
            node.children.clear();
            node.placementLookup.clear();
        }
        node.identity = input.identity;
        node.source = source(input, node.source);
        node.deviceLeaves = input.deviceLeaves;
        if (input.deviceLeaves)
            resize(node, input.count);
        else
            reorder(node, input);
        if (input.deviceLeaves) {
            WorkspaceLease workspace(node.as.buildWorkspace, buildInstances, buildScratch);
            bool idsChanged = node.ids.size() != input.count || identityChanged;
            for (auto &child : node.children) {
                if (child.nested) release(child);
                bindMesh(child, {}, {});
                child.rigid = true; // Its procedural resolver supplies deformation motion.
                const bool fresh = child.slot == ~0u;
                allocate(child);
                if (fresh)
                    idsChanged = true;
            }
            if (idsChanged) {
                node.idsCopied.wait();
                node.ids.resize(input.count);
                for (unsigned j = 0; j < input.count; ++j)
                    node.ids[j] = node.children[j].slot;
                reserveDeviceBuffer(node.deviceIds, size_t(input.count) * sizeof(uint32_t));
                if (input.count)
                    CUDA_CHECK(cudaMemcpyAsync((void *)node.deviceIds.handle, node.ids.data(),
                                               input.count * sizeof(uint32_t), cudaMemcpyHostToDevice, 0));
                node.idsCopied.record(0);
            }
            if (node.transformRevision != input.transformRevision || identityChanged)
                node.deviceTransforms = draw;
            if (input.count) {
                reserveDeviceBuffer(node.as.buildWorkspace.instances,
                                    size_t(input.count) * sizeof(OptixInstance));
                dlssCopyIndexedInstances((OptixInstance *)node.as.buildWorkspace.instances.handle,
                                         input.device, (const uint32_t *)node.deviceIds.handle, input.count);
                OptixBuildInput build{};
                build.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
                build.instanceArray.instances = node.as.buildWorkspace.instances.handle;
                build.instanceArray.numInstances = input.count;
                OptixAccelBuildOptions options{};
                options.operation = OPTIX_BUILD_OPERATION_BUILD;
                options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
                auto &ws = node.as.buildWorkspace;
                if (!ws.bufferSizesValid || ws.cacheInstanceCount != input.count ||
                    ws.cacheBuildFlags != options.buildFlags) {
                    OPTIX_CHECK(optixAccelComputeMemoryUsage(context, &options, &build, 1, &ws.bufferSizes));
                    ws.cacheInstanceCount = input.count;
                    ws.cacheBuildFlags = options.buildFlags;
                    ws.bufferSizesValid = true;
                }
                buildXAS(context, options, build, node.as.buffer, node.as.handle, 0, false, true,
                         std::addressof(ws.temp), &ws.bufferSizes);
            } else
                node.as.handle = 0;
            node.as.count = input.count;
            ++node.as.revision;
        } else {
            InstanceCollector collector(node.as);
            collector.reserveAdditional(input.count);
            for (unsigned j = 0; j < input.count; ++j) {
                auto instance = input.host[j];
                auto &child = node.children[j];
                const auto local = matrix(instance, isRoot, camera);
                if (child.local != local) {
                    child.local = local;
                    child.moved = draw;
                }
                if (child.originalId != instance.instanceId) child.rebound = draw;
                child.originalId = instance.instanceId;
                const auto &nested = resolveInput(instance.traversableHandle);
                if (nested && nested->passthrough) {
                    if (child.slot != ~0u || child.nested)
                        release(child);
                    child.original = instance.traversableHandle;
                    collector.append(instance);
                    continue;
                }
                if (nested) {
                    if (child.slot != ~0u)
                        release(child);
                    if (!child.nested) {
                        child.nested = std::make_unique<Node>();
                    }
                    update(context, *child.nested, *nested, false, depth + 1);
                    instance.traversableHandle = child.nested->as.handle;
                } else {
                    if (child.nested)
                        release(child);
                    if (child.original != instance.traversableHandle || child.slot == ~0u) {
                        const auto &info = geometryInput(instance.traversableHandle);
                        if (child.slot != ~0u && child.geometryIdentity != info.identity)
                            release(child);
                        child.geometryIdentity = info.identity;
                        bindMesh(child, info.mesh, info.identity);
                        child.rigid = info.rigid;
                        allocate(child);
                        child.original = instance.traversableHandle;
                        child.rebound = draw;
                    }
                    instance.instanceId = child.slot;
                }
                collector.append(instance);
            }
            if (node.staticRoot)
                staticBuild(context, node);
            else {
                WorkspaceLease workspace(node.as.buildWorkspace, buildInstances, buildScratch);
                buildIAS(context, node.as.hostInstances, node.as, collector.canUpdate(), false);
            }
            collector.commit();
        }
        node.revision = input.revision;
        node.transformRevision = input.transformRevision;
        return true;
    }
    void refresh(Node &node, std::vector<DlssIndexedStep> &prefix, bool parentMoved) {
        // Ancestor indices can change when an instance list is reordered, even
        // if this native IAS itself was not rebuilt. Keep its prefix address
        // stable so its leaves need no new job descriptions in that case.
        const auto depth = unsigned(prefix.size());
        bool pathChanged = depth != node.depth;
        if (pathChanged) {
            if (node.depth) freePaths[node.depth].push_back(node.path);
            node.depth = depth;
            if (!depth) node.path = 0;
            else if (freePaths[depth].empty()) {
                node.path = unsigned(paths.size());
                paths.resize(paths.size() + depth);
            } else {
                node.path = freePaths[depth].back();
                freePaths[depth].pop_back();
            }
        }
        if (depth && (pathChanged || std::memcmp(paths.data() + node.path, prefix.data(),
                                                depth * sizeof(prefix[0])) != 0)) {
            std::copy(prefix.begin(), prefix.end(), paths.begin() + node.path);
            dlssAppendRange(changes.paths, node.path, depth);
            pathChanged = true;
        }
        const bool moved = parentMoved || pathChanged || node.deviceTransforms == draw;
        if (!moved && node.visited != draw) return;
        for (unsigned i = 0; i < node.children.size(); ++i) {
            const auto &child = node.children[i];
            const bool childMoved = moved || child.moved == draw;
            if (child.nested) {
                prefix.push_back({node.source, i});
                refresh(*child.nested, prefix, childMoved);
                prefix.pop_back();
            } else if (child.slot != ~0u) {
                if (setJob({child.slot, node.path, depth, child.binding ? child.binding->slot : DlssNoGeometry, child.generation,
                            child.rigid ? DlssIndexedRigid : 0u, node.source, i}))
                    continue;
                if (childMoved) dlssAppendRange(changes.transforms, child.slot);
                // A published device array can change GAS handles independently
                // of transformRevision. It stays on the device throughout.
                if (childMoved || child.rebound == draw || (node.deviceLeaves && node.visited == draw))
                    dlssAppendRange(changes.records, child.slot);
            }
        }
    }

};
DlssInstanceGraph::DlssInstanceGraph() : impl(std::make_unique<Impl>()) {}
DlssInstanceGraph::~DlssInstanceGraph() = default;
void DlssInstanceGraph::prepare(OptixDeviceContext context, const DlssNativeInstances &root, bool staticRoot,
                                float3 eye, const Resolve &resolve, const Geometry &geometry,
                                const Register &registration) {
    // A static transform has no instance ID of its own. A direct GAS needs an
    // IAS placement to expose its assigned ID; an IAS child already supplies it.
    staticRoot =
        staticRoot && root.host && root.count == 1 && resolve(root.host[0].traversableHandle).has_value();
    auto &p = *impl;
    p.camera = eye;
    p.resolve = resolve;
    p.geometry = geometry;
    p.registerGeometry = registration;
    p.resolved.clear();
    p.geometryViews.clear();
    ++p.draw;
    p.meshSetChanged = false;
    p.changes.jobs.clear();
    p.changes.paths.clear();
    p.changes.records.clear();
    p.changes.transforms.clear();
    if (!p.maxId)
        OPTIX_CHECK(optixDeviceContextGetProperty(context, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID,
                                                  &p.maxId, sizeof(p.maxId)));
    if (p.root && p.root->staticRoot != staticRoot) {
        p.dropNode(*p.root);
        p.root.reset();
    }
    if (!p.root) p.root = std::make_unique<Impl::Node>();
    p.root->staticRoot = staticRoot;
    p.update(context, *p.root, root, true);
    if (p.meshSetChanged) {
        // A frame-cache replacement may have the same name as a mesh that is
        // still drawn through another parent. Claim surviving slots first.
        for (auto &[key, use] : p.meshUses)
            if (use.slot != DlssNoGeometry) p.registerGeometry(use.mesh, use.identity);
        p.meshes.clear();
        for (auto &[key, use] : p.meshUses) {
            if (use.slot == DlssNoGeometry) use.slot = p.registerGeometry(use.mesh, use.identity);
            p.meshes.push_back(use.mesh);
        }
    }
    std::vector<DlssIndexedStep> prefix;
    p.refresh(*p.root, prefix, false);
    dlssMergeRanges(p.changes.jobs);
    dlssMergeRanges(p.changes.paths);
    dlssMergeRanges(p.changes.transforms);
    // Geometry changes are appended by DlssSceneMotion before GPU preparation.
}
OptixTraversableHandle DlssInstanceGraph::handle() const {
    return impl->root ? impl->root->as.handle : 0;
}
bool DlssInstanceGraph::planChanged() const {
    return !impl->changes.jobs.empty() || !impl->changes.paths.empty();
}
bool DlssInstanceGraph::changed() const {
    return !impl->changes.records.empty();
}
unsigned DlssInstanceGraph::capacity() const {
    return unsigned(impl->generations.size());
}
const std::vector<DlssIndexedJob> &DlssInstanceGraph::jobs() const {
    return impl->jobs;
}
const std::vector<DlssIndexedStep> &DlssInstanceGraph::paths() const {
    return impl->paths;
}
const std::vector<DlssIndexedSource> &DlssInstanceGraph::sources() const {
    return impl->sourceViews;
}
const DlssMotionUpdates &DlssInstanceGraph::updates() const {
    return impl->changes;
}
void DlssInstanceGraph::addGeometryUpdates(unsigned geometry) {
    auto &p = *impl;
    if (geometry != DlssNoGeometry && geometry >= p.geometryMembers.size()) return;
    const auto &slots = geometry == DlssNoGeometry ? p.untracked : p.geometryMembers[geometry];
    for (auto slot : slots) dlssAppendRange(p.changes.records, slot);
}
const std::vector<std::shared_ptr<MeshObject>> &DlssInstanceGraph::meshes() const {
    return impl->meshes;
}
} // namespace xinxinoptix
