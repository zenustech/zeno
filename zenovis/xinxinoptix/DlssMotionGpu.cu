#include <cuda_runtime.h>
#include "DlssMotionGpu.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace xinxinoptix {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
struct Buffer {
    void *data = nullptr;
    size_t bytes = 0;
    ~Buffer() {
        if (data)
            cudaFreeAsync(data, 0);
    }
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void swap(Buffer &b) {
        std::swap(data, b.data);
        std::swap(bytes, b.bytes);
    }
    void reserve(size_t n, bool preserve = false) {
        if (n <= bytes)
            return;
        const auto size = (n + 65535) & ~size_t(65535);
        void *next = nullptr;
        check(cudaMallocAsync(&next, size, 0));
        if (preserve) {
            check(cudaMemsetAsync(next, 0, size, 0));
            if (data)
                check(cudaMemcpyAsync(next, data, bytes, cudaMemcpyDeviceToDevice, 0));
        }
        if (data)
            check(cudaFreeAsync(data, 0));
        data = next;
        bytes = size;
    }
    template <class T> T *as() const {
        return static_cast<T *>(data);
    }
};
struct Upload {
    void *data = nullptr;
    size_t bytes = 0;
    cudaEvent_t copied = nullptr;
    ~Upload() {
        wait();
        if (copied)
            cudaEventDestroy(copied);
        if (data)
            cudaFreeHost(data);
    }
    void wait() {
        if (copied) {
            auto status = cudaEventQuery(copied);
            if (status == cudaErrorNotReady)
                check(cudaEventSynchronize(copied));
            else
                check(status);
        }
    }
    void *reserve(size_t n) {
        wait();
        if (n > bytes) {
            if (data)
                check(cudaFreeHost(data));
            check(cudaHostAlloc(&data, n, cudaHostAllocDefault));
            bytes = n;
        }
        return data;
    }
    void record() {
        if (!copied)
            check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        check(cudaEventRecord(copied, 0));
    }
};
struct State {
    float world[12];
    uint32_t generation, topology;
};
struct GeometryHash {
    uint64_t a, b, dimensions;
    uint32_t generation, available;
};
__device__ uint64_t topologyMix(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}
// Validate correspondence against the actual GPU index data. Two independent
// 64-bit sums include each triangle's ordinal, winding and vertex indices.
// This is a content fingerprint, not a lookup table or a per-ray search.
__device__ bool reuseGeometry(const DlssMotionGeometry &g, const GeometryHash &previous) {
    const uint64_t dimensions = uint64_t(g.currentVertexCount) | (uint64_t(g.triangleCount) << 32);
    return !g.indicesChanged && previous.available && previous.generation == g.topology &&
           previous.dimensions == dimensions;
}
__global__ void initializeGeometryHashes(const DlssMotionGeometry *geometries, unsigned count,
                                         const GeometryHash *previous, GeometryHash *output) {
    const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    const auto g = geometries[slot];
    if (reuseGeometry(g, previous[slot])) {
        output[slot] = previous[slot];
        return;
    }
    const uint64_t dimensions = uint64_t(g.currentVertexCount) | (uint64_t(g.triangleCount) << 32);
    output[slot] = {topologyMix(dimensions), topologyMix(dimensions + 0x9e3779b97f4a7c15ull), dimensions,
                    g.topology, unsigned(g.indices && g.currentVertexCount)};
}
__global__ void fingerprintGeometry(const DlssMotionGeometry *geometries, unsigned count,
                                    const GeometryHash *previous, GeometryHash *output) {
    const unsigned slot = blockIdx.x;
    if (slot >= count)
        return;
    const auto g = geometries[slot];
    if (!g.indices || !g.currentVertexCount || reuseGeometry(g, previous[slot]))
        return;
    uint64_t a = 0, b = 0;
    for (uint64_t i = uint64_t(blockIdx.y) * blockDim.x + threadIdx.x; i < g.triangleCount;
         i += uint64_t(blockDim.x) * gridDim.y) {
        const auto t = g.indices[i];
        const auto xy = topologyMix(uint64_t(t.x) | (uint64_t(t.y) << 32));
        const auto zi = topologyMix(uint64_t(t.z) | (i << 32));
        a += topologyMix(xy ^ zi ^ 0x243f6a8885a308d3ull);
        b += topologyMix(xy + (zi << 17 | zi >> 47) + 0x13198a2e03707344ull);
    }
    __shared__ uint64_t sums[2][128];
    sums[0][threadIdx.x] = a;
    sums[1][threadIdx.x] = b;
    __syncthreads();
    for (unsigned n = 64; n; n >>= 1) {
        if (threadIdx.x < n) {
            sums[0][threadIdx.x] += sums[0][threadIdx.x + n];
            sums[1][threadIdx.x] += sums[1][threadIdx.x + n];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&output[slot].a),
                  static_cast<unsigned long long>(sums[0][0]));
        atomicAdd(reinterpret_cast<unsigned long long *>(&output[slot].b),
                  static_cast<unsigned long long>(sums[1][0]));
    }
}
__device__ bool visible(const float *m) {
    for (unsigned i = 0; i < 12; ++i)
        if (!isfinite(m[i]))
            return false;
    return double(m[0]) * (double(m[5]) * m[10] - double(m[6]) * m[9]) -
               double(m[1]) * (double(m[4]) * m[10] - double(m[6]) * m[8]) +
               double(m[2]) * (double(m[4]) * m[9] - double(m[5]) * m[8]) !=
           0.;
}
constexpr unsigned blockSize = 128;
struct Dispatch {
    DlssIndexedRange direct{};
    unsigned count = 0;
    std::vector<DlssIndexedRange> blocks;
    void set(const std::vector<DlssIndexedRange> &ranges) {
        blocks.clear();
        direct = ranges.size() == 1 ? ranges[0] : DlssIndexedRange{};
        if (ranges.size() > 1)
            for (auto r : ranges)
                for (unsigned i = 0; i < r.count; i += blockSize)
                    blocks.push_back({r.first + i, std::min(blockSize, r.count - i)});
        count = direct.count ? (direct.count + blockSize - 1) / blockSize : unsigned(blocks.size());
    }
};
__device__ unsigned workIndex(const DlssIndexedRange *blocks, DlssIndexedRange direct) {
    const auto range = direct.count ? direct : blocks[blockIdx.x];
    const unsigned n = (direct.count ? blockIdx.x * blockDim.x : 0) + threadIdx.x;
    return n < range.count ? range.first + n : ~0u;
}
__global__ void composeIndexedMotion(const DlssIndexedJob *jobs, const DlssIndexedStep *steps,
                                     const DlssIndexedSource *sources, const DlssIndexedRange *blocks,
                                     DlssIndexedRange direct, float3 eye,
                                     State *world) {
    const auto n = workIndex(blocks, direct);
    if (n == ~0u)
        return;
    const auto job = jobs[n];
    if (!job.generation) return;
    float m[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    for (unsigned p = 0; p <= job.depth; ++p) {
        const auto step = p < job.depth ? steps[job.path + p] : DlssIndexedStep{job.source, job.element};
        const auto source = sources[step.source];
        if (step.element >= source.count) {
            world[job.slot].generation = 0;
            return;
        }
        float local[12];
        for (unsigned i = 0; i < 12; ++i)
            local[i] = source.instances[step.element].transform[i];
        // The native launch root contains the camera-origin translation.
        if (!p) {
            local[3] += eye.x;
            local[7] += eye.y;
            local[11] += eye.z;
        }
        float next[12];
        for (unsigned r = 0; r < 3; ++r) {
            for (unsigned c = 0; c < 3; ++c)
                next[r * 4 + c] =
                    m[r * 4] * local[c] + m[r * 4 + 1] * local[c + 4] + m[r * 4 + 2] * local[c + 8];
            next[r * 4 + 3] =
                m[r * 4 + 3] + m[r * 4] * local[3] + m[r * 4 + 1] * local[7] + m[r * 4 + 2] * local[11];
        }
        for (unsigned i = 0; i < 12; ++i)
            m[i] = next[i];
    }
    auto &out = world[job.slot];
    for (unsigned i = 0; i < 12; ++i)
        out.world[i] = m[i];
    out.generation = visible(m) ? job.generation : 0;
}
__global__ void indexedMotionRecords(const DlssIndexedJob *jobs, const DlssIndexedRange *blocks,
                                     DlssIndexedRange direct,
                                     const DlssIndexedSource *sources, const State *world,
                                     const State *previous, State *current,
                                     const DlssMotionGeometry *geometries, unsigned geometryCount,
                                     const GeometryHash *hashes, const GeometryHash *previousHashes,
                                     DlssMotionRecord *records, DlssMaterialIdentity *materials, bool sceneChanged, bool reuseHitVertices) {
    const auto i = workIndex(blocks, direct);
    if (i == ~0u)
        return;
    const auto job = jobs[i];
    if (!job.generation) {
        records[job.slot] = {};
        materials[job.slot] = {};
        current[job.slot] = {};
        return;
    }
    const auto last = DlssIndexedStep{job.source, job.element};
    const auto &instance = sources[last.source].instances[last.element];
    auto next = world[job.slot];
    next.topology = job.geometry < geometryCount ? geometries[job.geometry].topology : 0;
    const auto old = previous[job.slot];
    DlssMotionRecord record{};
    record.gas = instance.traversableHandle;
    record.originalInstanceId = instance.instanceId;
    record.generation = job.generation;
    bool valid = next.generation == job.generation && old.generation == job.generation;
    if (job.geometry < geometryCount) {
        const auto geometry = geometries[job.geometry];
        valid = valid && old.topology == next.topology && geometry.valid;
        const auto hash = hashes[job.geometry], previousHash = previousHashes[job.geometry];
        valid = valid && hash.available && previousHash.available &&
                hash.generation == previousHash.generation && hash.a == previousHash.a &&
                hash.b == previousHash.b;
        record.vertices = geometry.vertices;
        record.vertexCount = geometry.vertexCount;
    } else if (!(job.flags & DlssIndexedRigid) && sceneChanged) {
        // Curves and other untracked deformations have no previous vertices.
        // Preserve their conservative invalidation instead of assuming rigidity.
        valid = false;
    }
    if (valid) {
        record.flags = DlssMotionHistoryValid;
        // A clean geometry snapshot covers both positions and index ordering.
        // The placement can still have moved through any of its ancestors.
        if (reuseHitVertices && job.geometry < geometryCount && !geometries[job.geometry].indicesChanged)
            record.flags |= DlssMotionPositionsUnchanged;
        for (unsigned j = 0; j < 12; ++j)
            record.previous[j] = old.world[j];
    }
    records[job.slot] = record;
    materials[job.slot] = {record.gas, record.originalInstanceId, 0};
    current[job.slot] = next;
}
__global__ void copyIndexedInstances(OptixInstance *out, const OptixInstance *input, const uint32_t *ids,
                                     unsigned count) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        auto value = input[i];
        value.instanceId = ids[i];
        out[i] = value;
    }
}
template<class T> struct Patch { unsigned index; T value; };
template<class T> __global__ void scatter(T *out, const Patch<T> *patches, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[patches[i].index] = patches[i].value;
}
// Contiguous edits use DMA directly. Fragmented edits share one upload and
// one scatter launch, including when recycled robot slots are far apart.
template<class T> struct PatchUpload {
    const std::vector<DlssIndexedRange> &ranges;
    unsigned count = 0;
    explicit PatchUpload(const std::vector<DlssIndexedRange> &r) : ranges(r) {
        for (auto range : ranges) count += range.count;
    }
    size_t bytes() const { return size_t(count) * (ranges.size() > 4 ? sizeof(Patch<T>) : sizeof(T)); }
    void submit(Buffer &dest, Buffer &scratch, char *p, const std::vector<T> &values) const {
        if (!count) return;
        dest.reserve(values.size() * sizeof(T), true);
        if (ranges.size() > 4) {
            auto *patch = reinterpret_cast<Patch<T> *>(p);
            for (auto r : ranges)
                for (unsigned i = r.first; i < r.first + r.count; ++i)
                    *patch++ = {i, values[i]};
            scratch.reserve(bytes());
            check(cudaMemcpyAsync(scratch.data, p, bytes(), cudaMemcpyHostToDevice, 0));
            scatter<<<(count + blockSize - 1) / blockSize, blockSize>>>(
                dest.as<T>(), scratch.as<Patch<T>>(), count);
        } else {
            for (auto r : ranges) {
                const size_t bytes = size_t(r.count) * sizeof(T);
                std::memcpy(p, values.data() + r.first, bytes);
                check(cudaMemcpyAsync(dest.as<T>() + r.first, p, bytes, cudaMemcpyHostToDevice, 0));
                p += bytes;
            }
        }
    }
};
} // namespace
struct DlssMotionGpu::Impl {
    Buffer jobs, steps, sources, geometry, world, current, previous, records, hashes, previousHashes;
    Buffer jobPatches, stepPatches, transformBlocks, recordBlocks;
    Dispatch transformDispatch, recordDispatch;
    std::vector<DlssIndexedRange> previousDirty, currentDirty, recordWork;
    Upload upload;
    unsigned count = 0, storageSlots = 0;

    DlssMaterialIdentity *materialIds() const {
        return reinterpret_cast<DlssMaterialIdentity *>(records.as<DlssMotionRecord>() + storageSlots);
    }
    void reserveRecords(unsigned count) {
        const unsigned slots = dlssMotionStorageSlots(count);
        if (slots == storageSlots)
            return;
        Buffer next;
        next.reserve(size_t(slots) * (sizeof(DlssMotionRecord) + sizeof(DlssMaterialIdentity)), true);
        const auto keep = std::min(storageSlots, slots);
        if (keep) {
            check(cudaMemcpyAsync(next.data, records.data, size_t(keep) * sizeof(DlssMotionRecord),
                                  cudaMemcpyDeviceToDevice, 0));
            check(cudaMemcpyAsync(next.as<DlssMotionRecord>() + slots, materialIds(), size_t(keep) * sizeof(DlssMaterialIdentity),
                                  cudaMemcpyDeviceToDevice, 0));
        }
        records.swap(next);
        storageSlots = slots;
    }
};
DlssMotionGpu::DlssMotionGpu() : impl(std::make_unique<Impl>()) {}
DlssMotionGpu::~DlssMotionGpu() = default;
void DlssMotionGpu::prepareIndexed(const std::vector<DlssIndexedJob> &jobs,
                                   const std::vector<DlssIndexedStep> &paths,
                                   const std::vector<DlssIndexedSource> &sources,
                                   const DlssMotionUpdates &updates, unsigned capacity,
                                   const DlssMotionGeometry *geometries, unsigned geometryCount,
                                   float3 eye, bool sceneChanged, bool reuseHitVertices) {
    auto &s = *impl;
    s.count = capacity;
    s.currentDirty = updates.records;
    dlssMergeRanges(s.currentDirty);
    if (jobs.empty())
        return;
    // A changed placement needs one more draw after it stops moving: its last
    // rendered transform becomes the previous transform and both state banks
    // agree. All unaffected records and state slots stay resident untouched.
    s.recordWork = s.currentDirty;
    s.recordWork.insert(s.recordWork.end(), s.previousDirty.begin(), s.previousDirty.end());
    dlssMergeRanges(s.recordWork);
    s.transformDispatch.set(updates.transforms);
    s.recordDispatch.set(s.recordWork);
    s.world.reserve(size_t(capacity) * sizeof(State), true);
    s.current.reserve(size_t(capacity) * sizeof(State), true);
    s.previous.reserve(size_t(capacity) * sizeof(State), true);
    s.reserveRecords(capacity);
    const auto align = [](size_t n) { return (n + 15) & ~size_t(15); };
    const PatchUpload<DlssIndexedJob> jobUpload(updates.jobs);
    const PatchUpload<DlssIndexedStep> pathUpload(updates.paths);
    const auto sourceBytes = sources.size() * sizeof(sources[0]),
               geometryBytes = size_t(geometryCount) * sizeof(geometries[0]);
    const auto pathAt = align(jobUpload.bytes()), sourceAt = align(pathAt + pathUpload.bytes()),
               geometryAt = align(sourceAt + sourceBytes), transformAt = align(geometryAt + geometryBytes),
               recordAt = align(transformAt + s.transformDispatch.blocks.size() * sizeof(DlssIndexedRange)),
               total = recordAt + s.recordDispatch.blocks.size() * sizeof(DlssIndexedRange);
    auto *bytes = static_cast<char *>(s.upload.reserve(total));
    const auto copy = [&](Buffer &buffer, size_t offset, const void *input, size_t n) {
        if (!n)
            return;
        buffer.reserve(n);
        std::memcpy(bytes + offset, input, n);
        check(cudaMemcpyAsync(buffer.data, bytes + offset, n, cudaMemcpyHostToDevice, 0));
    };
    jobUpload.submit(s.jobs, s.jobPatches, bytes, jobs);
    pathUpload.submit(s.steps, s.stepPatches, bytes + pathAt, paths);
    copy(s.sources, sourceAt, sources.data(), sourceBytes);
    copy(s.geometry, geometryAt, geometries, geometryBytes);
    copy(s.transformBlocks, transformAt, s.transformDispatch.blocks.data(), s.transformDispatch.blocks.size() * sizeof(DlssIndexedRange));
    copy(s.recordBlocks, recordAt, s.recordDispatch.blocks.data(), s.recordDispatch.blocks.size() * sizeof(DlssIndexedRange));
    s.upload.record();
    if (geometryCount) {
        s.hashes.reserve(size_t(geometryCount) * sizeof(GeometryHash), true);
        s.previousHashes.reserve(size_t(geometryCount) * sizeof(GeometryHash), true);
        initializeGeometryHashes<<<(geometryCount + 127) / 128, 128>>>(
            s.geometry.as<DlssMotionGeometry>(), geometryCount, s.previousHashes.as<GeometryHash>(),
            s.hashes.as<GeometryHash>());
        fingerprintGeometry<<<dim3(geometryCount, 16), 128>>>(
            s.geometry.as<DlssMotionGeometry>(), geometryCount, s.previousHashes.as<GeometryHash>(),
            s.hashes.as<GeometryHash>());
    }
    if (s.transformDispatch.count)
        composeIndexedMotion<<<s.transformDispatch.count, blockSize>>>(
            s.jobs.as<DlssIndexedJob>(), s.steps.as<DlssIndexedStep>(), s.sources.as<DlssIndexedSource>(),
            s.transformBlocks.as<DlssIndexedRange>(), s.transformDispatch.direct, eye, s.world.as<State>());
    if (s.recordDispatch.count)
        indexedMotionRecords<<<s.recordDispatch.count, blockSize>>>(
            s.jobs.as<DlssIndexedJob>(), s.recordBlocks.as<DlssIndexedRange>(), s.recordDispatch.direct,
            s.sources.as<DlssIndexedSource>(), s.world.as<State>(), s.previous.as<State>(), s.current.as<State>(),
            s.geometry.as<DlssMotionGeometry>(), geometryCount, s.hashes.as<GeometryHash>(),
            s.previousHashes.as<GeometryHash>(), s.records.as<DlssMotionRecord>(), s.materialIds(), sceneChanged, reuseHitVertices);
    check(cudaGetLastError());
}
void DlssMotionGpu::commit() {
    impl->currentDirty.swap(impl->previousDirty);
    impl->current.swap(impl->previous);
    impl->hashes.swap(impl->previousHashes);
}
const DlssMotionRecord *DlssMotionGpu::records() const {
    return impl->count ? impl->records.as<DlssMotionRecord>() : nullptr;
}
unsigned DlssMotionGpu::count() const {
    return impl->count;
}
void dlssCopyIndexedInstances(OptixInstance *out, const OptixInstance *input, const uint32_t *ids,
                              unsigned count) {
    if (count)
        copyIndexedInstances<<<(count + 127) / 128, 128>>>(out, input, ids, count);
    check(cudaGetLastError());
}
} // namespace xinxinoptix
