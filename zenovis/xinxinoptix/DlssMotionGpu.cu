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
__global__ void composeIndexedMotion(const DlssIndexedJob *jobs, const DlssIndexedStep *steps,
                                     const DlssIndexedSource *sources, DlssIndexedRange range, float3 eye,
                                     State *world) {
    const auto n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= range.count)
        return;
    const auto job = jobs[range.first + n];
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
__global__ void indexedMotionRecords(const DlssIndexedJob *jobs, unsigned count, const DlssIndexedStep *steps,
                                     const DlssIndexedSource *sources, const State *world,
                                     const State *previous, State *current,
                                     const DlssMotionGeometry *geometries, unsigned geometryCount,
                                     const GeometryHash *hashes, const GeometryHash *previousHashes,
                                     DlssMotionRecord *records, bool sceneChanged) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto job = jobs[i];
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
        for (unsigned j = 0; j < 12; ++j)
            record.previous[j] = old.world[j];
    }
    records[job.slot] = record;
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
} // namespace
struct DlssMotionGpu::Impl {
    Buffer jobs, steps, sources, geometry, world, current, previous, records, hashes, previousHashes;
    Upload upload;
    unsigned count = 0, jobsCount = 0;
};
DlssMotionGpu::DlssMotionGpu() : impl(std::make_unique<Impl>()) {}
DlssMotionGpu::~DlssMotionGpu() = default;
void DlssMotionGpu::prepareIndexed(const std::vector<DlssIndexedJob> &jobs,
                                   const std::vector<DlssIndexedStep> &paths,
                                   const std::vector<DlssIndexedSource> &sources,
                                   const std::vector<DlssIndexedRange> &dirty, unsigned capacity,
                                   bool changed, const DlssMotionGeometry *geometries, unsigned geometryCount,
                                   float3 eye, bool sceneChanged) {
    auto &s = *impl;
    s.count = capacity;
    s.jobsCount = unsigned(jobs.size());
    if (jobs.empty())
        return;
    s.world.reserve(size_t(capacity) * sizeof(State), true);
    s.current.reserve(size_t(capacity) * sizeof(State), true);
    s.previous.reserve(size_t(capacity) * sizeof(State), true);
    s.records.reserve(size_t(capacity) * sizeof(DlssMotionRecord), true);
    const auto align = [](size_t n) { return (n + 15) & ~size_t(15); };
    const auto jobBytes = changed ? jobs.size() * sizeof(jobs[0]) : 0,
               pathBytes = changed ? paths.size() * sizeof(paths[0]) : 0;
    const auto sourceBytes = sources.size() * sizeof(sources[0]),
               geometryBytes = size_t(geometryCount) * sizeof(geometries[0]);
    const auto pathAt = align(jobBytes), sourceAt = align(pathAt + pathBytes),
               geometryAt = align(sourceAt + sourceBytes), total = geometryAt + geometryBytes;
    auto *bytes = static_cast<char *>(s.upload.reserve(total));
    const auto copy = [&](Buffer &buffer, size_t offset, const void *input, size_t n) {
        if (!n)
            return;
        buffer.reserve(n);
        std::memcpy(bytes + offset, input, n);
        check(cudaMemcpyAsync(buffer.data, bytes + offset, n, cudaMemcpyHostToDevice, 0));
    };
    copy(s.jobs, 0, jobs.data(), jobBytes);
    copy(s.steps, pathAt, paths.data(), pathBytes);
    copy(s.sources, sourceAt, sources.data(), sourceBytes);
    copy(s.geometry, geometryAt, geometries, geometryBytes);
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
    for (const auto range : dirty)
        if (range.count)
            composeIndexedMotion<<<(range.count + 127) / 128, 128>>>(
                s.jobs.as<DlssIndexedJob>(), s.steps.as<DlssIndexedStep>(), s.sources.as<DlssIndexedSource>(),
                range, eye, s.world.as<State>());
    indexedMotionRecords<<<(s.jobsCount + 127) / 128, 128>>>(
        s.jobs.as<DlssIndexedJob>(), s.jobsCount, s.steps.as<DlssIndexedStep>(),
        s.sources.as<DlssIndexedSource>(), s.world.as<State>(), s.previous.as<State>(), s.current.as<State>(),
        s.geometry.as<DlssMotionGeometry>(), geometryCount, s.hashes.as<GeometryHash>(),
        s.previousHashes.as<GeometryHash>(), s.records.as<DlssMotionRecord>(), sceneChanged);
    check(cudaGetLastError());
}
void DlssMotionGpu::commit() {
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
