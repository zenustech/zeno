#pragma once
#include <OptiXToolkit/Memory/HeapSuballocator.h>
#include <OptiXToolkit/Memory/MemoryPool.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <string>
#include <vector>

namespace zeno::gpu_memory {
enum class GeometryPoolKind : unsigned { Baked = 1, Animated = 2, Water = 4 };
inline bool useOtkGeometryPool(GeometryPoolKind kind = GeometryPoolKind::Animated) {
    static const unsigned enabled = [] {
        const auto* value = std::getenv("ZENO_MEGA_MEMORY_POOL");
        if (!value || !std::strcmp(value, "cuda")) return 0u;
        if (!std::strcmp(value, "otk")) return 7u;
        if (!std::strcmp(value, "otk-baked")) return 1u;
        if (!std::strcmp(value, "otk-animated")) return 2u;
        if (!std::strcmp(value, "otk-water")) return 4u;
        throw std::runtime_error("Unknown ZENO_MEGA_MEMORY_POOL backend");
    }();
    return (enabled & static_cast<unsigned>(kind)) != 0;
}

// OTK suballocation over the same CUDA backing as the native path. Retirement
// must follow all consumers (including reader waits). Completed retirement
// events protect cross-stream retirement; same-stream reuse stays ordered.
class OtkGeometryPool {
    static constexpr uint64_t Granularity = 8ull << 20;
    cudaMemPool_t backing;
    cudaStream_t stream;
    uint64_t trackedBytes = 0, liveBytes = 0;
    std::atomic<uint64_t> publishedLive{0};
    bool destroying = false;
    std::mutex mutex;
    static void check(cudaError_t error) {
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("OTK geometry pool: ") + cudaGetErrorString(error));
    }
    // OTK does not forward alloc()'s stream when it grows backing storage.
    // Bind it explicitly; growth and retirement must use the build stream.
    struct Allocator {
        OtkGeometryPool& owner;
        CUdeviceptr* base;
        void* allocate(size_t bytes, CUstream = nullptr) {
            void* address = nullptr;
            check(cudaMallocFromPoolAsync(&address, bytes, owner.backing, owner.stream));
            *base = reinterpret_cast<CUdeviceptr>(address);
            return address;
        }
        void free(void* address, CUstream = nullptr) {
            if (owner.destroying) check(cudaFree(address));
            else check(cudaFreeAsync(address, owner.stream));
        }
        bool allocationIsHandle() const { return false; }
    };
    using Pool = otk::MemoryPool<Allocator, otk::HeapSuballocator>;
    struct Arena {
        CUdeviceptr base = 0;
        uint64_t bytes = 0, live = 0;
        std::unique_ptr<Pool> pool;
    };
    std::vector<std::unique_ptr<Arena>> arenas;
    std::map<CUdeviceptr, Arena*> addresses;
    struct Retired {
        Arena* arena;
        CUdeviceptr address;
        size_t bytes;
        cudaEvent_t ready;
    };
    std::deque<Retired> retired;
    std::vector<cudaEvent_t> events;
    void collect(bool wait = false) {
        while (!retired.empty()) {
            auto& item = retired.front();
            auto status = wait ? cudaEventSynchronize(item.ready) : cudaEventQuery(item.ready);
            if (status == cudaErrorNotReady) break;
            check(status);
            item.arena->pool->free({item.address, item.bytes, 0});
            item.arena->live -= item.bytes;
            events.push_back(item.ready);
            retired.pop_front();
        }
    }
    Arena& arenaFor(CUdeviceptr address, size_t bytes) {
        auto it = addresses.upper_bound(address);
        if (it == addresses.begin()) throw std::runtime_error("Unknown OTK geometry allocation");
        auto& arena = *std::prev(it)->second;
        if (address < arena.base || address + bytes > arena.base + arena.bytes || bytes > arena.live)
            throw std::runtime_error("Invalid OTK geometry allocation extent");
        return arena;
    }


public:
    OtkGeometryPool(cudaMemPool_t memory, cudaStream_t orderedStream)
        : backing(memory), stream(orderedStream) {}
    OtkGeometryPool(const OtkGeometryPool&) = delete;
    ~OtkGeometryPool() noexcept {
        // Runtime owners drain their readers before destruction; their stream
        // may already be destroyed when the final Buffer releases this owner.
        try { collect(true); } catch (...) { /* Best-effort cleanup after a device failure. */ }
        for (auto& item : retired) cudaEventDestroy(item.ready);
        for (auto event : events) cudaEventDestroy(event);
        destroying = true;
        arenas.clear();
    }
    CUdeviceptr allocate(size_t bytes, cudaStream_t orderedStream) {
        if (orderedStream != stream)
            throw std::runtime_error("OTK geometry pool used on a different build stream");
        std::lock_guard<std::mutex> lock(mutex);
        collect();
        for (auto& arena : arenas) {
            if (bytes > arena->bytes - arena->live) continue;
            auto block = arena->pool->alloc(bytes, 256, stream);
            if (block.isBad()) continue; // Enough total space, but fragmented.
            arena->live += bytes;
            liveBytes += bytes;
            publishedLive.store(liveBytes, std::memory_order_relaxed);
            return block.ptr;
        }
        auto arena = std::make_unique<Arena>();
        arena->bytes = Granularity * ((bytes + Granularity - 1) / Granularity);
        // One bounded OTK pool per backing arena allows reclaiming any empty
        // arena. OTK releaseMemory() otherwise removes trailing allocations
        // without verifying whether they still contain live blocks.
        arena->pool = std::make_unique<Pool>(new Allocator{*this, &arena->base},
            new otk::HeapSuballocator, arena->bytes, arena->bytes, 0);
        auto block = arena->pool->alloc(bytes, 256, stream);
        if (block.isBad()) throw std::runtime_error("OTK geometry pool allocation failed");
        arena->live = bytes;
        trackedBytes += arena->bytes;
        liveBytes += bytes;
        publishedLive.store(liveBytes, std::memory_order_relaxed);
        addresses.emplace(arena->base, arena.get());
        arenas.push_back(std::move(arena));
        return block.ptr;
    }
    void release(CUdeviceptr address, size_t bytes, cudaStream_t retirementStream) {
        std::lock_guard<std::mutex> lock(mutex);
        collect();
        auto& arena = arenaFor(address, bytes);
        if (retirementStream == stream) {
            // All previous consumers are fenced on this stream. New users of
            // this span run later on the same stream, like cudaFreeAsync plus
            // cudaMallocAsync, without retaining a second copy until completion.
            arena.pool->free({address, bytes, 0});
            arena.live -= bytes;
        } else {
            cudaEvent_t ready = nullptr;
            if (events.empty()) check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            else { ready = events.back(); events.pop_back(); }
            check(cudaEventRecord(ready, retirementStream));
            retired.push_back({&arena, address, bytes, ready});
        }
        liveBytes -= bytes;
        publishedLive.store(liveBytes, std::memory_order_relaxed);
    }
    // Runtime destructors have drained their build and ray-reader fences.
    // Their stream may already be destroyed when member Buffers are released.
    void releaseDrained(CUdeviceptr address, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        auto& arena = arenaFor(address, bytes);
        arena.pool->free({address, bytes, 0});
        arena.live -= bytes;
        liveBytes -= bytes;
        publishedLive.store(liveBytes, std::memory_order_relaxed);
    }
    void trim(uint64_t freeCacheBytes) {
        std::lock_guard<std::mutex> lock(mutex);
        collect();
        for (auto it = arenas.begin(); it != arenas.end() && trackedBytes - liveBytes > freeCacheBytes;) {
            if ((*it)->live) { ++it; continue; }
            addresses.erase((*it)->base);
            trackedBytes -= (*it)->bytes;
            it = arenas.erase(it); // Stream-ordered backing retirement.
        }
    }
    std::pair<uint64_t, uint64_t> usage() {
        std::lock_guard<std::mutex> lock(mutex);
        return {trackedBytes, liveBytes};
    }
    uint64_t logicalUsed() const { return publishedLive.load(std::memory_order_relaxed); }
};

// Small/default geometry buffers retain their original CUDA default-pool
// backing. Give buffers on each build stream one shared OTK arena owner; weak
// registry entries do not retain VRAM after that runtime has been destroyed.
inline std::shared_ptr<OtkGeometryPool> defaultOtkGeometryPool(cudaStream_t stream, bool scratch = false) {
    static std::mutex mutex;
    using Key = std::tuple<uintptr_t, uintptr_t, bool>;
    static std::map<Key, std::weak_ptr<OtkGeometryPool>> pools;
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
        throw std::runtime_error("OTK geometry pool requires a current CUDA context");
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = pools.begin(); it != pools.end();) {
        if (it->second.expired()) it = pools.erase(it); else ++it;
    }
    auto& weak = pools[{reinterpret_cast<uintptr_t>(context), reinterpret_cast<uintptr_t>(stream), scratch}];
    auto owner = weak.lock();
    if (!owner) {
        int device = 0;
        cudaMemPool_t memory = nullptr;
        if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetDefaultMemPool(&memory, device) != cudaSuccess)
            throw std::runtime_error("Cannot obtain the CUDA geometry backing pool");
        owner = std::make_shared<OtkGeometryPool>(memory, stream);
        weak = owner;
    }
    return owner;
}
} // namespace zeno::gpu_memory
