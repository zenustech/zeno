#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace zeno::gpu_memory {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t DefaultCacheLimit = 512 * MiB;
inline uint64_t allocationCapacity(uint64_t requested) {
    constexpr uint64_t granule = 64ull << 10;
    if (requested > std::numeric_limits<uint64_t>::max() - (granule - 1))
        throw std::runtime_error("GPU buffer capacity overflow");
    return requested < granule ? std::max<uint64_t>(requested,256)
                               : (requested+granule-1)/granule*granule;
}
inline bool excessCapacity(uint64_t capacity, uint64_t required) {
    return required < capacity / 2 && capacity - required >= 16 * MiB;
}
struct PoolUsage {
    uint64_t reserved = 0, used = 0;
    uint64_t cached() const { return reserved > used ? reserved - used : 0; }
};
inline uint64_t cacheHeadroom(uint64_t total) {
    return std::clamp(total / 8, 512 * MiB, 3072 * MiB);
}
// CUDA's free count and WDDM's process budget describe different limits. Keep
// room for the next complete back scene as well as the currently traced scene.
inline uint64_t deviceHeadroom(uint64_t free, uint64_t processBudget=0, uint64_t processUsed=0) {
    return processBudget ? std::min(free,processBudget>processUsed?processBudget-processUsed:0) : free;
}
inline float memoryPressure(uint64_t total, uint64_t free, uint64_t reclaimable,
                            uint64_t processBudget = 0, uint64_t processUsed = 0) {
    if (!total) return 0.f;
    uint64_t available = deviceHeadroom(std::min(free,total),processBudget,processUsed);
    available += std::min(reclaimable, total - available);
    const auto keep = cacheHeadroom(total);
    const auto band = std::max(256 * MiB, keep / 6);
    // The existing LOD policy coarsens above .85 and recovers below .70.
    // Map physical headroom onto that policy without requiring the whole
    // renderer's resident working set to fall below 70% before recovery.
    return std::clamp(.70f + .15f * float(double(keep) - double(available)) / float(band), 0.f, 1.25f);
}
// The renderer has one OptiX context. Its private animation pools also consult
// the latest pressure sample, including pools maintained on another thread.
inline std::atomic<float> rendererMemoryPressure{0.f};
inline uint64_t buildCacheBudget(uint64_t total, uint64_t free, PoolUsage pool) {
    const auto available = free + pool.cached();
    const auto keep = cacheHeadroom(total);
    return std::min(1024 * MiB, available > keep ? available - keep : 0);
}
struct CacheBudgets {
    uint64_t ordinary = 0, residency = 0;
};
// Release thresholds include live allocations. Split only the spare cache
// allowance; render data and the configured geometry/texture budgets stay live.
inline CacheBudgets cacheBudgets(uint64_t total, uint64_t free,
    PoolUsage ordinary, PoolUsage residency, uint64_t residencyLimit) {
    const auto headroom = cacheHeadroom(total);
    const auto reclaimable = ordinary.cached() + residency.cached();
    const auto available = free + reclaimable;
    const auto maximum = DefaultCacheLimit + residencyLimit;
    const auto budget = std::min(maximum, available > headroom ? available - headroom : 0);
    const auto a = std::min(DefaultCacheLimit, budget * DefaultCacheLimit / maximum);
    // Avoid changing allocator hints for every small streaming fluctuation.
    constexpr uint64_t quantum = 64 * MiB;
    return {a / quantum * quantum,
            std::min(residencyLimit, budget - a) / quantum * quantum};
}
} // namespace zeno::gpu_memory
