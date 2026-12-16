#pragma once
#include <cuda_runtime.h>
#include <cstdint>

struct SurfaceMotionHit;
namespace zeno::water {

// Per-scene scratch, ordered on the same CUDA stream as the RR unpack pass.
class WaterReconstruction {
    void* storage = nullptr;
    size_t capacity = 0;
public:
    WaterReconstruction() = default;
    WaterReconstruction(const WaterReconstruction&) = delete;
    WaterReconstruction& operator=(const WaterReconstruction&) = delete;
    ~WaterReconstruction() { clear(); }

    void clear() noexcept;
    size_t bytes() const { return capacity; }
    void apply(uint64_t slots, const SurfaceMotionHit* hits, const float2* motion,
               const float4* raw, float3* output, unsigned width, unsigned height);
};
}
