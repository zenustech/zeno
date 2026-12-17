#pragma once
#include <cuda_runtime.h>
#include <cstdint>

struct SurfaceMotionHit;
namespace zeno::water {

// Per-scene scratch, ordered on the same CUDA stream as the RR unpack pass.
class WaterReconstruction {
    void* storage = nullptr;
    size_t capacity = 0;
    void* history = nullptr;
    size_t historyBytes = 0;
    const float3* previousOutput = nullptr;
    unsigned previousWidth = 0, previousFrame = ~0u;
public:
    WaterReconstruction() = default;
    WaterReconstruction(const WaterReconstruction&) = delete;
    WaterReconstruction& operator=(const WaterReconstruction&) = delete;
    ~WaterReconstruction() { clear(); }

    void clearGrid() noexcept;
    void clearHistory() noexcept;
    void clear() noexcept { clearGrid(); clearHistory(); }
    size_t bytes() const { return capacity + historyBytes; }
    // When image is nonzero, unpack all pixels, accumulating stationary ocean
    // pixels in the previous display. Otherwise the display is already current.
    void apply(uint64_t stabilized, uint64_t progressive, const SurfaceMotionHit* hits,
               const float2* motion, const float4* raw, float3* output, unsigned width,
               unsigned height, unsigned frame, cudaSurfaceObject_t image);
};
}
