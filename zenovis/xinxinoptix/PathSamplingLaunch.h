#pragma once

// Shared with the embedded NVRTC sources. Sampling needs no GPU allocations.
namespace zeno_path_sampling {
struct Launch {
    unsigned sampleIndex;
    unsigned seed;
};

// The surface BSDF retains zeno-main's sixteen dimensions per bounce. Keep
// camera, termination and variable-length draws in separate dimension ranges.
constexpr unsigned CameraFilter = 0x10000000u;
constexpr unsigned CameraLens = CameraFilter + 2u;
constexpr unsigned RouletteBase = 0x20000000u; // four dimensions per bounce
constexpr unsigned ShadowBase = 0x40000000u;
constexpr unsigned ShadowStride = 1u << 20;
constexpr unsigned SequentialBase = 0x80000000u;
}
