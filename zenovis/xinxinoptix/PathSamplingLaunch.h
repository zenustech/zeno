#pragma once

// POD shared with the embedded NVRTC sources. Zero selects the original path.
namespace zeno_path_sampling {
// Preserve the FAST identifier used by existing renderer recordings.
enum Mode : unsigned { Legacy=0, FAST=3, SobolBurley=4 };
constexpr unsigned MaskSide=128;
constexpr unsigned MaskDepth=32;
struct Launch {
    const unsigned char* scalar;
    const unsigned char* vector2;
    unsigned mode;
    unsigned sampleIndex;
    unsigned seed;
    unsigned independentTiles;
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
