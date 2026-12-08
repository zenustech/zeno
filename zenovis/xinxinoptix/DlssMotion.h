#pragma once
#ifdef __CUDACC_RTC__
#include <cuda/cstdint.h>
#else
#include <cstdint>
#endif
#include <vector_types.h>

constexpr uint32_t DlssMotionHistoryValid = 1u;
// The hit triangle has unchanged positions and can supply the previous point for this guide mode.
constexpr uint32_t DlssMotionPositionsUnchanged = 2u;
struct DlssMotionRecord {
    uint64_t gas;
    const float3 *vertices;
    uint32_t vertexCount, originalInstanceId, flags, generation;
    // Scene-world coordinates. Camera origins are applied only when projecting.
    float previous[12];
};
struct alignas(16) DlssMaterialIdentity {
    uint64_t gas;
    uint32_t originalInstanceId, reserved;
};
static_assert(sizeof(DlssMaterialIdentity) == 16 && sizeof(DlssMotionRecord) % 16 == 0);
// The allocation contains contiguous motion records followed by compact material IDs.
// Dense placement slots can grow within a block without moving the material array.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned dlssMotionStorageSlots(unsigned count) { return (count + 255u) & ~255u; }
#ifdef __CUDACC__
__device__ inline const DlssMotionRecord *dlssFindInstance(const DlssMotionRecord *records, unsigned count,
                                                           uint64_t gas, unsigned instance) {
    if (!records || instance >= count)
        return nullptr;
    const auto *result = records + instance;
    return result->gas == gas ? result : nullptr;
}
__device__ inline unsigned dlssOriginalInstanceId(const DlssMotionRecord *records, unsigned count,
                                                  uint64_t gas, unsigned id) {
    if (!records || id >= count)
        return id;
    const auto *materials = reinterpret_cast<const DlssMaterialIdentity *>(records + dlssMotionStorageSlots(count));
    const auto &material = materials[id];
    return material.gas == gas ? material.originalInstanceId : id;
}
__device__ inline float3 dlssTransformPoint(const float *m, float3 p) {
    return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
}
__device__ inline float3 dlssPreviousPoint(const DlssMotionRecord &motion, float3 p, float3 eye) {
    const auto *m = motion.previous;
    // Subtract the floating origin before adding vertex coordinates, retaining
    // the existing camera-relative projection precision.
    return {m[0] * p.x + m[1] * p.y + m[2] * p.z + (m[3] - eye.x),
            m[4] * p.x + m[5] * p.y + m[6] * p.z + (m[7] - eye.y),
            m[8] * p.x + m[9] * p.y + m[10] * p.z + (m[11] - eye.z)};
}
#endif
