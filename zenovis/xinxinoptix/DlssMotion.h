#pragma once
#ifdef __CUDACC_RTC__
#include <cuda/cstdint.h>
#else
#include <cstdint>
#endif
#include <vector_types.h>

constexpr uint32_t DlssMotionHistoryValid = 1u;
struct DlssMotionRecord {
    uint64_t gas;
    const float3 *vertices;
    uint32_t vertexCount, originalInstanceId, flags, generation;
    // Scene-world coordinates. Camera origins are applied only when projecting.
    float previous[12];
};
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
    const auto *record = dlssFindInstance(records, count, gas, id);
    return record ? record->originalInstanceId : id;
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
