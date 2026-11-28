#pragma once
#include <cuda/cstdint.h>
#include <vector_types.h>

// One logical leaf instance, independent of IAS folding and user instance IDs.
struct DlssMotionRecord
{
    uint64_t gas;
    const float3 *vertices;
    uint32_t vertexCount;
    float current[12];
    float previous[12];
};

#ifdef __CUDACC__
__device__ inline bool dlssSameTransform(const float *a, const float *b)
{
    for (int i = 0; i < 12; ++i)
        if (fabsf(a[i] - b[i]) > 1.e-4f * fmaxf(1.f, fmaxf(fabsf(a[i]), fabsf(b[i]))))
            return false;
    return true;
}

__device__ inline const DlssMotionRecord *dlssFindInstance(const DlssMotionRecord *records, unsigned count,
                                                          uint64_t gas, const float *transform)
{
    // GAS and X translation make a compact searchable index. Compare the full
    // matrix with tolerance because nested OptiX transforms may use FMA.
    const float tolerance = 1.e-4f * fmaxf(1.f, fabsf(transform[3]));
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        const auto &r = records[mid];
        if (r.gas < gas || (r.gas == gas && r.current[3] < transform[3] - tolerance)) lo = mid + 1;
        else hi = mid;
    }
    const DlssMotionRecord *found = nullptr;
    for (; lo < count; ++lo) {
        const auto &r = records[lo];
        if (r.gas != gas || r.current[3] > transform[3] + tolerance) break;
        if (!dlssSameTransform(r.current, transform)) continue;
        // Coincident instances with different histories have no unique match.
        if (found && (!dlssSameTransform(found->previous, r.previous) || found->vertices != r.vertices)) return nullptr;
        found = &r;
    }
    return found;
}

__device__ inline float3 dlssTransformPoint(const float *m, float3 p)
{
    return {m[0]*p.x + m[1]*p.y + m[2]*p.z + m[3],
            m[4]*p.x + m[5]*p.y + m[6]*p.z + m[7],
            m[8]*p.x + m[9]*p.y + m[10]*p.z + m[11]};
}
#endif
