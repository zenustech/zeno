#pragma once
#include "DlssMotion.h"
#include <optix_types.h>
#include <algorithm>
#include <memory>
#include <vector>

namespace xinxinoptix {
constexpr uint32_t DlssNoGeometry = ~uint32_t(0);
constexpr uint32_t DlssIndexedRigid = 1u;
struct DlssMotionGeometry {
    const float3 *vertices;
    uint32_t vertexCount, topology, valid, indicesChanged;
    const uint3 *indices = nullptr;
    uint32_t triangleCount = 0, currentVertexCount = 0;
};
// Compiled once per native instance layout. IDs address records directly;
// changes to matrices and GAS handles do not change a placement's identity.
struct DlssIndexedStep {
    uint32_t source, element;
};
struct DlssIndexedJob {
    uint32_t slot, path, depth, geometry;
    uint32_t generation, flags, source, element;
};
struct DlssIndexedRange {
    uint32_t first, count;
};
inline void dlssAppendRange(std::vector<DlssIndexedRange> &ranges, unsigned first, unsigned count = 1) {
    if (!count) return;
    if (!ranges.empty() && ranges.back().first + ranges.back().count == first)
        ranges.back().count += count;
    else
        ranges.push_back({first, count});
}
inline void dlssMergeRanges(std::vector<DlssIndexedRange> &ranges) {
    std::sort(ranges.begin(), ranges.end(), [](auto a, auto b) { return a.first < b.first; });
    size_t out = 0;
    for (auto r : ranges) {
        if (out && r.first <= ranges[out - 1].first + ranges[out - 1].count) {
            auto &last = ranges[out - 1];
            last.count = std::max(last.count, r.first + r.count - last.first);
        } else
            ranges[out++] = r;
    }
    ranges.resize(out);
}
// A job keeps its address when other branches insert, remove or reorder leaves.
struct DlssMotionUpdates {
    std::vector<DlssIndexedRange> jobs, paths, transforms, records;
};
struct DlssIndexedSource {
    const OptixInstance *instances;
    uint32_t count, reserved;
};
class DlssMotionGpu {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    DlssMotionGpu();
    ~DlssMotionGpu();
    void prepareIndexed(const std::vector<DlssIndexedJob> &jobs, const std::vector<DlssIndexedStep> &paths,
                        const std::vector<DlssIndexedSource> &sources,
                        const DlssMotionUpdates &updates, unsigned capacity,
                        const DlssMotionGeometry *geometry, unsigned geometryCount, float3 eye,
                        bool sceneChanged = false, bool reuseHitVertices = true);
    void commit();
    const DlssMotionRecord *records() const;
    unsigned count() const;
};
void dlssCopyIndexedInstances(OptixInstance *destination, const OptixInstance *source, const uint32_t *slots,
                              unsigned count);
} // namespace xinxinoptix
