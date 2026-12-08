#pragma once
#include "DlssMotion.h"
#include <optix_types.h>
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
                        const std::vector<DlssIndexedRange> &dirty, unsigned capacity, bool planChanged,
                        const DlssMotionGeometry *geometry, unsigned geometryCount, float3 eye,
                        bool sceneChanged = false);
    void commit();
    const DlssMotionRecord *records() const;
    unsigned count() const;
};
void dlssCopyIndexedInstances(OptixInstance *destination, const OptixInstance *source, const uint32_t *slots,
                              unsigned count);
} // namespace xinxinoptix
