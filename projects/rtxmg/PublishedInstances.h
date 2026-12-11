#pragma once
#include <optix_types.h>
#include <cstdint>
namespace zeno::mega {
// Immutable published input, retained by the source's rendered() fences.
// Consumers may copy/patch it on their CUDA stream without a host readback.
struct PublishedInstances {
    const OptixInstance *data = nullptr;
    uint32_t count = 0;
    uint64_t transformRevision = 1;
};
} // namespace zeno::mega
