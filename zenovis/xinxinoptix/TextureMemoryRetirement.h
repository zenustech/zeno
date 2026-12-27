#pragma once
#include <cuda.h>
#include <cstdint>

#if defined(_WIN32)
#if defined(DemandLoading_EXPORTS)
#define ZENO_TEXTURE_BUDGET_API __declspec(dllexport)
#else
#define ZENO_TEXTURE_BUDGET_API __declspec(dllimport)
#endif
#else
#define ZENO_TEXTURE_BUDGET_API
#endif

namespace zeno::cluster {
struct TextureRetirementStats {
    uint64_t backing{};
};
// Publishes a target and coalesces maintenance into at most one pending pass.
// Cold-page invalidation is published by launchPrepare; existing SDK events
// gate unmapping. Physical arenas are released only after their last tile free.
ZENO_TEXTURE_BUDGET_API void requestTextureMemoryBudget(void* loader,uint64_t bytes,CUstream requestStream);
// Prepared uploads may grow between the sample and the worker sentinel.
// A growth-only target leaves their backing intact when actually applied.
ZENO_TEXTURE_BUDGET_API void requestTextureGrowthLimit(void* loader,uint64_t bytes,CUstream requestStream);
ZENO_TEXTURE_BUDGET_API TextureRetirementStats textureRetirementStats(void* loader);
ZENO_TEXTURE_BUDGET_API void releaseTextureMemoryRetirement(void* loader);
ZENO_TEXTURE_BUDGET_API bool retiringTextureMemory(void* loader);
}
#undef ZENO_TEXTURE_BUDGET_API
