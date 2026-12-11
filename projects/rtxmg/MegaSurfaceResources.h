#pragma once
#include "MegaSceneSource.h"
#include "AllocatorBudget.h"
#include "OtkGeometryPool.h"
#include "MegaSurfaceDevice.h"
#include "MegaSurface.h"
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <optix_types.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace zeno::mega::surface {
inline void check(cudaError_t e) {
  if (e)
    throw std::runtime_error(std::string("Mega surface CUDA: ") +
                             cudaGetErrorString(e));
}
inline void check(OptixResult e) {
  if (e != OPTIX_SUCCESS)
    throw std::runtime_error("Mega surface OptiX: " + std::to_string(int(e)));
}
template <class T> T *ptr(CUdeviceptr p) { return reinterpret_cast<T *>(p); }
struct BuildPool {
  cudaMemPool_t memory{};
  std::shared_ptr<zeno::gpu_memory::OtkGeometryPool> otk, otkScratch;
  uint64_t cacheLimit;
  std::chrono::steady_clock::time_point nextCheck{};
  BuildPool(const BuildPool &) = delete;
  BuildPool &operator=(const BuildPool &) = delete;
  explicit BuildPool(uint64_t limit = 1024 * zeno::gpu_memory::MiB)
      : cacheLimit(limit) {
    int device{};
    check(cudaGetDevice(&device));
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    check(cudaMemPoolCreate(&memory, &props));
    uint64_t threshold = cacheLimit;
    check(cudaMemPoolSetAttribute(memory, cudaMemPoolAttrReleaseThreshold,
                                  &threshold));
  }
  ~BuildPool() {
    otk.reset();
    otkScratch.reset();
    if (memory)
      cudaMemPoolDestroy(memory);
  }
  std::shared_ptr<zeno::gpu_memory::OtkGeometryPool> otkOwner(cudaStream_t stream, bool scratch = false) {
    auto& owner = scratch ? otkScratch : otk;
    if (!owner && zeno::gpu_memory::useOtkGeometryPool())
      owner = std::make_shared<zeno::gpu_memory::OtkGeometryPool>(memory, stream);
    return owner;
  }
  void maintain(bool force = false) {
    const auto now = std::chrono::steady_clock::now();
    if (!force && now < nextCheck)
      return;
    nextCheck = now + std::chrono::milliseconds(200);
    size_t free{}, total{};
    check(cudaMemGetInfo(&free, &total));
    zeno::gpu_memory::PoolUsage pool;
    check(cudaMemPoolGetAttribute(memory, cudaMemPoolAttrReservedMemCurrent,
                                   &pool.reserved));
    check(cudaMemPoolGetAttribute(memory, cudaMemPoolAttrUsedMemCurrent,
                                   &pool.used));
    if (otk || otkScratch)
      pool.used = (otk ? otk->logicalUsed() : 0) +
                  (otkScratch ? otkScratch->logicalUsed() : 0);
    const uint64_t allowance = zeno::gpu_memory::rendererMemoryPressure.load(std::memory_order_relaxed) > .85f
        ? 0 : std::min(cacheLimit, zeno::gpu_memory::buildCacheBudget(total, free, pool));
    if (otkScratch) otkScratch->trim(0);
    if (otk) otk->trim(allowance);
    uint64_t threshold = pool.used +
        allowance;
    check(cudaMemPoolSetAttribute(memory, cudaMemPoolAttrReleaseThreshold,
                                  &threshold));
    if (pool.reserved > threshold + 64 * zeno::gpu_memory::MiB)
      check(cudaMemPoolTrimTo(memory, size_t(threshold)));
  }
};
struct Buffer {
  CUdeviceptr p = 0;
  size_t bytes = 0;
  std::shared_ptr<zeno::gpu_memory::OtkGeometryPool> owner;
  bool defaultOwner = false;
  bool dedicatedScratch = false;
  explicit Buffer(bool scratch = false) : dedicatedScratch(scratch) {}
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (p && owner) owner->releaseDrained(p, bytes);
    else if (p)
      cudaFree(ptr<void>(p));
  }
  void swap(Buffer& other) noexcept {
    using std::swap;
    swap(p,other.p);swap(bytes,other.bytes);swap(owner,other.owner);
    swap(defaultOwner,other.defaultOwner);swap(dedicatedScratch,other.dedicatedScratch);
  }
  void reserve(size_t n, cudaStream_t stream, BuildPool* pool = nullptr) {
    if (n <= bytes)
      return;
    const auto capacity = zeno::gpu_memory::allocationCapacity(n);
    // reserve() never preserves contents. Callers already fence previous
    // readers on this stream, so retire the old storage before replacement.
    // This also lets the pool reuse it instead of requiring both allocations
    // simultaneously at every small animation/LOD size increase.
    if (p) {
      if (owner) owner->release(p, bytes, stream);
      else check(cudaFreeAsync(ptr<void>(p), stream));
      p = 0;
      bytes = 0;
    }
    if (zeno::gpu_memory::useOtkGeometryPool()) {
      owner = pool ? pool->otkOwner(stream, dedicatedScratch)
                   : zeno::gpu_memory::defaultOtkGeometryPool(stream, dedicatedScratch);
      defaultOwner = pool == nullptr;
      p = owner->allocate(capacity, stream);
      bytes = capacity;
      if (defaultOwner || dedicatedScratch) owner->trim(0); // Default CUDA pool already supplies its cache.
      return;
    }
    void *data = nullptr;
    if (pool)
      check(cudaMallocFromPoolAsync(&data, capacity, pool->memory, stream));
    else
      check(cudaMallocAsync(&data, capacity, stream));
    p = reinterpret_cast<CUdeviceptr>(data);
    bytes = capacity;
  }
  void release(cudaStream_t stream) {
    if (p && owner) {
      owner->release(p, bytes, stream);
      if (defaultOwner || dedicatedScratch) owner->trim(0);
    }
    else if (p)
      check(cudaFreeAsync(ptr<void>(p), stream));
    p = 0;
    bytes = 0;
  }
  void resizeForBuild(size_t n, cudaStream_t stream, BuildPool* pool = nullptr) {
    // The caller will rebuild every byte and has fenced previous readers.
    // Return a substantially oversized bank after moving away from a close-up.
    if (zeno::gpu_memory::excessCapacity(bytes, n))
      release(stream);
    reserve(n, stream, pool);
  }
  template <class T> void upload(const std::vector<T> &v, cudaStream_t stream,
                                 BuildPool* pool = nullptr) {
    if (v.empty())
      return;
    reserve(v.size() * sizeof(T), stream, pool);
    check(cudaMemcpyAsync(ptr<void>(p), v.data(), v.size() * sizeof(T),
                          cudaMemcpyHostToDevice, stream));
  }
};
struct Event {
  cudaEvent_t event{};
  explicit Event(bool timing = false) {
    check(cudaEventCreateWithFlags(&event, timing ? cudaEventDefault
                                                  : cudaEventDisableTiming));
  }
  ~Event() {
    if (event)
      cudaEventDestroy(event);
  }
  void record(cudaStream_t s) { check(cudaEventRecord(event, s)); }
};
template <class T> struct Pinned {
  T *data = nullptr;
  size_t capacity = 0;
  ~Pinned() {
    if (data)
      cudaFreeHost(data);
  }
  void reserve(size_t n) {
    if (n <= capacity)
      return;
    if (data)
      check(cudaFreeHost(data));
    check(cudaHostAlloc(reinterpret_cast<void **>(&data), n * sizeof(T),
                        cudaHostAllocDefault));
    capacity = n;
  }
};
class Textures {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  explicit Textures(ShadingTextureLoader = {});
  ~Textures();
  // Register all shading uses before loading tables that share height maps.
  void prepare(const std::vector<SurfaceMaterial> &,
               const std::vector<zeno_mega_surface::Face>* faces=nullptr);
  std::vector<zeno_mega_surface::Material>
  load(const std::vector<SurfaceMaterial> &);
  uint64_t bytes() const;
};
} // namespace zeno::mega::surface
