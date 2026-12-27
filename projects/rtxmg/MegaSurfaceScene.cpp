#include "MegaSurface.h"
#include "MegaSurfaceResources.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <set>

namespace zeno::mega {
using namespace surface;
struct SurfaceScene::Impl {
  ShadingTextureLoader textures;
  struct Source {
    std::unique_ptr<SurfaceRuntime> runtime;
    std::shared_ptr<const SnowSource> snow;
    std::string path;
    bool subdivision = true, visible = false;
    std::vector<InstancePlacement> instances;
    unsigned slot = 0, count = 0;
    uint64_t nativeVersion = 0, version = 0, nativeContentVersion = 0, contentVersion = 0;
  };
  std::map<std::string, Source> sources;
  std::array<bool, zeno_mega_surface::MaxObjects> used{};
  std::vector<SurfacePublication> publications;
  std::vector<zeno_mega_surface::Object> directory;
  std::vector<zeno_mega_surface::SnowPlacement> fields;
  Buffer fieldDevice;
  Pinned<zeno_mega_surface::SnowPlacement> fieldUpload;
  bool opaqueShadows = false;
  Buffer device;
  Pinned<zeno_mega_surface::Object> upload;
  Event copied, read, auxiliary;
  bool copyPending = false, wasRead = false, wasAuxiliary = false;
  uint64_t version = 0, contentVersion = 0;
  SurfaceStats stats;
  std::vector<SceneSurface> requested;
  water::View requestedView{};
  unsigned requestedMaxSbt = 0;
  bool deferred = false;
  ~Impl() {
    sources.clear();
    if (copyPending)
      cudaEventSynchronize(copied.event);
  }
  unsigned allocate(unsigned count) {
    for (unsigned i = 0; i + count <= used.size(); ++i) {
      if (std::none_of(used.begin() + i, used.begin() + i + count,
                       [](bool v) { return v; })) {
        std::fill(used.begin() + i, used.begin() + i + count, true);
        return i;
      }
    }
    throw std::runtime_error("Too many Mega surface objects");
  }
  void release(Source &source) {
    std::fill(used.begin() + source.slot,
              used.begin() + source.slot + source.count, false);
    source.runtime.reset();
    source.snow.reset();
    source.count = 0;
  }
};
SurfaceScene::SurfaceScene(ShadingTextureLoader textures) : impl(std::make_unique<Impl>()) {
  impl->textures=std::move(textures);
}
SurfaceScene::~SurfaceScene() = default;
bool SurfaceScene::update(OptixDeviceContext context, unsigned maxSbt,
                          const std::vector<SceneSurface> &settings,
                          water::View view, bool interactive, bool deferBuild) {
  auto &p = *impl;
  p.deferred = interactive && deferBuild;
  if (p.deferred) {
    p.requested = settings;
    p.requestedView = view;
    p.requestedMaxSbt = maxSbt;
  } else {
    p.requested.clear();
  }
  bool changed = false;
  std::set<std::string> keys;
  for (const auto &s : settings)
    if (!keys.insert(s.key).second)
      throw std::runtime_error("Duplicate Mega surface object name");
  for (auto it = p.sources.begin(); it != p.sources.end();)
    if (!keys.count(it->first)) {
      p.release(it->second);
      it = p.sources.erase(it);
      changed = true;
    } else
      ++it;
  SurfaceStats stats{};
  struct Work {
    const SceneSurface *input;
    uint64_t cost;
  };
  std::vector<Work> work;
  bool measured = true;
  for (const auto &input : settings) {
    uint64_t cost = 0;
    if (input.visible) {
      const auto source = p.sources.find(input.key);
      if (source == p.sources.end() || !source->second.runtime ||
          source->second.path != input.settings.source ||
          source->second.snow != input.settings.snow ||
          source->second.subdivision != input.settings.subdivision ||
          !sameInstancePoses(source->second.instances, input.settings.instances)) {
        measured = false;
      } else {
        const auto previous = source->second.runtime->statistics();
        measured &= previous.clusters != 0;
        cost = uint64_t(previous.triangles) + previous.clusters;
      }
    }
    work.push_back({&input, cost});
  }
  if (measured) {
    // Deferred animation can start the longest selection while the CPU
    // queues the smaller sources. Blocking builds finish small jobs first.
    std::stable_sort(work.begin(), work.end(), [&](const Work &a, const Work &b) {
      return p.deferred ? a.cost > b.cost : a.cost < b.cost;
    });
  }
  for (const auto &item : work) {
    const auto &input = *item.input;
    auto &source = p.sources[input.key];
    bool sourceChanged = source.visible != input.visible;
    bool contentChanged = sourceChanged;
    if (source.runtime && (source.path != input.settings.source ||
                           source.snow != input.settings.snow ||
                           source.subdivision != input.settings.subdivision ||
                           !sameInstancePoses(source.instances, input.settings.instances))) {
      p.release(source);
      sourceChanged = true;
      contentChanged = true;
    }
    if (!source.runtime && input.visible) {
      auto runtime = std::make_unique<SurfaceRuntime>(
          input.settings.source, input.settings.subdivision, 0, input.settings.instances, p.textures,
          input.settings.snow.get());
      const auto count = runtime->objectCount();
      source.slot = p.allocate(count);
      runtime->setFirstSlot(source.slot);
      source.count = count;
      source.runtime = std::move(runtime);
      source.path = input.settings.source;
      source.snow = input.settings.snow;
      source.subdivision = input.settings.subdivision;
      sourceChanged = true;
      contentChanged = true;
    }
    source.visible = input.visible;
    source.instances = input.settings.instances;
    if (input.visible) {
      source.runtime->update(context, maxSbt, input.settings, view,
                             interactive, p.deferred);
      const auto s = source.runtime->statistics();
      sourceChanged |= s.version != source.nativeVersion;
      contentChanged |= s.contentRevision != source.nativeContentVersion;
      source.nativeContentVersion = s.contentRevision;
      source.nativeVersion = s.version;
      stats.objects += s.objects;
      stats.clusters += s.clusters;
      stats.triangles += s.triangles;
      stats.maxSegments = std::max(stats.maxSegments, s.maxSegments);
      stats.pending |= s.pending;
      stats.qualityLimited |= s.qualityLimited;
      stats.evaluateMs += s.evaluateMs;
      stats.selectMs += s.selectMs;
      stats.tessellateMs += s.tessellateMs;
      stats.clasMs += s.clasMs;
      stats.gasMs += s.gasMs;
      stats.iasMs += s.iasMs;
      stats.submitMs += s.submitMs;
      stats.evaluatedPoses += s.evaluatedPoses;
      stats.comparedFaces += s.comparedFaces;
      stats.changedFaces += s.changedFaces;
      stats.rebuiltClusters += s.rebuiltClusters;
      stats.poseAgeUpdates = std::max(stats.poseAgeUpdates, s.poseAgeUpdates);
      stats.publicationAgeUpdates = std::max(stats.publicationAgeUpdates, s.publicationAgeUpdates);
    }
    if (source.runtime)
      stats.bytes += source.runtime->statistics().bytes;
    if (sourceChanged) {
      source.version = ++p.version;
      changed = true;
    }
    if (contentChanged) source.contentVersion = ++p.contentVersion;
  }
  std::vector<zeno_mega_surface::Object> directory;
  // Use scene order, independent of the cost-based order of async builds.
  std::vector<zeno_mega_surface::SnowPlacement> fields;
  for (const auto &input : settings)
    if (input.visible && input.settings.snow && input.settings.snow->coatReceiver)
      p.sources.at(input.key).runtime->appendSnowFields(input.settings.placements, fields);
  p.publications.clear();
  for (const auto &[key, source] : p.sources) {
    if (source.visible && source.runtime) {
      if (directory.size() < source.slot + source.count)
        directory.resize(source.slot + source.count);
      const auto &objects = source.runtime->objects();
      std::copy(objects.begin(), objects.end(),
                directory.begin() + source.slot);
    }
    p.publications.push_back(
        {key, source.visible && source.runtime ? source.runtime->handle() : 0,
         source.version, source.runtime ? source.runtime->depth() : 0, source.contentVersion,
         source.runtime ? source.runtime->publishedInstances() : PublishedInstances{}});
    p.publications.back().instances.transformRevision=source.contentVersion;
  }
  const auto equal = [](const auto &a, const auto &b) {
    return a.clusters == b.clusters && a.vertices == b.vertices &&
           a.faces == b.faces && a.rates == b.rates && a.materials == b.materials &&
           a.clusterCount == b.clusterCount &&
           a.materialCount == b.materialCount &&
           a.sourceMaterials == b.sourceMaterials && a.opaqueShadows == b.opaqueShadows &&
           a.snowClusters == b.snowClusters;
  };
  const bool fieldsChanged = fields.size() != p.fields.size() ||
      !std::equal(fields.begin(), fields.end(), p.fields.begin(), [](const auto &a, const auto &b) {
        const auto& u=a.field.tracks;
        const auto& v=b.field.tracks;
        return u.tiles==v.tiles && u.cuts==v.cuts && u.left==v.left && u.back==v.back &&
               u.epochs==v.epochs && u.refill==v.refill && u.melt==v.melt &&
               u.scale==v.scale && u.width==v.width && u.height==v.height &&
               a.field.layer == b.field.layer && a.field.side == b.field.side &&
               a.field.left == b.field.left && a.field.back == b.field.back &&
               a.field.scale == b.field.scale &&
               std::equal(a.worldToField, a.worldToField + 12, b.worldToField);
      });
  if (fieldsChanged || directory.size() != p.directory.size() ||
      !std::equal(directory.begin(), directory.end(), p.directory.begin(),
                  equal)) {
    if (p.wasRead)
      check(cudaStreamWaitEvent(0, p.read.event, 0));
    if (p.wasAuxiliary)
      check(cudaStreamWaitEvent(0, p.auxiliary.event, 0));
    if (p.copyPending)
      check(cudaEventSynchronize(p.copied.event));
    if (fieldsChanged) {
      if (!fields.empty()) {
        const auto bytes = fields.size() * sizeof(fields.front());
        p.fieldUpload.reserve(fields.size());
        std::copy(fields.begin(), fields.end(), p.fieldUpload.data);
        p.fieldDevice.reserve(bytes, 0);
        check(cudaMemcpyAsync(ptr<void>(p.fieldDevice.p), p.fieldUpload.data, bytes,
                              cudaMemcpyHostToDevice, 0));
      }
      p.fields = std::move(fields);
      changed = true;
    }
    p.upload.reserve(directory.size());
    std::copy(directory.begin(), directory.end(), p.upload.data);
    p.device.reserve(directory.size() * sizeof(directory[0]), 0);
    if (!directory.empty())
      check(cudaMemcpyAsync(ptr<void>(p.device.p), p.upload.data,
                            directory.size() * sizeof(directory[0]),
                            cudaMemcpyHostToDevice, 0));
    p.copied.record(0);
    p.copyPending = true;
    // Use the published bank, not the next frame being prepared. Empty
    // slots in the directory have no instances in the active IAS.
    p.opaqueShadows = !directory.empty() && std::all_of(directory.begin(), directory.end(),
        [](const auto &object) { return !object.clusters || object.opaqueShadows; });
    p.directory = std::move(directory);
  }
  stats.bytes += p.fieldDevice.bytes;
  stats.version = p.version;
  stats.contentRevision = p.contentVersion;
  p.stats = stats;
  return changed;
}
void SurfaceScene::prepare(OptixDeviceContext context) {
  auto &p = *impl;
  if (!p.deferred)
    return;
  std::vector<const SceneSurface *> work;
  for (const auto &input : p.requested) {
    const auto source = p.sources.find(input.key);
    if (input.visible && source != p.sources.end() && source->second.runtime)
      work.push_back(&input);
  }
  std::stable_sort(work.begin(), work.end(), [&](const auto *a, const auto *b) {
    const auto left = p.sources.at(a->key).runtime->statistics();
    const auto right = p.sources.at(b->key).runtime->statistics();
    return uint64_t(left.triangles) + left.clusters >
           uint64_t(right.triangles) + right.clusters;
  });
  for (const auto *input : work)
    p.sources.at(input->key).runtime->prepare(
        context, p.requestedMaxSbt, input->settings, p.requestedView);
  p.stats.pending = false;
  p.stats.evaluatedPoses = p.stats.comparedFaces = p.stats.changedFaces = p.stats.rebuiltClusters = 0;
  for (const auto &[key, source] : p.sources)
    if (source.visible && source.runtime) {
      const auto s = source.runtime->statistics();
      p.stats.pending |= s.pending;
      p.stats.evaluatedPoses += s.evaluatedPoses;
      p.stats.comparedFaces += s.comparedFaces;
      p.stats.changedFaces += s.changedFaces;
      p.stats.rebuiltClusters += s.rebuiltClusters;
    }
}
void SurfaceScene::rendered(cudaStream_t stream, bool auxiliary) {
  auto &p = *impl;
  for (auto &item : p.sources)
    if (item.second.visible && item.second.runtime)
      item.second.runtime->rendered(stream, auxiliary);
  if (auxiliary) {
    p.auxiliary.record(stream);
    p.wasAuxiliary = true;
  } else {
    p.read.record(stream);
    p.wasRead = true;
  }
}
void SurfaceScene::resolveMotion(const SurfaceMotionInput& input) {
  std::array<SurfaceRuntime*, zeno_mega_surface::MaxObjects> sources;
  size_t count = 0;
  for (auto& [_, source] : impl->sources)
    if (source.visible && source.runtime)
      sources[count++] = source.runtime.get();
  SurfaceRuntime::resolveMotion(input, sources.data(), count);
}
void SurfaceScene::commitMotion() {
  for(auto& item:impl->sources)if(item.second.visible && item.second.runtime)item.second.runtime->commitMotion();
}
void SurfaceScene::clearMotion() {
  for(auto& item:impl->sources)if(item.second.runtime)item.second.runtime->clearMotion();
}
zeno_mega_surface::Launch SurfaceScene::launch() const {
  return {ptr<zeno_mega_surface::Object>(impl->device.p),
          unsigned(impl->directory.size()), unsigned(impl->opaqueShadows),
          ptr<zeno_mega_surface::SnowPlacement>(impl->fieldDevice.p), unsigned(impl->fields.size())};
}
const std::vector<SurfacePublication> &SurfaceScene::publications() const {
  return impl->publications;
}
SurfaceStats SurfaceScene::statistics() const { return impl->stats; }
} // namespace zeno::mega
