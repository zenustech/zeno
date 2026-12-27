#pragma once

#include <zeno/core/IObject.h>
#include <zeno/utils/vec.h>
#include <tinygltf/json.hpp>
#include <string>

namespace zeno {

// Authoring objects stay on the graph side. The optional RTXMG project
// supplies terrain and source implementations. Only MakeWaterSurface
// publishes a primitive, using the renderer's existing resource schema.
struct WaterSpectrumObject : IObjectClone<WaterSpectrumObject> {
    std::string spectrum="Phillips";
    vec2f windDirection=vec2f(1,0);
    float windSpeed=3.f;
    float windSpread=0.f;
    float amplitude=0.008f;
    float significantHeight=1.f;
    float peakPeriod=0.f;
    float windFetch=0.f;
    float windDuration=0.f;
    float peakEnhancement=3.3f;
    float swellHeight=0.f;
    vec2f swellDirection=vec2f(1,0);
    float swellEnhancement=0.f;
    float swellPeriod=10.f;
    float swellSpread=10.f;
    float choppiness=0.f;
    float foamThreshold=0.24f;
    float crestDepth=0.f;
    float foamLifetime=0.f;
    vec2f current=vec2f(0,0);
    float salinity=35.f;
    float foamPersistence=1.f;
    float bubbleLifetime=1.f;
    float wakeChop=0.f;
    float bubbleFeedback=1.f;
    float bubbleScattering=1.f;
    float splashScale=1.f;
    bool localFlip=false;
    float period=12.f;
    int resolution=256;
    int cascades=1;
    int seed=42;
    void write(nlohmann::json& settings) const;
};

struct WaterTerrainObject : IObject {
    virtual void bind(nlohmann::json& surface) const = 0;
};

struct WaterSourceObject : IObject {
    std::string id;
    // All interactions see the same incident water, independent of list order.
    virtual nlohmann::json evaluate(const nlohmann::json& incident) const = 0;
    static constexpr size_t capacity = 8;
};

} // namespace zeno
