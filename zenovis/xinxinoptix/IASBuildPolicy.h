#pragma once
#include <optix_types.h>

namespace xinxinoptix {
// Allocation capabilities are independent of construction-quality preference.
struct IASBuildPolicy {
    bool updateable=true,preferFastBuild=false,compact=false;
    unsigned flags() const {
        return (updateable?OPTIX_BUILD_FLAG_ALLOW_UPDATE:0u) |
            (compact?OPTIX_BUILD_FLAG_ALLOW_COMPACTION:0u) |
            (preferFastBuild?OPTIX_BUILD_FLAG_PREFER_FAST_BUILD:OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);
    }
};
inline IASBuildPolicy sceneIASPolicy(bool isStatic,bool streamed,unsigned previousFlags,bool hasInstances) {
    const bool updateable=!isStatic || streamed || hasInstances || (previousFlags&OPTIX_BUILD_FLAG_ALLOW_UPDATE);
    return {updateable,false,!updateable};
}
}
