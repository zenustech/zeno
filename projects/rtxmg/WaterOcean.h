#pragma once
#include "WaterSurface.h"
#include "ScenePlacements.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace zeno::water {
inline bool sameDomain(const zeno_water_device::OceanDomain& a, const zeno_water_device::OceanDomain& b) {
    return a.x==b.x && a.z==b.z && a.width==b.width && a.fadeEnd==b.fadeEnd && a.radius==b.radius;
}

// All placements of a surface share one GAS. Enclose their local cameras
// together, leaving the authored center (wave phase and UV origin) untouched.
inline zeno_water_device::OceanDomain oceanDomain(const Settings& s, const View& view) {
    if (!s.infinite) return {};
    double lowX=INFINITY, lowZ=INFINITY, highX=-INFINITY, highZ=-INFINITY;
    double horizon=65536., detail=std::max(64., 4.*s.period);
    auto include = [&](const mega::Affine& placement) {
        const auto world=mega::compose(placement,s.objectToGeometry);
        const auto inverse=mega::inverse(world);
        const auto eye=mega::point(inverse,view.eye);
        lowX=std::min(lowX,double(eye[0])); highX=std::max(highX,double(eye[0]));
        lowZ=std::min(lowZ,double(eye[2])); highZ=std::max(highZ,double(eye[2]));
        // Bound local vertical displacement relative to world-space distance,
        // including nonuniform scale and the magnification at the frame corners.
        const auto rowLength=[&](int i) {
            return std::hypot(double(inverse[i]),double(inverse[i+1]),double(inverse[i+2]));
        };
        const double scale=std::hypot(double(world[1]),double(world[5]),double(world[9])) *
                           std::max(rowLength(0),rowLength(8));
        const double pixels=scale*view.projection*(1.+double(view.tanX)*view.tanX+double(view.tanY)*view.tanY);
        // The outer edge is within 1/8 pixel of the flat horizon. Once the
        // waves project below a pixel, transition to flat geometry with the
        // same material and wave normals, including behind the camera.
        const float rms=s.extentScale();
        horizon=std::max(horizon,8.*pixels*(std::abs(double(eye[1])-s.center[1])+8.*rms));
        detail=std::max(detail,8.*pixels*rms);
    };
    if (s.instanceTransforms.empty()) include(s.poolToWorld);
    else for (const auto& m:s.instanceTransforms) include(m);
    const auto snap=[](double a) { return float(16.*std::round(a/16.)); };
    const float x=snap((lowX+highX)*.5), z=snap((lowZ+highZ)*.5);
    const double margin=8.+.5*std::max(highX-lowX,highZ-lowZ);
    const auto roundUp=[](double r) { return float(std::exp2(std::ceil(std::log2(r)))); };
    const float fadeEnd=roundUp(detail+2.*margin);
    const float width=s.planetRadius>0.f?2.f*s.planetRadius:2.f*roundUp(std::max(horizon+margin,2.*fadeEnd));
    if (!std::isfinite(width) || !std::isfinite(x) || !std::isfinite(z))
        throw std::runtime_error("Unrepresentable ocean domain");
    return {x,z,width,fadeEnd,s.planetRadius};
}
} // namespace zeno::water
