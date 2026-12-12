#pragma once

#include <zeno/types/PrimitiveObject.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>
#include <functional>

namespace zenovis {

// Measure the final renderer input, rather than caching area on an upstream
// node whose mesh may subsequently be transformed or edited.
inline double meshLightArea(const zeno::PrimitiveObject& mesh) {
    const size_t count = mesh.tris.size();
    const auto sum = [&](const tbb::blocked_range<size_t>& range, double area) {
        for (size_t i = range.begin(); i != range.end(); ++i) {
            const auto& tri = mesh.tris[i];
            const auto a = mesh.verts[tri[1]] - mesh.verts[tri[0]];
            const auto b = mesh.verts[tri[2]] - mesh.verts[tri[0]];
            area += 0.5 * zeno::length(zeno::cross(a, b));
        }
        return area;
    };
    if (count < 16384) return sum(tbb::blocked_range<size_t>(0, count), 0.0);
    return tbb::parallel_deterministic_reduce(
        tbb::blocked_range<size_t>(0, count, 4096), 0.0, sum, std::plus<double>());
}

} // namespace zenovis
