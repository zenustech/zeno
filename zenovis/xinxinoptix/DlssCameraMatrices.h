#pragma once
#include "RenderCamera.h"
#include <cmath>

namespace xinxinoptix
{
// dlssReproject uses both focal lengths. Keep history for a smooth zoom,
// but treat a jump of more than 1% of the frame at a sensor edge as a cut.
// Check both directions so reversing playback gives the same decision.
inline bool dlssProjectionCut(const CameraInfo &c, const CameraInfo &p)
{
    if (c.width != p.width || c.height != p.height ||
        c.horizontal_shift != p.horizontal_shift || c.vertical_shift != p.vertical_shift)
        return true;
    const float f = c.focal_length, prev = p.focal_length;
    if (!(f > 0.f && prev > 0.f) || !std::isfinite(f) || !std::isfinite(prev))
        return true;
    const float extent = .5f + std::fmax(std::abs(c.horizontal_shift), std::abs(c.vertical_shift));
    return std::abs(f - prev) * extent > .01f * std::fmin(f, prev);
}

struct DlssCameraMatrices
{
    float worldToView[16];
    float viewToClip[16];
};

// NGX uses row vectors (p * M) as well as row-major storage. Translation belongs
// in the last row. Clip Y follows the top-down NGX input images, matching the
// primary motion vectors. Matrices built for M * p corrupt specular motion.
// https://github.com/nvpro-samples/vk_denoise_dlssrr#matrices
inline DlssCameraMatrices dlssCameraMatrices(const CameraInfo &c)
{
    const float rightEye = c.right.x*c.eye.x + c.right.y*c.eye.y + c.right.z*c.eye.z;
    const float upEye = c.up.x*c.eye.x + c.up.y*c.eye.y + c.up.z*c.eye.z;
    const float frontEye = c.front.x*c.eye.x + c.front.y*c.eye.y + c.front.z*c.eye.z;
    constexpr float nearPlane = .01f, farPlane = 1.e8f;
    return {{c.right.x, c.up.x, -c.front.x, 0,
             c.right.y, c.up.y, -c.front.y, 0,
             c.right.z, c.up.z, -c.front.z, 0,
             -rightEye, -upEye, frontEye, 1},
            {2*c.focal_length/c.width, 0, 0, 0,
             0, -2*c.focal_length/c.height, 0, 0,
             2*c.horizontal_shift, -2*c.vertical_shift, -farPlane/(farPlane-nearPlane), -1,
             0, 0, -farPlane*nearPlane/(farPlane-nearPlane), 0}};
}
} // namespace xinxinoptix
