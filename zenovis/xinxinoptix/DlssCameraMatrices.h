#pragma once
#include "RenderCamera.h"

namespace xinxinoptix
{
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
