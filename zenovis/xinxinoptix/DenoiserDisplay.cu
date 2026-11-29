#include "DisplayColor.h"
#include "OSD.h"
#include "zxxglslvec.h"
#include <cuda/helpers.h>
#include <cuda/random.h>
#include <sutil/vec_math.h>

extern "C" __global__ void denoiserDisplay(const float3 *color, uchar4 *pixels, unsigned w, unsigned h,
                                           float exposure, int aces, unsigned frameTime, unsigned sourceScale)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const unsigned i = y * w + x;
    // OptiX's optional 2x output is sampled back to viewport resolution.
    float3 c = color[(y * sourceScale) * (w * sourceScale) + x * sourceScale] * exposure;
    if (aces)
        c = ACESFitted(c);
    const float2 uv = {x + .5f, y + .5f};
    pixels[i] = makeSRGB(c, 2.2f, InterleavedGradientNoise(uv) - .5f);
    if (frameTime > 0)
        drawOSD((uchar3 *)&pixels[i], frameTime, uv, 20);
}
extern "C" __global__ void dlssUnpack(cudaSurfaceObject_t image, float3 *output, unsigned w, unsigned h)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    // NGX images are top-down; the viewport display buffer is bottom-up.
    const float4 c = surf2Dread<float4>(image, x * sizeof(float4), h - 1 - y);
    output[y * w + x] = make_float3(c.x, c.y, c.z);
}

extern "C" __global__ void dlssUploadNormals(const ushort4 *normal, cudaSurfaceObject_t image, unsigned w, unsigned h)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    // Both denoisers share bottom-up xyz normals; RR consumes top-down xyz
    // normals with perceptual roughness packed in w. No second staging image.
    surf2Dwrite(normal[(h - 1 - y) * w + x], image, x * sizeof(ushort4), y);
}
