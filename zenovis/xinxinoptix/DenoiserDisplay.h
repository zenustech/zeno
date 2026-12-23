#pragma once
#include <cuda.h>
#include <vector_types.h>
namespace xinxinoptix
{
class DenoiserDisplay
{
    CUmodule module = nullptr;
    CUfunction displayKernel = nullptr, unpackKernel = nullptr, normalKernel = nullptr;
    void init();

  public:
    ~DenoiserDisplay();
    void display(const float3 *color, uchar4 *pixels, unsigned w, unsigned h, float exposure, bool aces,
                 unsigned frameTime, unsigned sourceScale = 1, const unsigned long long *rain = nullptr,
                 unsigned rainWidth = 0, unsigned rainHeight = 0);
    void unpack(unsigned long long surface, float3 *color, unsigned w, unsigned h);
    void uploadNormals(const ushort4 *normal, unsigned long long surface, unsigned w, unsigned h);
};
} // namespace xinxinoptix
