#pragma once
#include <vector_types.h>

// Half-precision guide storage shared by OptiX and RR. Keep transport,
// reprojection, depth and HDR radiance in float32.
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define ZENO_GUIDE_HD __host__ __device__
#else
#include <half.h>
#include <cmath>
#define ZENO_GUIDE_HD
#endif
ZENO_GUIDE_HD inline unsigned short denoiserHalf(float value)
{
#ifdef __CUDACC__
    return __half_as_ushort(__float2half_rn(value));
#else
    return Imath::half(value).bits();
#endif
}
ZENO_GUIDE_HD inline float denoiserFloat(unsigned short value)
{
#ifdef __CUDACC__
    return __half2float(__ushort_as_half(value));
#else
    Imath::half v;
    v.setBits(value);
    return float(v);
#endif
}
ZENO_GUIDE_HD inline ushort3 denoiserPack3(float3 v)
{
    return {denoiserHalf(v.x), denoiserHalf(v.y), denoiserHalf(v.z)};
}
ZENO_GUIDE_HD inline float3 denoiserUnpack3(ushort3 v)
{
    return {denoiserFloat(v.x), denoiserFloat(v.y), denoiserFloat(v.z)};
}
ZENO_GUIDE_HD inline ushort4 denoiserPack4(float3 v, float w)
{
    return {denoiserHalf(v.x), denoiserHalf(v.y), denoiserHalf(v.z), denoiserHalf(w)};
}
ZENO_GUIDE_HD inline float4 denoiserUnpack4(ushort4 v)
{
    return {denoiserFloat(v.x), denoiserFloat(v.y), denoiserFloat(v.z), denoiserFloat(v.w)};
}
ZENO_GUIDE_HD inline ushort2 denoiserPackMotion(float2 v)
{
    // FP16 finite sentinels still lie outside any supported viewport.
    return {denoiserHalf(fminf(fmaxf(v.x,-65504.f),65504.f)),
            denoiserHalf(fminf(fmaxf(v.y,-65504.f),65504.f))};
}
ZENO_GUIDE_HD inline float2 denoiserUnpackMotion(ushort2 v)
{
    return {denoiserFloat(v.x),denoiserFloat(v.y)};
}
#undef ZENO_GUIDE_HD
