#pragma once
#include <vector_types.h>

struct CameraInfo
{
    // Distances in meters; geometry is rebased relative to eye before tracing.
    float3 eye, right, front, up;
    float horizontal_shift, vertical_shift, pitch, yaw;
    float focal_length, aperture, focal_distance, width, height;
};

// Unjittered perspective projection, with the viewport's bottom-up pixel axes.
// The supported DLSS camera has no lens tilt or depth of field.
#ifdef __CUDACC__
#define ZENO_CAMERA_HD __host__ __device__
#else
#define ZENO_CAMERA_HD
#endif
ZENO_CAMERA_HD inline float2 dlssProject(const CameraInfo &c, float3 p, unsigned w, unsigned h)
{
    const float z = p.x * c.front.x + p.y * c.front.y + p.z * c.front.z;
    if (!(z > 1.e-6f))
        return {0.f, 0.f};
    const float x = p.x * c.right.x + p.y * c.right.y + p.z * c.right.z;
    const float y = p.x * c.up.x + p.y * c.up.y + p.z * c.up.z;
    return {(c.focal_length * x / (c.width * z) + .5f - c.horizontal_shift) * w,
            (c.focal_length * y / (c.height * z) + .5f - c.vertical_shift) * h};
}
ZENO_CAMERA_HD inline float2 dlssMotion(const CameraInfo &current, const CameraInfo &previous, float3 p,
                                        unsigned w, unsigned h, bool background)
{
    const auto cur = dlssProject(current, p, w, h);
    if (!background)
    {
        p.x += current.eye.x - previous.eye.x;
        p.y += current.eye.y - previous.eye.y;
        p.z += current.eye.z - previous.eye.z;
    }
    const auto prev = dlssProject(previous, p, w, h);
    return {prev.x - cur.x, prev.y - cur.y};
}
// Both points are relative to their own frame's camera origin. NGX consumes
// current-to-previous motion in unjittered pixels with a top-left origin.
ZENO_CAMERA_HD inline float2 dlssReproject(const CameraInfo &current, const CameraInfo &previous,
                                          float3 currentPoint, float3 previousPoint, unsigned w, unsigned h)
{
    const float previousDepth = previousPoint.x*previous.front.x + previousPoint.y*previous.front.y + previousPoint.z*previous.front.z;
    if (!(previousDepth > 1.e-6f)) return {1.e9f, 1.e9f};
    const auto cur = dlssProject(current, currentPoint, w, h);
    const auto prev = dlssProject(previous, previousPoint, w, h);
    return {prev.x - cur.x, cur.y - prev.y};
}
ZENO_CAMERA_HD inline float3 dlssMirrorPoint(float3 point,float3 origin,float3 normal)
{
    const float d=2.f*((point.x-origin.x)*normal.x+(point.y-origin.y)*normal.y+(point.z-origin.z)*normal.z);
    return {point.x-d*normal.x,point.y-d*normal.y,point.z-d*normal.z};
}

ZENO_CAMERA_HD inline float2 dlssReflectionMotion(const CameraInfo& current,const CameraInfo& previous,
    float3 point,float3 previousPoint,float3 reflector,float3 previousReflector,
    float3 normal,float3 previousNormal,unsigned w,unsigned h)
{
    return dlssReproject(current,previous,dlssMirrorPoint(point,reflector,normal),
        dlssMirrorPoint(previousPoint,previousReflector,previousNormal),w,h);
}
#undef ZENO_CAMERA_HD
