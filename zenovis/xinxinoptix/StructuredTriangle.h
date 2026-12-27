#pragma once

namespace structuredGeometry {
// OptiX structured grids alternate the diagonal on successive cells.
__forceinline__ __device__ uint3 triangle(unsigned primitive,
                                          unsigned segments) {
  if (!segments)
    return make_uint3(3 * primitive, 3 * primitive + 1, 3 * primitive + 2);
  const unsigned q = primitive / 2, x = q % segments, y = q / segments,
                 stride = segments + 1, v = y * stride + x;
  const unsigned pattern = ((x & 1) == (y & 1) ? 2u : 0u) | (primitive & 1);
  return pattern == 0   ? make_uint3(v, v + 1, v + stride)
         : pattern == 1 ? make_uint3(v + 1, v + stride + 1, v + stride)
         : pattern == 2 ? make_uint3(v, v + stride + 1, v + stride)
                        : make_uint3(v, v + 1, v + stride + 1);
}
} // namespace structuredGeometry
