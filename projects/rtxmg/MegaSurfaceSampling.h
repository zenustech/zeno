#pragma once
#include "MegaSurfaceDevice.h"
namespace zeno_mega_surface {
__host__ __device__ inline float2 edgeUV(unsigned edge, float t) {
  return edge == 0   ? make_float2(t, 0)
         : edge == 1 ? make_float2(1, t)
         : edge == 2 ? make_float2(1 - t, 1)
                     : make_float2(0, 1 - t);
}
__host__ __device__ inline float2 authoredUV(const Face &f, float2 uv) {
  const float a = (1 - uv.x) * (1 - uv.y), b = uv.x * (1 - uv.y),
              c = uv.x * uv.y, d = (1 - uv.x) * uv.y;
  return make_float2(a * f.uv[0].x + b * f.uv[1].x + c * f.uv[2].x + d * f.uv[3].x,
                    a * f.uv[0].y + b * f.uv[1].y + c * f.uv[2].y + d * f.uv[3].y);
}
__host__ __device__ inline EdgeSegment boundary(const Face &face, unsigned edge,
                                               float t) {
  const auto *segments = face.edges + edge * 2;
  return face.edgeCounts[edge] > 1 && t > segments[0].end ? segments[1]
                                                        : segments[0];
}
__host__ __device__ inline float2 snappedUV(const Face &f, const unsigned *rates,
                                           unsigned x, unsigned y,
                                           unsigned rate) {
  float2 uv = make_float2(float(x) / rate, float(y) / rate);
  const int edge = y == 0 ? 0 : x == rate ? 1 : y == rate ? 2 : x == 0 ? 3 : -1;
  if (edge >= 0) {
    float t = edge == 0   ? uv.x
              : edge == 1 ? uv.y
              : edge == 2 ? 1 - uv.x
                          : 1 - uv.y;
    const auto segment = boundary(f, unsigned(edge), t);
    if (segment.neighbor >= 0) {
      const auto neighbor = rates[segment.neighbor] & 0x7fffffffu;
      const float length = segment.end - segment.begin;
      const float shared =
          fmaxf(1.f, fminf(float(rate) * length,
                           float(neighbor) * fabsf(segment.neighborEnd -
                                                   segment.neighborBegin)));
      t = segment.begin +
          roundf((t - segment.begin) / length * shared) / shared * length;
      uv = edgeUV(unsigned(edge), t);
    }
  }
  return uv;
}
__host__ __device__ inline float2 vertexDomain(const Object &object,
                                          const Cluster &cluster,
                                          unsigned vertex) {
  // LOD grids differ between poses. Keep the authored face mapping shared and
  // reconstruct the same snapped vertex UVs that generated each pose's grid.
  const unsigned stride = cluster.segments + 1, side = (cluster.rate + 7) / 8;
  const unsigned x = (cluster.tile % side) * 8 + vertex % stride,
                 y = (cluster.tile / side) * 8 + vertex / stride;
  const auto &face = object.faces[cluster.face];
  return snappedUV(face, object.rates, x, y, cluster.rate);
}
__host__ __device__ inline float2 vertexUV(const Object &object,const Cluster &cluster,unsigned vertex) {
  if(!cluster.segments)return object.faces[cluster.face+vertex/3].uv[vertex%3];
  return authoredUV(object.faces[cluster.face],vertexDomain(object,cluster,vertex));
}
__host__ __device__ inline bool hasTexture(const Texture &texture) {
  return texture.tile.texture || texture.tile.demandId >= 0 || texture.udim;
}
// Match megaSurfaceGeometry::evaluate. MTL diffuse alpha blends color over
// Kd. Other formats can use the sampled alpha for coverage, including UDIMs.
inline bool castsOpaqueShadow(const Material &material) {
  return material.opacity == 1.f && material.transmission == 0.f &&
         ((material.flags & WavefrontMaps) || !hasTexture(material.colorMap));
}
__device__ inline TextureTile textureTile(const Texture &texture, float2 &uv,
                                          bool flipV) {
  flipV = flipV && !(texture.flags & NativeDDSCoordinates);
  auto tile = texture.tile;
  if (texture.udim) {
    const int x = int(floorf(uv.x)), y = int(floorf(uv.y)), index = x + 10 * y;
    if (x < 0 || x >= 10 || y < 0 || index < 0 ||
        unsigned(index) >= texture.tileCount)
      return {};
    tile = texture.udim[index];
  }
  uv.x -= floorf(uv.x);
  uv.y -= floorf(uv.y);
  if (flipV)
    uv.y = 1 - uv.y;
  uv.x *= tile.scale.x;
  uv.y *= tile.scale.y;
  return tile;
}
__device__ inline float4 sampleTexture(const Texture &texture, float2 uv,
                                       float2 dx, float2 dy, bool flipV) {
  flipV = flipV && !(texture.flags & NativeDDSCoordinates);
  const auto tile = textureTile(texture, uv, flipV);
  if (!tile.texture)
    return make_float4(1.f, 1.f, 1.f, 1.f);
  dx.x *= tile.scale.x;
  dy.x *= tile.scale.x;
  dx.y *= tile.scale.y * (flipV ? -1.f : 1.f);
  dy.y *= tile.scale.y * (flipV ? -1.f : 1.f);
  return tex2DGrad<float4>(tile.texture, uv.x, uv.y, dx, dy);
}
__device__ inline float3 baseColor(const Material &material, float4 texel) {
  if ((material.flags & WavefrontMaps) && hasTexture(material.colorMap)) {
    // MTL diffuse alpha blends the map over Kd; it is not cutout opacity.
    const float alpha = fminf(fmaxf(texel.w, 0.f), 1.f);
    return {(1 - alpha) * material.color.x + alpha * texel.x,
            (1 - alpha) * material.color.y + alpha * texel.y,
            (1 - alpha) * material.color.z + alpha * texel.z};
  }
  return {material.color.x * texel.x, material.color.y * texel.y,
          material.color.z * texel.z};
}
__device__ inline float displacement(const Material &material, float2 uv) {
  const auto tile =
      textureTile(material.displacementMap, uv, (material.flags & 1u) != 0);
  return tile.texture ? tex2DLod<float4>(tile.texture, uv.x, uv.y, 0.f).x *
                                material.displacementScale +
                            material.displacementBias
                      : 0.f;
}
__device__ inline float3 displacementNormal(const Material &material,
                                            const Face &face, float2 uv,
                                            float3 normal, float3 du, float3 dv,
                                            float height) {
  auto textureUV = authoredUV(face, uv);
  if (!material.displacementScale ||
      !textureTile(material.displacementMap, textureUV,
                   (material.flags & FlipV) != 0).texture)
    return normal;
  // Finite height derivatives follow optix-subd's displaced limit frame.
  // Use the base normal for displacement itself; only shading gains the slope.
  constexpr float delta = .01f;
  const float hu =
      (displacement(material, authoredUV(face, uv + make_float2(delta, 0))) -
       height) / delta;
  const float hv =
      (displacement(material, authoredUV(face, uv + make_float2(0, delta))) -
       height) / delta;
  const auto u = cross(dv, normal), v = cross(normal, du);
  const float determinant = dot(du, u);
  if (fabsf(determinant) < 1.e-20f)
    return normal;
  // This also preserves authored smooth normals on linear input meshes when
  // the height is constant, rather than replacing them with face normals.
  const auto n = normal - (hu * u + hv * v) / determinant;
  const float lengthSquared = dot(n, n);
  return isfinite(lengthSquared) && lengthSquared > 1.e-20f
             ? n * rsqrtf(lengthSquared)
             : normal;
}
} // namespace zeno_mega_surface
