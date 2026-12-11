#pragma once
#include "MegaSurfaceDevice.h"
#include "MegaSurfaceSampling.h"

namespace megaSurfaceGeometry {
using namespace zeno_mega_surface;
__forceinline__ __device__ const Object *object(unsigned &id) {
  const unsigned slot = id >> ObjectBits;
  id &= ObjectSpan - 1;
  return params.megaSurfaces.objects && slot < params.megaSurfaces.count
             ? params.megaSurfaces.objects + slot
             : nullptr;
}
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
__forceinline__ __device__ const Cluster *cluster(const Object *&o) {
  unsigned id = optixGetClusterId();
  o = object(id);
  return o && o->clusters && id < o->clusterCount ? o->clusters + id : nullptr;
}
__forceinline__ __device__ void normals(float3 &a, float3 &b, float3 &c) {
  const Object *o;
  const auto *cl = cluster(o);
  if (!cl) {
    a = b = c = make_float3(0, 1, 0);
    return;
  }
  const auto indices = triangle(optixGetPrimitiveIndex(), cl->segments);
  a = o->vertices[cl->vertexOffset + indices.x].normal;
  b = o->vertices[cl->vertexOffset + indices.y].normal;
  c = o->vertices[cl->vertexOffset + indices.z].normal;
}
__forceinline__ __device__ void attributes(MatInput &attrs, float2 *uv) {
  const Object *o;
  const auto *c = cluster(o);
  if (!c)
    return;
  const auto indices = triangle(optixGetPrimitiveIndex(), c->segments);
  const auto a = o->vertices[c->vertexOffset + indices.x],
             b = o->vertices[c->vertexOffset + indices.y],
             d = o->vertices[c->vertexOffset + indices.z];
  const auto bary = optixGetTriangleBarycentrics();
  const auto n =
      (1 - bary.x - bary.y) * a.normal + bary.x * b.normal + bary.y * d.normal;
  attrs.N = normalize(transformNormal(n, attrs.worldToObject));
  uv[0] = vertexUV(*o, *c, indices.x);
  uv[1] = vertexUV(*o, *c, indices.y);
  uv[2] = vertexUV(*o, *c, indices.z);
  const auto e1 = attrs.vertices[1] - attrs.vertices[0],
             e2 = attrs.vertices[2] - attrs.vertices[0];
  const auto t1 = uv[1] - uv[0], t2 = uv[2] - uv[0];
  const float determinant = t1.x * t2.y - t1.y * t2.x;
  attrs.T =
      fabsf(determinant) > 1.e-12f
          ? normalize(transformVector((t2.y * e1 - t1.y * e2) / determinant,
                                      attrs.objectToWorld))
          : make_float3(0);
  attrs.B = cross(attrs.T, attrs.N);
  attrs.proceduralTriangle = true;
  attrs.triangleUVs = uv;
  attrs.vertex_idx = make_uint3(0, 1, 2);
}
__forceinline__ __device__ bool sourceMaterial() {
  const Object *o;
  return cluster(o) && o->sourceMaterials && o->materials;
}
__device__ inline void motionHit(SurfaceMotionHit& hit,float3 point,unsigned transform) {
  unsigned id=optixGetClusterId();hit.object=id>>ObjectBits;
  const Object* o;const auto* c=cluster(o);
  if(!c){hit.object=SurfaceMotionInvalid;return;}
  hit.point=point;hit.transform=transform;hit.instance=dlssOriginalInstanceId(params.dlss.instances,params.dlss.instanceCount,optixGetGASTraversableHandle(),optixGetInstanceId());
  const auto bary=optixGetTriangleBarycentrics();
  if(!c->segments){hit.face=(c->face+optixGetPrimitiveIndex())|SurfaceMotionRaw;hit.uv=bary;return;}
  hit.face=c->face;const auto indices=triangle(optixGetPrimitiveIndex(),c->segments);
  hit.uv=(1-bary.x-bary.y)*vertexDomain(*o,*c,indices.x)+
      bary.x*vertexDomain(*o,*c,indices.y)+bary.y*vertexDomain(*o,*c,indices.z);
}
__forceinline__ __device__ MatOutput evaluate(const MatInput &attrs,
                                              float footprint,bool* textureMissing=nullptr) {
  const Object *o;
  const auto *c = cluster(o);
  const auto face = c->face + (c->segments ? 0 : optixGetPrimitiveIndex());
  const auto &m = o->materials[o->faces[face].material];
  const auto *t = attrs.triangleUVs;
  const auto bary = optixGetTriangleBarycentrics();
  const auto uv = (1 - bary.x - bary.y) * t[0] + bary.x * t[1] + bary.y * t[2];
  const auto p1 = transformVector(attrs.vertices[1] - attrs.vertices[0],
                                  attrs.objectToWorld),
             p2 = transformVector(attrs.vertices[2] - attrs.vertices[0],
                                  attrs.objectToWorld);
  const auto n = cross(p1, p2);
  const float area = length(n);
  float2 dx{}, dy{};
  if (area > 1.e-15f) {
    const auto normal = n / area, a = cross(p2, normal) / area,
               b = cross(normal, p1) / area;
    dx.x = footprint * length((t[1].x - t[0].x) * a + (t[2].x - t[0].x) * b);
    dy.y = footprint * length((t[1].y - t[0].y) * a + (t[2].y - t[0].y) * b);
  }
  auto sample = [&](const Texture &texture,zeno_cluster_device::TextureSlot slot) {
    auto coordinate=uv;
    const bool flip=(m.flags&FlipV)&&!(texture.flags&NativeDDSCoordinates);
    const auto tile=textureTile(texture,coordinate,flip);
    if(tile.demandId<0)return sampleTexture(texture,uv,dx,dy,flip);
    clusterMaterial::Surface surface{};surface.uv=coordinate;surface.textureMissing=textureMissing;
    surface.dx=make_float2(dx.x*tile.scale.x,dx.y*tile.scale.y*(flip?-1.f:1.f));
    surface.dy=make_float2(dy.x*tile.scale.x,dy.y*tile.scale.y*(flip?-1.f:1.f));
    zeno_cluster_device::TextureBinding binding;binding.id=tile.demandId;binding.width=tile.width;binding.height=tile.height;
    return clusterMaterial::sample(surface,binding,slot);
  };
  const auto base = sample(m.colorMap,zeno_cluster_device::BaseColor);
  MatOutput out{};
  out.basecolor = vec3(baseColor(m, base));
  out.emission = vec3(m.emission);
  const bool wavefront = (m.flags & WavefrontMaps) != 0;
  const float roughnessFactor =
      wavefront && hasTexture(m.roughnessMap) ? 1.f : m.roughness;
  const float metallicFactor =
      wavefront && hasTexture(m.metallicMap) ? 1.f : m.metallic;
  out.roughness =
      fminf(fmaxf(roughnessFactor * ((m.flags & 2u) ? sample(m.roughnessMap,zeno_cluster_device::MetallicRoughness).y
                                                    : sample(m.roughnessMap,zeno_cluster_device::MetallicRoughness).x),
                  0.f),
            1.f);
  out.metallic =
      fminf(fmaxf(metallicFactor * ((m.flags & 2u) ? sample(m.metallicMap,zeno_cluster_device::MetallicRoughness).z
                                                   : sample(m.metallicMap,zeno_cluster_device::MetallicRoughness).x),
                  0.f),
            1.f);
  out.ior = m.ior;
  out.F0 = pbrt::Sqr((m.ior - 1) / (m.ior + 1));
  out.specular = 1.f;
  out.importedFresnel = true;
  out.clearcoatIOR = 1.5f;
  out.specTrans = m.transmission;
  out.thin = m.transmission > 0.f ? 1.f : 0.f;
  out.transDistance = out.transTintDepth = 1.f;
  out.opacity =
      1 - fminf(fmaxf(m.opacity * (wavefront ? 1.f : base.w), 0.f), 1.f);
  out.nrm = attrs.N;
  out.doubleSide = 1;
  out.smoothness = 1;
  out.metalColor = out.transColor = out.transTint = vec3(1);
  out.reflectance = attrs.reflectance;
  if (hasTexture(m.normalMap)) {
    const auto map = 2.f * make_float3(sample(m.normalMap,zeno_cluster_device::Normal)) - 1.f;
    auto T = static_cast<float3>(attrs.T), N = static_cast<float3>(attrs.N);
    T = T - dot(T, N) * N;
    if (dot(T, T) > 1.e-12f) {
      T = normalize(T);
      const auto B = normalize(cross(N, T));
      out.nrm = normalize(map.x * T + map.y * B + map.z * N);
    }
  }
  return out;
}
__forceinline__ __device__ float3 debug(unsigned mode) {
  const Object *o;
  const auto *c = cluster(o);
  if (!c)
    return make_float3(1, 0, 1);
  if (mode == zeno_cluster_device::Clusters) {
    unsigned h = optixGetClusterId() * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return make_float3(.15f + .85f * (h & 255u) / 255.f,
                       .15f + .85f * ((h >> 8) & 255u) / 255.f,
                       .15f + .85f * ((h >> 16) & 255u) / 255.f);
  }
  if (mode == zeno_cluster_device::Lod) {
    const float level = log2f(float(c->rate)) / log2f(float(MaxSegmentRate));
    return make_float3(level, 1.f - level, .25f);
  }
  float3 vertices[3];
  optixGetTriangleVertexData(vertices);
  const auto ng = normalize(optixTransformNormalFromObjectToWorldSpace(
      cross(vertices[1] - vertices[0], vertices[2] - vertices[0])));
  float3 a, b, d;
  normals(a, b, d);
  const auto uv = optixGetTriangleBarycentrics();
  const auto ns = normalize(optixTransformNormalFromObjectToWorldSpace(
      (1 - uv.x - uv.y) * a + uv.x * b + uv.y * d));
  if (mode == zeno_cluster_device::GeometricNormal)
    return .5f + .5f * ng;
  if (mode == zeno_cluster_device::ShadingNormal)
    return .5f + .5f * ns;
  if (mode == zeno_cluster_device::GeometricFacing)
    return dot(ng, optixGetWorldRayDirection()) < 0
               ? make_float3(.05f, 1, .05f)
               : make_float3(1, .05f, .05f);
  if (mode == zeno_cluster_device::NormalAgreement) {
    const float d = dot(ng, ns);
    return d >= 0 ? make_float3(1 - d, 1, 0) : make_float3(1, 1 + d, 0);
  }
  return make_float3(1);
}
} // namespace megaSurfaceGeometry
