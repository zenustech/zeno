#pragma once

#include "LightBounds.h"
#include "optixPathTracer.h"

#ifndef __CUDACC_RTC__ 

#include <cassert>
#include <cstdint>
#include <string>
#include <vector>
#include <tuple>

#include <map>
#include <tuple>
#include <optional>
#include <sutil/Exception.h>

#endif

namespace pbrt {

struct SelectedLight {
    uint32_t lightIdx;
    float prob = 0.0f; // Marginal light PMF, as returned by PMF().
    float u = 0.0f; // Residual uniform sample after light and side selection.
    float sidePMF = 1.0f; // +q(front), -q(back), or +1 for an unsplit light.

    void sampleVolumeSide(float front, float back) {
        // Mix in 10% fair roulette so packed bounds leave each side at least 5%.
        const float q = front + back > 0 ? front / (front + back) : 0.5f;
        const float frontPMF = 0.05f + 0.90f * q;
        const bool useFront = u < frontPMF;
        sidePMF = useFront ? frontPMF : -(1.0f - frontPMF);
        u = LightSelection::unitSample((u - (useFront ? 0.0f : frontPMF)) / fabsf(sidePMF));
    }
};

static_assert(sizeof(SelectedLight) == 16, "Selected-light storage changed");

// OctahedralVector Definition
struct OctahedralVector {
  public:
    // OctahedralVector Public Methods
    OctahedralVector() = default;

    OctahedralVector(Vector3f vvv) {

        auto& v = reinterpret_cast<float3&>(vvv);

        const float length = fabsf(v.x) + fabsf(v.y) + fabsf(v.z);
        v.x /= length; v.y /= length; v.z /= length;
        if (v.z >= 0) {
            x = Encode(v.x);
            y = Encode(v.y);
        } else {
            // Encode octahedral vector with $z < 0$
            x = Encode((1 - fabsf(v.y)) * Sign(v.x));
            y = Encode((1 - fabsf(v.x)) * Sign(v.y));
        }
    }

    explicit operator Vector3f() const {
        float3 v;
        v.x = -1 + 2 * (x / 65535.f);
        v.y = -1 + 2 * (y / 65535.f);
        v.z = 1 - (fabsf(v.x) + fabsf(v.y));
        // Reparameterize directions in the $z<0$ portion of the octahedron
        if (v.z < 0) {
            float xo = v.x;
            v.x = (1 - fabsf(v.y)) * Sign(xo);
            v.y = (1 - fabsf(xo)) * Sign(v.y);
        }

        return NormalizeLightBound(reinterpret_cast<Vector3f&>(v));
    }

  private:
    // OctahedralVector Private Methods
    static float Sign(float v) { return copysignf(1.f, v); }

    static uint16_t Encode(float f) {
        return roundf(clamp((f + 1) / 2.0f, 0.0f, 1.0f) * 65535.f);
    }

    // OctahedralVector Private Members
    uint16_t x, y;
};

// CompactLightBounds Definition
struct CompactLightBounds {
  public:
    // CompactLightBounds Public Methods
    CompactLightBounds() = default;

    CompactLightBounds(const LightBounds &lb, const Bounds3f &allb) : w(NormalizeLightBound(lb.w)), phi(lb.phi)
    {
        this->meta = {
            QuantizeCos(lb.cosTheta_o),
            QuantizeCos(lb.cosTheta_e),
            lb.doubleSided,
            lb.isLeaf
        };
        // Quantize bounding box into _qb_
        for (int c = 0; c < 3; ++c) {
            qb[0][c] =
                floorf(QuantizeBounds(lb.bounds[0][c], allb.pMin[c], allb.pMax[c]));
            qb[1][c] =
                ceilf(QuantizeBounds(lb.bounds[1][c], allb.pMin[c], allb.pMax[c]));
        }
    }

    bool isDoubleSided() const { return meta.doubleSided; }
    bool isLeaf() const { return meta.isLeaf; }
    
    float CosTheta_o() const { return 2 * (meta.qCosTheta_o / 32767.f) - 1; }
    float CosTheta_e() const { return 2 * (meta.qCosTheta_e / 32767.f) - 1; }

    // A narrow beam can round to cosine 1. Keep the last 15-bit interval
    // eligible at full angular weight. The light still tests its actual spread.
    static constexpr float lastCosineStep = 2.0f / 32767.0f;

    inline float lerp(float t, const float a, const float b) const {
        return a + t*(b-a);
    }

    Bounds3f Bounds(const Bounds3f &allb) const {

        const auto& pMin = reinterpret_cast<const float3&>(allb.pMin);
        const auto& pMax = reinterpret_cast<const float3&>(allb.pMax);

        return {Vector3f(lerp(qb[0][0] / 65535.f, pMin.x, pMax.x),
                            lerp(qb[0][1] / 65535.f, pMin.y, pMax.y),
                            lerp(qb[0][2] / 65535.f, pMin.z, pMax.z)),
                Vector3f(lerp(qb[1][0] / 65535.f, pMin.x, pMax.x),
                            lerp(qb[1][1] / 65535.f, pMin.y, pMax.y),
                            lerp(qb[1][2] / 65535.f, pMin.z, pMax.z))};
    }

    float ImportanceVolume(const Vector3f& p, const Vector3f& d, const Bounds3f &allb, float tmax,
                           SelectedLight* selected = nullptr) const {
        Bounds3f bounds = Bounds(allb);
        Vector3f center = bounds.center();

        auto& centroid = reinterpret_cast<const float3&>(center);
        // --- Geometric factor: shortest distance from ray to cluster center ---
        auto& ro = reinterpret_cast<const float3&>(p);
        auto& rd = reinterpret_cast<const float3&>(d);
        
        float3 v = centroid - ro;
        // rd should be normalized
        float tClosest = dot(v, rd);
        tClosest = clamp(tClosest, 0.0f, tmax);

        float3 pClosest = ro + tClosest * rd;

        float radius = length(bounds.diagonal() * 0.5f);  // bounding sphere
        float dmin = length(centroid - pClosest);
        const bool insideSphere = dmin <= radius;
        dmin = fmaxf(radius, dmin);
        dmin = fmaxf(1e-6f, dmin);
        
        // --- Orientation factor: find theta_min ---
        // Vectors from the cluster center to the segment endpoints.
#if 0
        const auto v0 = normalize(ro - centroid);
        const auto v1 = normalize(ro + rd * tmax - centroid);
        // Build orthonormal basis from v0, v1
        const auto o0 = v0; //normalize(v0);
        const auto o1 = normalize(v1 - dot(v1, o0) * o0);
#else
        const auto v0 = ro - centroid;
        const auto v1 = ro + rd * tmax - centroid;
#endif
        const float cosTheta_o = CosTheta_o();
        const float cosTheta_e = CosTheta_e();
#if 0
        const float theta_o = acosf(cosTheta_o);
        const float theta_e = acosf(cosTheta_e);
#else
        // An isotropic cone or two opposite hemispheres cover every direction.
        if (cosTheta_o <= -1.0f || (isDoubleSided() && cosTheta_o <= 0.0f))
            return phi / dmin;
#endif

        // Axis direction of cluster
        const Vector3f a = Vector3f(w);
        const auto& axis = reinterpret_cast<const float3&>(a);
#if 0
        const float cosTheta0 = dot(o0, axis);
        const float cosTheta1 = dot(o1, axis);

        // Candidate max at derivative
        float denom = sqrtf(Sqr(cosTheta0) + Sqr(cosTheta1));
        const float cosPhi0 = cosTheta0 / denom;
        const float sinPhi0 = cosTheta1 / denom;

        float cosThetaCandidate = denom > 0 ? dot(normalize(o0 * cosPhi0 + o1 * sinPhi0), axis) : -1;
        float bmax = fmaxf(dot(v0, axis), dot(v1, axis));
        // Pick final cos(theta_min)
        float cosThetaMin;
        if (dot(o1, axis) < 0 || dot(v0, v1) > cosPhi0)
            cosThetaMin = bmax;
        else
            cosThetaMin = cosThetaCandidate;
        //cosThetaMin = fmaxf(cosThetaCandidate, bmax);
        float theta_u = asinf(fminf(radius / dmin, 1.0f));
#else
        auto directionCos = [&axis](const float3& v) {
            const float v2 = dot(v, v);
            return v2 > 1.e-12f ? dot(v, axis) / sqrtf(v2) : 1.0f;
        };

        // The endpoints and one possible turning point of directionCos(v0 + t*rd)
        // cover both faces. A zero denominator leaves only the endpoints.
        const float c0 = directionCos(v0), c1 = directionCos(v1);
        float cosFront = fmaxf(c0, c1), cosBack = -fminf(c0, c1);
        // Signed projections of the segment start relative to the center. See LightTree.md.
        const float startAlongAxis = dot(v0, axis), startAlongRay = dot(v0, rd);
        const float axisRayCos = dot(rd, axis), startDistance2 = dot(v0, v0);
        const float numerator = startAlongAxis*startAlongRay - axisRayCos*startDistance2;
        const float denominator = axisRayCos*startAlongRay - startAlongAxis;
        const float candidate = denominator != 0 ? numerator / denominator : 0;
        if (candidate > 0 && candidate < tmax) {
            const float cosine = directionCos(v0 + candidate * rd);
            cosFront = fmaxf(cosFront, cosine);
            cosBack = fmaxf(cosBack, -cosine);
        }
        if (insideSphere) cosFront = cosBack = 1.0f;
        const float cosThetaMin = isDoubleSided() ? fmaxf(cosFront, cosBack) : cosFront;
#endif

        // --- Apply angular bounds ---
        const float sinO = SafeSqrt(1 - cosTheta_o*cosTheta_o);
#if 0
        float thetaMin = acosf(clamp(cosThetaMin, -1.f, 1.f));
        float thetaVal = thetaMin - theta_o - theta_u;
        if (thetaVal > theta_e) return 0.f;

        float cosTerm = cosf(fmaxf(thetaVal, 0.f));
#else
        // Expand the emission cone by the angle subtended by the bounding sphere.
        const float sinU = fminf(radius / dmin, 1.0f), cosU = SafeSqrt(1 - sinU*sinU);
        const float cosPadding = cosTheta_o <= -cosU ? -1.0f : cosTheta_o*cosU - sinO*sinU;
        const float sinPadding = fmaxf(0.0f, sinO*cosU + cosTheta_o*sinU);
        auto orientation = [cosPadding, sinPadding, cosTheta_e](float cosine) {
            cosine = clamp(cosine, -1.0f, 1.0f);
            if (cosine >= cosPadding) return 1.0f;
            const float term = cosine*cosPadding + SafeSqrt(1 - cosine*cosine)*sinPadding;
            if (cosTheta_e == 1.0f) return term >= 1.0f - lastCosineStep ? 1.0f : 0.0f;
            return term < cosTheta_e ? 0.0f : fmaxf(term, 0.0f);
        };
        float cosTerm = orientation(cosThetaMin);
        // Only a selected two-sided planar leaf requests a side sample.
        if (selected)
            selected->sampleVolumeSide(orientation(cosFront), orientation(cosBack));
#endif
        if (isLeaf() && radius == 0 && cosTheta_o > 0 && cosTheta_e > 0) { // spot light
            const float cosSupport = cosTheta_o*cosTheta_e - sinO*SafeSqrt(1 - cosTheta_e*cosTheta_e);
            if (cosSupport > 0 && cosSupport < cosTheta_o)
                cosTerm = smoothstep(cosSupport, cosTheta_o, cosThetaMin);
        }
        // --- Final importance ---
        float importance = phi * cosTerm / dmin;
        //if (!isfinite(importance)) return 0;
        return fmaxf(0.f, importance);
    }

    float Importance(const Vector3f& p, const Vector3f& n, const Bounds3f &allb) const {
        
        Bounds3f bounds = Bounds(allb);
        float cosTheta_o = CosTheta_o(), cosTheta_e = CosTheta_e();
        // Return importance for light bounds at reference point
        // Compute clamped squared distance to reference point
        Vector3f pc = bounds.center();
        float d2 = lengthSquared(p - pc);
        const float centerDistance2 = d2;
        float r2 = lengthSquared(bounds.diagonal() * 0.5f);
        d2 = fmaxf(d2, r2);

        // Define cosine and sine clamped subtraction lambdas
        auto cosSubClamped = [](float sinTheta_a, float cosTheta_a, float sinTheta_b, float cosTheta_b) -> float {
            if (cosTheta_a > cosTheta_b)
                return 1;
            return cosTheta_a * cosTheta_b + sinTheta_a * sinTheta_b;
        }; // cos( theta_a - theta_b )

        auto sinSubClamped = [](float sinTheta_a, float cosTheta_a, float sinTheta_b, float cosTheta_b) -> float {
            if (cosTheta_a > cosTheta_b)
                return 0;
            return sinTheta_a * cosTheta_b - cosTheta_a * sinTheta_b;
        }; // sin( theta_a - theta_b )

        Vector3f axis = Vector3f(w);
        // Compute sine and cosine of angle to vector _w_, $\theta_\roman{w}$
        // Interior sphere receivers can lie exactly at the bound center.
        Vector3f wi = centerDistance2 > 0 ? normalize(p - pc) : axis;
        float cosTheta_w = dot(axis, wi);
        if (meta.doubleSided)
            cosTheta_w = fabsf(cosTheta_w);
        float sinTheta_w = SafeSqrt(1 - Sqr(cosTheta_w));

        // Compute $\cos\,\theta_\roman{\+b}$ for reference point
        float cosTheta_b = 1.0f;

        const bool isThin = isLeaf() && r2>0 && cosTheta_o==1;
        if (isThin) {
            cosTheta_b = BoundAsThin(p, bounds, pc, axis);
        } else {
            cosTheta_b = BoundSubtendedDirections(bounds, p).cosTheta;
        }

        float sinTheta_b = SafeSqrt(1 - Sqr(cosTheta_b));

        // Compute $\cos\,\theta'$ and test against $\cos\,\theta_\roman{e}$
        float sinTheta_o = SafeSqrt(1 - Sqr(cosTheta_o));
        float cosTheta_x = cosSubClamped(sinTheta_w, cosTheta_w, sinTheta_o, cosTheta_o);
        float sinTheta_x = sinSubClamped(sinTheta_w, cosTheta_w, sinTheta_o, cosTheta_o);
        float cosThetap  = cosSubClamped(sinTheta_x, cosTheta_x, sinTheta_b, cosTheta_b);
        if (cosThetap < (cosTheta_e == 1.0f ? 1.0f - lastCosineStep : cosTheta_e))
            return 0;

        float cosTerm = cosThetap;
        if (cosTheta_e == 1.0f) {
            cosTerm = 1.0f;
        } else if (cosTheta_e > 0) {
            cosTerm = smoothstep(cosTheta_e, 1.0f, cosThetap);
            // if (isThin && cosTheta_w<0) // area light back
            //     cosTerm = 0.f;
        }
        float importance = phi * cosTerm / d2;

        if (n[0]!=0 && n[1]!=0 && n[2]!=0) {

            float cosTheta_i = AbsDot(wi, n);
            float sinTheta_i = SafeSqrt(1 - Sqr(cosTheta_i));
            float cosThetap_i = cosSubClamped(sinTheta_i, cosTheta_i, sinTheta_b, cosTheta_b);
            importance *= cosThetap_i;
        }

        importance = fmaxf(importance, 0);
        return importance;
    }
    
    inline float Weight(const Vector3f& p, const Vector3f& n, const Bounds3f &allb, float t=0) const {
        const float importance = t <= 0 ? Importance(p, n, allb) : ImportanceVolume(p, n, allb, t);
        // A large finite light can overflow the heuristic; keep branch weights
        // finite. Nonpositive or NaN estimates do not define a sampling interval.
        return importance > 0 ? fminf(importance, FLT_MAX) : 0.0f;
    }

  private:
    // CompactLightBounds Private Methods
    static unsigned int QuantizeCos(float c) {
        DCHECK(c >= -1 && c <= 1);
        return floorf(32767.f * ((c + 1) / 2));
    }

    static float QuantizeBounds(float c, float min, float max) {
        DCHECK(c >= min && c <= max);
        if (min == max)
            return 0;
        return 65535.f * clamp((c - min) / (max - min), 0.0f, 1.0f);
    }

    // CompactLightBounds Private Members
    OctahedralVector w;
    float phi = 0;
    struct {
        unsigned int qCosTheta_o:15;
        unsigned int qCosTheta_e:15;
        unsigned int doubleSided:1;
        unsigned int isLeaf:1;
    } meta;
    uint16_t qb[2][3];
};

static_assert(sizeof(CompactLightBounds) == 24, "Host/device light-bound layout differs");

// LightBVHNode Definition
struct alignas(32) LightTreeNode {

    LightTreeNode() = default;

    static LightTreeNode MakeLeaf(unsigned int lightIndex, const CompactLightBounds &cb, const GenericLight& light) {
        const bool split = cb.isDoubleSided() &&
            (light.type == zeno::LightType::Diffuse || light.type == zeno::LightType::Direction) &&
            (light.shape == zeno::LightShape::Plane || light.shape == zeno::LightShape::Ellipse);
        return LightTreeNode{cb, {lightIndex, split}};
    }

    static LightTreeNode MakeInterior(unsigned int child1Index,
                                     const CompactLightBounds &cb) {
        return LightTreeNode{cb, {child1Index, 0}};
    }

    CompactLightBounds lightBounds;
    struct {
        unsigned int childOrLightIndex : 31;
        unsigned int splitVolumeSide : 1; // Two-sided diffuse or directional rectangles and ellipses.
    } meta;
    // Distance to the parent in nodes; zero marks the root. Fits the 32-byte node.
    uint32_t parentOffset = 0;
};

static_assert(sizeof(LightTreeNode) == 32, "Light-tree node storage changed");

// BVHLightSampler Definition
struct LightTreeSampler {
  public:

#ifndef __CUDACC_RTC__ 

    LightTreeSampler(std::vector<GenericLight> &lights);

    bool empty() const { return nodes.empty(); }

    inline void upload(CUdeviceptr &lightLeafIndicesPtr, CUdeviceptr &lightTreeNodesPtr)
    {
        {
            size_t byte_length = sizeof( lightLeafIndices[0] ) * lightLeafIndices.size();
            lightLeafIndicesPtr = 0;
            if (byte_length) {
                CUDA_CHECK( cudaMallocAsync(reinterpret_cast<void**>( &lightLeafIndicesPtr ), byte_length, 0) );
                CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>( lightLeafIndicesPtr ),
                                       lightLeafIndices.data(), byte_length, cudaMemcpyHostToDevice) );
            }
        }
        {
            size_t byte_length = sizeof( nodes[0] ) * nodes.size();

            lightTreeNodesPtr = 0;
            if (byte_length) {
                CUDA_CHECK( cudaMallocAsync(reinterpret_cast<void**>( &lightTreeNodesPtr ), byte_length, 0) );
                CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>( lightTreeNodesPtr ),
                                       nodes.data(), byte_length, cudaMemcpyHostToDevice) );
            }
        }
    }

#endif

    inline Bounds3f bounds() { return rootBounds; }

    inline SelectedLight sample(float u, const Vector3f& p, const Vector3f& n, float t=0)
    {
        // Traverse light BVH to sample light
        #ifndef __CUDACC_RTC__
            if (nodes.empty()) return SelectedLight();
        #else 
            if (nullptr == nodes) return SelectedLight();
        #endif

        u = LightSelection::unitSample(u);
        int nodeIndex = 0;
        float pmf = 1.0f;

        auto selectLeaf = [&](const LightTreeNode& leaf) {
            SelectedLight selected{leaf.meta.childOrLightIndex, pmf, u};
            if (t > 0 && leaf.meta.splitVolumeSide)
                leaf.lightBounds.ImportanceVolume(p, n, rootBounds, t, &selected);
            return selected;
        };

        while (true) {
            // Process light BVH node for light sampling
            LightTreeNode& node = nodes[nodeIndex];
            if (!node.lightBounds.isLeaf()) {
                // Compute light BVH child node importances
                const LightTreeNode* children[2] {};
                children[0] = &nodes[nodeIndex + 1];
                children[1] = &nodes[node.meta.childOrLightIndex];
                
                float ci[2] = {
                    children[0]->lightBounds.Weight(p, n, rootBounds, t),
                    children[1]->lightBounds.Weight(p, n, rootBounds, t) };

                if (ci[0] <= 0 && ci[1] <= 0)
                    return {};

                // Randomly sample light BVH child node
                const float p0 = childProbability(ci[0], ci[1]);
                const int child = (ci[1] <= 0 || u < p0) ? 0 : 1;
                const float nodePMF = child == 0 ? p0 : 1 - p0;
                if (!(nodePMF > 0)) return {};
                u = LightSelection::unitSample((u - (child == 0 ? 0 : p0)) / nodePMF);

                pmf *= nodePMF;
                if (children[child]->lightBounds.isLeaf()) return selectLeaf(*children[child]);

                nodeIndex = (child == 0) ? (nodeIndex + 1) : node.meta.childOrLightIndex;

            } else {
                // Confirm light has nonzero importance before returning light sample
                if (nodeIndex >= 0 && node.lightBounds.Weight(p, n, rootBounds, t) > 0) {
                    return selectLeaf(node);
                }
                
                return {};
            }
        }

        return {};
    }

#if 0
    float PMF(const Vector3f &p, const Vector3f &n, const uint32_t lightIdx) const {
        
        // Initialize local variables for BVH traversal for PMF computation
        uint32_t bitTrail = lightBitTrails[lightIdx];

        int nodeIndex = 0;
        float pmf = 1.0f;

        // Compute light's PMF by walking down tree nodes to the light
        while (true) {
            const LightTreeNode *node = &nodes[nodeIndex];
            if (node->lightBounds.isLeaf()) {
                DCHECK(lightIdx == node->meta.childOrLightIndex);
                return pmf;
            }

            // Compute child importances and update PMF for current node
            const LightTreeNode *child0 = &nodes[nodeIndex + 1];
            const LightTreeNode *child1 = &nodes[node->meta.childOrLightIndex];
            float ci[2] = {child0->lightBounds.Importance(p, n, rootBounds),
                           child1->lightBounds.Importance(p, n, rootBounds)};
            DCHECK(ci[bitTrail & 1] > 0);
            pmf *= ci[bitTrail & 1] / (ci[0] + ci[1]);

            // Use _bitTrail_ to find next node index and update its value
            nodeIndex = (bitTrail & 1) ? node->meta.childOrLightIndex : (nodeIndex + 1);
            bitTrail >>= 1;
        }
    }
#else
    float PMF(const Vector3f &p, const Vector3f &n, const uint32_t lightIdx, float t=0) const {
#ifndef __CUDACC_RTC__
        if (nodes.empty()) return 0;
#else
        if (nodes == nullptr || lightLeafIndices == nullptr) return 0;
#endif
        if (lightIdx >= lightCount) return 0;
        const uint32_t leafIndex = lightLeafIndices[lightIdx];
        if (leafIndex == UINT_MAX) return 0;
        if (leafIndex == 0)
            return nodes[0].lightBounds.Weight(p, n, rootBounds, t) > 0 ? 1.0f : 0.0f;

        // Check the final branch first for early rejection; multiply it last
        // to retain the forward sampler's accumulation order.
        const uint32_t lastParentIndex = leafIndex - nodes[leafIndex].parentOffset;
        const uint32_t lastRightIndex = nodes[lastParentIndex].meta.childOrLightIndex;
        const float a = nodes[lastParentIndex + 1].lightBounds.Weight(p, n, rootBounds, t);
        const float b = nodes[lastRightIndex].lightBounds.Weight(p, n, rootBounds, t);
        if (!(a > 0 || b > 0)) return 0;
        const float lastP0 = childProbability(a, b);
        const float lastPMF = leafIndex == lastParentIndex + 1 ? lastP0 : 1 - lastP0;
        if (!(lastPMF > 0)) return 0;

        uint32_t nodeIndex = 0;
        float pmf = 1.0f;
        // Preorder storage puts the left subtree in [nodeIndex+1, rightIndex).
        // Descend to the known parent, without a depth-limited bit trail.
        while (nodeIndex != lastParentIndex) {
            const uint32_t rightIndex = nodes[nodeIndex].meta.childOrLightIndex;
            const float a = nodes[nodeIndex + 1].lightBounds.Weight(p, n, rootBounds, t);
            const float b = nodes[rightIndex].lightBounds.Weight(p, n, rootBounds, t);
            if (!(a > 0 || b > 0)) return 0;
            const float p0 = childProbability(a, b);
            const bool left = lastParentIndex < rightIndex;
            const float nodePMF = left ? p0 : 1 - p0;
            if (!(nodePMF > 0)) return 0;
            pmf *= nodePMF;
            nodeIndex = left ? nodeIndex + 1 : rightIndex;
        }
        return pmf * lastPMF;
    }
#endif

  private:

#ifndef __CUDACC_RTC__

    std::pair<int, LightBounds> buildTree(const GenericLight* lights, std::vector<std::pair<int, LightBounds>> &bvhLights,
                                          int start, int end, int nodeIndex, uint32_t parentIndex);
#endif

    static float childProbability(float a, float b) {
        // Ordinary weights need one division. Beyond 2^126, CUDA fast
        // division no longer handles finite denominators reliably.
        const float sum = a + b;
        if (sum > 0 && sum <= 0x1p126f)
            return a < sum ? fminf(a / sum, 1.0f) : 1.0f;
        // Scaling preserves the ratio without overflowing a+b.
        const float scale = fmaxf(a, b);
        if (!(scale > 0)) return 0;
#ifdef __CUDACC_RTC__
        // Fast-math reciprocal division can flush 1/scale to zero for HDR
        // weights near FLT_MAX, even when a/scale should be one.
        a = __fdiv_rn(a, scale); b = __fdiv_rn(b, scale);
#else
        a /= scale; b /= scale;
#endif
        return a / (a + b);
    }

    float EvaluateCost(const LightBounds &b, const Bounds3f &bounds, int dim) const {
        // Evaluate direction bounds measure for _LightBounds_
        float theta_o = acosf(b.cosTheta_o);
        float theta_e = acosf(b.cosTheta_e);
        float theta_w = fminf(theta_o + theta_e, M_PIf);
        float sinTheta_o = SafeSqrt(1 - Sqr(b.cosTheta_o));
        float M_omega = 2 * M_PIf * (1 - b.cosTheta_o) +
                        M_PIf / 2 *
                            (2 * theta_w * sinTheta_o - cosf(theta_o - 2 * theta_w) -
                             2 * theta_o * sinTheta_o + b.cosTheta_o);

        float Kr = MaxComponentValue(bounds.diagonal()) / bounds.diagonal()[dim];

        return b.phi * M_omega * Kr * b.bounds.area();
    }

// BVHLightSampler Private Members
#ifndef __CUDACC_RTC__    
    std::vector<uint32_t> lightLeafIndices{};
    std::vector<LightTreeNode>     nodes{};
#else 
    uint32_t *lightLeafIndices;
    LightTreeNode     *nodes; 
#endif
    Bounds3f rootBounds;
    uint32_t lightCount = 0;
};

} // namespace
