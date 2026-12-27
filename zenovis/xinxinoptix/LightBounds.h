#pragma once

#include <Sampling.h>

#ifndef __CUDACC_RTC__
    #include <zeno/utils/vec.h>

    #include <glm/common.hpp>
    #include <glm/gtx/transform.hpp>
    #include <glm/ext/matrix_transform.hpp>
#endif

#ifndef INFINITY
#define INFINITY CUDART_INF_F 
#endif

#ifndef FLT_MAX 
#define FLT_MAX __FLT_MAX__
#endif

#ifdef __CUDACC_RTC__

namespace zeno {

    inline Vector3f min(Vector3f a, Vector3f b) {
        return fminf(a, b);
    }

    inline Vector3f max(Vector3f a, Vector3f b) {
        return fmaxf(a, b);
    }
}

#endif

namespace pbrt {

// PBRT divides each component; reciprocal multiplication can change the
// quantized axis and the costs used to choose a light-tree split.
inline Vector3f NormalizeLightBound(Vector3f v) {
    const float length = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    return Vector3f(v[0]/length, v[1]/length, v[2]/length);
}

struct Bounds3f {

#ifndef __CUDACC_RTC__
    using Vec3 = zeno::vec<3, float>;
#else
    using Vec3 = vec3;
#endif

    Vec3 pMin = Vec3 {FLT_MAX, FLT_MAX, FLT_MAX};
    Vec3 pMax = -Vec3 {FLT_MAX, FLT_MAX, FLT_MAX};

    Bounds3f() = default;
    // Bounds3f(Vec3 v) : pMin(v), pMax(v) {}
    // Bounds3f(Vec3 a, Vec3 b) {

    //     Vector3f x, y;

    //     for (int i=0; i<3; ++i) {
    //         x[i] = fminf(a[i], b[i]);
    //         y[i] = fmaxf(a[i], b[i]);
    //     }

    //     pMin = x;
    //     pMax = y;
    // } 

    Vec3 operator[](int i) const {
        DCHECK(i == 0 || i == 1);
        return (i == 0) ? pMin : pMax;
    }
    
    Vec3 &operator[](int i) {
        DCHECK(i == 0 || i == 1);
        return (i == 0) ? pMin : pMax;
    }

    Vec3 diagonal() const {
        return pMax - pMin;
    }

    Vec3 center() const {
        return pMin * 0.5f + pMax *0.5f;
    }

    Vec3 offset(Vec3 p) const {
        Vector3f _o_ = p - pMin;
        _o_ = _o_ / diagonal();
        return _o_;
    }

    float area() const {
        auto d = diagonal();
        return 2.0f * (d[0] * d[1] + d[0] * d[2] + d[1] * d[2]);
    }

    float volume() const {
        auto d = diagonal();
        return d[0] * d[1] * d[2];
    }

    int maxDimension() const {
        auto d = diagonal();
        if (d[0] > d[1] && d[0] > d[2])
            return 0;
        else if (d[1] > d[2])
            return 1;
        else
            return 2;
    }

    bool inside(const Vec3& point) const {

        for (uint32_t i=0; i<3; ++i) {
            if (point[i] < pMin[i] || point[i] > pMax[i])
                return false;
        }
        return true;
    }

    void BoundingSphere(Vec3 *center, float *radius) const {
        *center = this->center();
        *radius = inside(*center) ? distance(*center, pMax) : 0;
    }

    bool IsEmpty() const {
        return pMin[0] >= pMax[0] || pMin[1] >= pMax[1] || pMin[2] >= pMax[2];
    }
    
    bool IsDegenerate() const {
        return pMin[0] > pMax[0] || pMin[1] > pMax[1] || pMin[2] > pMax[2];
    }
};

inline float MaxComponentValue(const Vector3f vvv) {
    return fmaxf(fmaxf(vvv[0], vvv[1]), vvv[2]);
}

static Bounds3f Union(const Bounds3f &a, const Bounds3f &b) {

    Bounds3f result;

    result.pMin = zeno::min(a.pMin, b.pMin);
    result.pMax = zeno::max(a.pMax, b.pMax);

    return result;
}

static Bounds3f Union(const Bounds3f &a, const Vector3f &b) {

    Bounds3f result;

    result.pMin = zeno::min(a.pMin, b);
    result.pMax = zeno::max(a.pMax, b);

    return result;
}

static Bounds3f Union(const Vector3f &b, const Bounds3f &a) {
    return Union(a, b);
}

struct DirectionCone {

    Vector3f w;
    float cosTheta = INFINITY;

    DirectionCone() = default;

    explicit DirectionCone(Vector3f w) : DirectionCone(w, 1) {}

    DirectionCone(Vector3f w, float cosTheta) : w(NormalizeLightBound(w)), cosTheta(cosTheta) {}
     
    bool IsEmpty() const { return cosTheta == INFINITY; }

    static DirectionCone EntireSphere() { return DirectionCone(Vector3f(0, 0, 1), -1); }
};

// LightBounds Definition
struct LightBounds {

    Bounds3f bounds; Vector3f w{};

    float cosTheta_o{}, cosTheta_e{};
    float phi = 0.0f; bool doubleSided = false;
    bool isLeaf = false;

    LightBounds() = default;
    LightBounds(const Bounds3f &b, Vector3f w, float phi, float cosTheta_o, float cosTheta_e, bool doubleSided, bool isLeaf=false) {
        this->bounds = b;
        this->w = NormalizeLightBound(w); this->phi = phi;
        this->cosTheta_o = cosTheta_o;
        this->cosTheta_e = cosTheta_e;
        this->doubleSided = doubleSided;
        this->isLeaf = isLeaf;
    } 

    Vector3f centroid() const { return bounds.center(); }

    float importance(Vector3f p, Vector3f n) const;
};

// At grazing incidence a distant emitter still spans a nonzero angle, even
// when its cosine rounds to 1. Compute the sine directly from radius / distance.
inline void SubtendedAngle(float radius2, float distance2, float& sinTheta, float& cosTheta) {
    if (distance2 <= radius2) {
        sinTheta = 0;
        cosTheta = -1;
        return;
    }
    const float sin2 = radius2 / distance2;
    sinTheta = SafeSqrt(sin2);
    cosTheta = SafeSqrt(1 - sin2);
}

inline DirectionCone BoundSubtendedDirections(const Bounds3f &b, Vector3f p) {
    // Compute bounding sphere for _b_ and check if _p_ is inside
    float radius; Vector3f pCenter;
    b.BoundingSphere(&pCenter, &radius);

    float lenSquared = lengthSquared(pCenter - p);

    if (lenSquared <= Sqr(radius))
        return DirectionCone::EntireSphere();

    // Compute and return _DirectionCone_ for bounding sphere
    Vector3f w = normalize(pCenter - p);
    float sin2ThetaMax = Sqr(radius) / lenSquared;
    float cosThetaMax = SafeSqrt(1 - sin2ThetaMax);
    return DirectionCone(w, cosThetaMax);
}

// Every point of a rectangle or ellipse has the same signed height from p.
// The closest point of its box can only be nearer, giving an upper bound on cos(theta).
inline float BoundAsThin(const Vector3f &offset, const Vector3f &axis, const Bounds3f &bounds,
                         const Bounds3f &root, bool doubleSided) {
    float height = Dot(axis, offset);
    if (doubleSided) height = fabsf(height);

    // Keep uncertain sides eligible. The octahedral normal error is at most
    // sqrt(18)/65535 before float rounding. The center can shift by half a
    // root cell plus roundoff when forming and decoding world-space bounds.
    height += (5.0f / 65535.0f) * length(offset);
    const Vector3f extent = root.diagonal(), halfSize = bounds.diagonal() * 0.5f;
    Vector3f gap;
    for (int i = 0; i < 3; ++i) {
        const float magnitude = fmaxf(fabsf(bounds.pMin[i]), fabsf(bounds.pMax[i]));
        const float roundoff = 4.0f * __FLT_EPSILON__ * (magnitude + extent[i]);
        height += fabsf(axis[i]) * (extent[i] * (0.5f / 65535.0f) + roundoff);
        gap[i] = fmaxf(0.0f, fabsf(offset[i]) - halfSize[i] - roundoff);
    }
    if (height < 0) return -1.0f;
    const float distance2 = lengthSquared(gap);
    return distance2 <= height * height ? 1.0f : height / sqrtf(distance2);
}

#ifndef __CUDACC_RTC__

inline void Inverse(DirectionCone& dc) {
    dc.w *= -1.0f;
}

// DirectionCone Function Definitions
static DirectionCone Union(const DirectionCone &a, const DirectionCone &b) {
    // Handle the cases where one or both cones are empty
    if (a.IsEmpty())
        return b;
    if (b.IsEmpty())
        return a;

    // Handle the cases where one cone is inside the other
    float theta_a = SafeACos(a.cosTheta); 
    float theta_b = SafeACos(b.cosTheta);
    float theta_d = AngleBetween(a.w, b.w);
    if (fminf(theta_d + theta_b, M_PIf) <= theta_a)
        return a;
    if (fminf(theta_d + theta_a, M_PIf) <= theta_b)
        return b;

    // Compute the spread angle of the merged cone, $\theta_o$
    float theta_o = (theta_a + theta_d + theta_b) / 2.0f;
    if (theta_o >= M_PIf)
        return DirectionCone::EntireSphere();

    // Find the merged cone's axis and return cone union
    float theta_r = theta_o - theta_a;
#if 0
    Vector3f wr = cross(a.w, b.w);
#endif
    Vector3f wr {
        DifferenceOfProducts(a.w[1], b.w[2], a.w[2], b.w[1]),
        DifferenceOfProducts(a.w[2], b.w[0], a.w[0], b.w[2]),
        DifferenceOfProducts(a.w[0], b.w[1], a.w[1], b.w[0])};
    
    if (lengthSquared(wr) == 0)
        return DirectionCone::EntireSphere(); 
#if 0
    //Vector3f w = Rotate(Degrees(theta_r), wr)(a.w);

    glm::mat4 rotate = glm::rotate(theta_r, *(glm::vec3*)wr.data());
    glm::vec4 tmp = glm::vec4(a.w[0], a.w[1], a.w[2], 0.0f); 
    tmp = rotate * tmp;

    Vector3f w {tmp.x, tmp.y, tmp.z};
#else
    // Match PBRT's Rotate(Degrees(theta_r), wr), including the radians
    // round trip and matrix arithmetic. GLM uses a different operation order.
    const Vector3f axis = NormalizeLightBound(wr);
    const float angle = Radians(Degrees(theta_r)), s = sinf(angle), c = cosf(angle);
    const float x = axis[0], y = axis[1], z = axis[2];
    const float m00 = x*x + (1-x*x)*c, m01 = x*y*(1-c) - z*s, m02 = x*z*(1-c) + y*s;
    const float m10 = x*y*(1-c) + z*s, m11 = y*y + (1-y*y)*c, m12 = y*z*(1-c) - x*s;
    const float m20 = x*z*(1-c) - y*s, m21 = y*z*(1-c) + x*s, m22 = z*z + (1-z*z)*c;
    Vector3f w {m00*a.w[0] + m01*a.w[1] + m02*a.w[2],
                m10*a.w[0] + m11*a.w[1] + m12*a.w[2],
                m20*a.w[0] + m21*a.w[1] + m22*a.w[2]};
#endif
    return DirectionCone(w, cosf(theta_o));
}

inline void Inverse(LightBounds& lb) {
    lb.w *= -1.0f;
}

inline LightBounds Union(const LightBounds& a, const LightBounds& b) {
    if (a.phi <= 0) return b;
    if (b.phi <= 0) return a;

    DirectionCone cone = Union(DirectionCone(a.w, a.cosTheta_o), DirectionCone(b.w, b.cosTheta_o));
    float cosTheta_o = cone.cosTheta;
    float cosTheta_e = fminf(a.cosTheta_e, b.cosTheta_e);

    return LightBounds(Union(a.bounds, b.bounds), cone.w, fminf(a.phi + b.phi, FLT_MAX), cosTheta_o,
                    cosTheta_e, a.doubleSided | b.doubleSided);
}

#endif

} // namespace
