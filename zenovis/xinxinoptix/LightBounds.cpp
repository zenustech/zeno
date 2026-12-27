#include "LightBounds.h"
#include "Sampling.h"
#include "vec_math.h"

namespace pbrt {
    
float LightBounds::importance(Vector3f p, Vector3f n) const {
    // Return importance for light bounds at reference point
    // Compute clamped squared distance to reference point
    Vector3f pc = bounds.center();
    const float centerDistance2 = lengthSquared(p - pc);
    const float r2 = lengthSquared(bounds.diagonal() * 0.5f);
    const float d2 = fmaxf(centerDistance2, r2);

    // Define cosine and sine clamped subtraction lambdas
    auto cosSubClamped = [](float sinTheta_a, float cosTheta_a, float sinTheta_b, float cosTheta_b) -> float {
        if (cosTheta_a > cosTheta_b)
            return 1;
        return cosTheta_a * cosTheta_b + sinTheta_a * sinTheta_b;
    };

    auto sinSubClamped = [](float sinTheta_a, float cosTheta_a, float sinTheta_b, float cosTheta_b) -> float {
        if (cosTheta_a > cosTheta_b)
            return 0;
        return sinTheta_a * cosTheta_b - cosTheta_a * sinTheta_b;
    };

    // Compute sine and cosine of angle to vector _w_, $\theta_\roman{w}$
    Vector3f wi = centerDistance2 > 0 ? normalize(p - pc) : w;
    float cosTheta_w = dot(Vector3f(w), wi);
    if (doubleSided)
        cosTheta_w = std::abs(cosTheta_w);
    float sinTheta_w = SafeSqrt(1 - Sqr(cosTheta_w));

    // Compute $\cos\,\theta_\roman{\+b}$ for reference point
    float sinTheta_b, cosTheta_b;
    SubtendedAngle(r2, centerDistance2, sinTheta_b, cosTheta_b);

    // Compute $\cos\,\theta'$ and test against $\cos\,\theta_\roman{e}$
    float sinTheta_o = SafeSqrt(1 - Sqr(cosTheta_o));
    float cosTheta_x = cosSubClamped(sinTheta_w, cosTheta_w, sinTheta_o, cosTheta_o);
    float sinTheta_x = sinSubClamped(sinTheta_w, cosTheta_w, sinTheta_o, cosTheta_o);
    float cosThetap  = cosSubClamped(sinTheta_x, cosTheta_x, sinTheta_b, cosTheta_b);
    if (cosThetap < cosTheta_e)
        return 0;

    // Account for $\cos\theta_\roman{i}$ in importance at surfaces
    if (n[0] != 0 || n[1] != 0 || n[2] != 0) {
        float cosTheta_i = AbsDot(wi, n);
        float sinTheta_i = SafeSqrt(1 - Sqr(cosTheta_i));
        float cosThetap_i = cosSubClamped(sinTheta_i, cosTheta_i, sinTheta_b, cosTheta_b);
        cosThetap *= cosThetap_i;
    }

    const float importance = phi * fmaxf(cosThetap, 0.0f) * PointIntensity(d2, sqrtf(d2), 1.0f);
    return fminf(importance, FLT_MAX);
}

}
