#pragma once
#include "Sampling.h"
#include "LightTree.h"

#include "TraceStuff.h"
#include "DisneyBRDF.h"
// #include "DisneyBSDF.h"
#include "proceduralSky.h"

#include "Portal.h"
#include "LightSelection.h"

static __inline__ __device__
vec3 ImportanceSampleEnv(float* env_cdf, int* env_start, int nx, int ny, float p, float &pdf, float2& uv, float r0, float r1)
{
    if(nx*ny == 0)
    {
        pdf = 1.0f;
        return vec3(0);
    }
    const int start = LightSelection::environmentTexel(env_cdf, env_start, nx*ny, p);
    pdf = 1.0f;
    int i = start%nx;
    int j = start/nx;

    uv = { (i+r0)/nx, (j+r1)/ny };
    uv.x = clamp(uv.x, 0.0f, 1.0f);
    uv.y = clamp(uv.y, 0.0f, 1.0f);

    float theta = uv.x * 2.0f * M_PIf - 0.5 * M_PIf;
    float phi = uv.y * M_PIf  - 0.5f * M_PIf;
    float cosPhi = cosf(phi);
    //float twoPi2sinTheta = 2.0f * M_PIf * M_PIf * sinf(phi);
    //pdf = env_cdf[start + nx*ny] / twoPi2sinTheta;

    vec3 dir = vec3( cosPhi * cosf(theta), sinf(phi), cosPhi*sinf(theta));

    const auto& rotation = params.sky_onitator;
    dir = optix_impl::optixTransformVector(rotation[0], rotation[1], rotation[2], dir);
    return normalize(dir);
}

static __inline__ __device__ void cihouSphereLightUV(LightSampleRecord &lsr, GenericLight &light) {

    if (zeno::LightShape::Sphere == light.shape) {
        mat3 localAxis = {
            -reinterpret_cast<vec3&>(light.T), 
            -reinterpret_cast<vec3&>(light.N), 
            +reinterpret_cast<vec3&>(light.B) };

        auto sampleDir = localAxis * (lsr.n);
        lsr.uv = vec2(sphereUV(sampleDir, false));
    }
}

static __inline__ __device__ bool cihouMaxDistanceContinue(LightSampleRecord &lsr, GenericLight &light) {
    if (lsr.dist >= light.maxDistance) {
        return false;
    }
    
    if (light.maxDistance < FLT_MAX) {
        auto delta = 1.0f - lsr.dist / light.maxDistance;
        lsr.intensity *= smoothstep(0.0f, 1.0f, delta);
    }

    return true;
}

static __inline__ __device__ vec4 cihouLightEmission(LightSampleRecord &lsr, GenericLight &light, uint32_t depth) {

    auto intensity = (depth == 0 && light.vIntensity >= 0.0f) ? light.vIntensity : light.intensity;
    vec3 emission = light.color * intensity;

    if (light.tex != 0u) {
        vec4 rgba = texture2D(light.tex, lsr.uv);
        vec3 color = *(vec3*)&rgba;
        if (light.texGamma != 1.0f) {
            color = pow(color, light.texGamma);
        }
        color *= rgba.w;
        return vec4(color * emission, rgba.w);
    }
    return vec4(emission, 1.0f);
}

static __inline__ __device__ float sampleIES(const float* iesProfile, float h_angle, float v_angle) {

    if (iesProfile == nullptr) { return 0.0f; }

    int h_num = *(int*)iesProfile; ++iesProfile;
    int v_num = *(int*)iesProfile; ++iesProfile;

    const float* h_angles = iesProfile; iesProfile+=h_num;
    const float* v_angles = iesProfile; iesProfile+=v_num;
    const float* intensity = iesProfile;

    auto h_angle_min = h_angles[0];
    auto h_angle_max = h_angles[h_num-1];

    if (h_angle > h_angle_max || h_angle < h_angle_min) { return 0.0f; }

    auto v_angle_min = v_angles[0];
    auto v_angle_max = v_angles[v_num-1];

    if (v_angle > v_angle_max || v_angle < v_angle_min) { return 0.0f; }

    auto lambda = [](float angle, const float* angles, uint num) -> uint { 

        auto start = 0u, end = num-1u;
        auto _idx_ = start;

        while (start<end) {
            _idx_ = (start + end) / 2;

            if(angles[_idx_] > angle) {
                end = _idx_; continue;
            }

            if(angles[_idx_+1] < angle) {
                start = _idx_+1; continue;
            }

            break;
        }
        return _idx_;
    };

    auto v_idx = lambda(v_angle, v_angles, v_num);
    auto h_idx = lambda(h_angle, h_angles, h_num);

    auto _a_ = intensity[h_idx * v_num + v_idx];
    auto _b_ = intensity[h_idx * v_num + v_idx+1];

    auto _c_ = intensity[(h_idx+1) * v_num + v_idx];
    auto _d_ = intensity[(h_idx+1) * v_num + v_idx+1];

    auto v_ratio = (v_angle-v_angles[v_idx]) / (v_angles[v_idx+1]-v_angles[v_idx]);
    auto h_ratio = (h_angle-h_angles[h_idx]) / (h_angles[h_idx+1]-h_angles[h_idx]);

    v_ratio = clamp(v_ratio, 0.0f, 1.0f);
    h_ratio = clamp(h_ratio, 0.0f, 1.0f);

    auto _ab_ = mix(_a_, _b_, v_ratio);
    auto _cd_ = mix(_c_, _d_, v_ratio);

    return mix(_ab_, _cd_, h_ratio);
}

static __inline__ __device__ void sampleSphereIES(LightSampleRecord& lsr, const float2& uu, const float3& shadingP, const float3& center, float radius) {

    float3 vector = center - shadingP;
    float dist2 = dot(vector, vector);

    if (!(dist2 > radius * radius) || !isfinite(dist2)) {
        lsr.PDF = 0.0f;
        return; 
    }

    lsr.dist = sqrtf(dist2);
    lsr.dir = vector/lsr.dist;
    lsr.n = -lsr.dir;

    lsr.p = center;
    if (radius > 0) {
        lsr.p += radius * lsr.n;
        lsr.dist = length(lsr.p - shadingP);
    }

    lsr.NoL = 1.0f;
    lsr.PDF = 1.0f;

    lsr.intensity = PointIntensity(dist2, lsr.dist, 1.0f);
}

static __inline__ __device__ float light_spread_attenuation(const LightSampleRecord& lsr, const GenericLight& light)
{
    // Near the beam axis the dot product can round to 1 while the cross product still resolves sin(theta).
    const float sinTheta = length(cross(lsr.n, lsr.dir));
    const float coneRadius = fabsf(lsr.NoL) * planarSpreadTangent(0.5f * M_PIf * light.spreadMajor);
    if (sinTheta >= coneRadius) return 0.0f;
    return (1.0f - sinTheta / coneRadius) * light.spreadNormalize;
}

//tacken from sjb
static void sampleEquiAngular( vec3 ray_ori, vec3 ray_dir, float tmin, float tmax, float xi,
                               vec3 lightPos, float& dt, float& pdf)
{
    assert(tmin < tmax);
    assert(0.0f <= xi && xi < 1.0f);
    // get coord of closest point to light along (infinite) ray
    float delta = dot(lightPos - ray_ori, ray_dir);
    //if (delta<=0) return;
    
    // get distance this point is from light
    float D = length(ray_ori + delta * ray_dir - lightPos);

    // get angle of endpoints
    float thetaA = atan2f(tmin - delta, D);
    float thetaB = atan2f(tmax - delta, D);
    float dTheta = thetaB - thetaA;
    if (D <= 0.0f || dTheta <= 1e-3f) {
        // fallback: uniform in [tmin, tmax]
        dt  = mix(tmin, tmax, xi);
        pdf = 1.0f / (tmax - tmin);
        return;
    }
    
    // take sample
    float theta = thetaA + xi * dTheta;
    float t = D * tanf(theta);
    dt = clamp(delta + t, tmin, tmax);
    // Scale before squaring to avoid overflow for distant lights.
    float offset = dt - delta;
    float scale = fmaxf(D, fabsf(offset));
    float x = D / scale, y = offset / scale;
    pdf = (x / (x*x + y*y)) / (dTheta * scale);
};

// Measure x from the start of the clipped interval of length L. For p(x) = C * exp(-sigma * x),
// requiring the integral over [0, L] to equal 1 gives C = sigma / (1 - exp(-sigma * L)).
// For small optical depth tau = sigma * L, the Taylor expansion gives
//   C * L = 1 / (1 - tau/2 + tau^2/6 - ...) = 1 + tau/2 + tau^2/12 + O(tau^4).
// The quadratic coefficient is (1/2)^2 - 1/6 = 1/12. At zero extinction the PDF is uniform (1/L).
// Below tau = 1e-4 the omitted tau^4/720 term is negligible in FP32.
static float boundedExponentialNorm(float sigma, float length) {
    const float tau=sigma*length;
    return tau<1.e-4f ? (1.0f+0.5f*tau+tau*tau/12.0f)/length : sigma/-expm1f(-tau);
}

// Condition the channel choice in homoVolumeLight on the distance falling in [a,b].
// With C(s,L) = boundedExponentialNorm(s,L), a channel's probability of landing there is
//   P_k = exp(-sigma_k * a) * C(sigma_k, length) / C(sigma_k, b-a).
// Thus q_k = w_k * P_k / sum_j(w_j * P_j). A distant interval can favor a lower
// extinction even when the original w_k favors higher extinction.
static vec3 restrictedDistanceWeights(const vec3& sigma, float length, float tmin, float tmax) {
    if (sigma[0] == sigma[1] && sigma[1] == sigma[2]) return vec3(1.0f / 3.0f);

    // Match the full-segment sampler's uniform fallback near zero extinction.
    const float sum = dot(sigma, vec3(1.0f));
    vec3 weights = sum > 1.e-6f ? sigma / sum : vec3(1.0f / 3.0f);

    // Factor out exp(-minSigma * tmin) before normalizing. The least attenuated
    // active channel then has relative transmittance 1 even in very thick fog.
    float minSigma = FLT_MAX;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (weights[k] > 0.0f) minSigma = fminf(minSigma, sigma[k]);
    }

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (weights[k] <= 0.0f) continue;

        const float relativeTr = expf(-(sigma[k] - minSigma) * tmin);
        const float fullNorm = boundedExponentialNorm(sigma[k], length);
        const float clippedNorm = boundedExponentialNorm(sigma[k], tmax - tmin);
        weights[k] *= relativeTr * (fullNorm / clippedNorm);
    }
    return weights / dot(weights, vec3(1.0f));
}

// Any channel can produce t, so evaluate the whole mixture on [a,b].
//   pD(t) = sum_k q_k * C(sigma_k, b-a) * exp(-sigma_k * (t-a)).
// Only the sampling PDF restarts at a. Camera transmittance still uses the full t.
static float restrictedDistancePDF(const vec3& sigma, const vec3& weights, float tmin, float tmax, float t) {
    if (t<tmin || t>tmax) return 0.0f;
    if (sigma[0]==sigma[1] && sigma[1]==sigma[2])
        return boundedExponentialNorm(sigma[0],tmax-tmin)*expf(-sigma[0]*(t-tmin));
    float pdf=0;
    #pragma unroll
    for (int k=0;k<3;++k)
        pdf+=weights[k]*boundedExponentialNorm(sigma[k],tmax-tmin)*expf(-sigma[k]*(t-tmin));
    return pdf;
}

// Pick channel k using q, then remap its portion of [0,1) to a uniform u.
// Invert the truncated exponential for s = sigma[k] on [a,b].
//   t = a - log(1 - u * (1 - exp(-s * (b-a)))) / s.
// expm1f and log1pf preserve small differences in thin fog. At s = 0, sample uniformly.
static float sampleRestrictedDistance(const vec3& sigma, const vec3& weights, float tmin, float tmax, float u) {
    float s = sigma[0];
    if (sigma[0] != sigma[1] || sigma[1] != sigma[2]) {
        if (u < weights[0] || (weights[1] == 0 && weights[2] == 0)) {
            u /= weights[0];
        } else if (u < weights[0] + weights[1] || weights[2] == 0) {
            s = sigma[1];
            u = (u - weights[0]) / weights[1];
        } else {
            s = sigma[2];
            u = (u - (weights[0] + weights[1])) / weights[2];
        }
    }

    u = LightSelection::unitSample(u);
    const float length = tmax - tmin;
    const float cdf = -expm1f(-s * length);
    const float dt = cdf > 0.0f ? -log1pf(-u * cdf) / s : u * length;
    return clamp(tmin + dt, tmin, tmax);
}

// Heuristic for choosing distance sampling over equiangular sampling. Measure optical
// depth over W = min(guide width, clipped length) so a long unlit tail has little effect.
//   x = c * sigma * W,  p = x^2 / (1 + x^2),  alpha = 0.025 + 0.8 * p.
// The empirical c = 0.65 delays the switch to distance sampling in thin fog.
// Use c = 1 for spheres viewed from outside. The 2.5% floor and 82.5% ceiling
// keep both techniques active. These constants affect sampling frequency only.
static float distanceTechniqueProbability(float sigma, float width, float span, float radius, float toCenter) {
    const float scale = fminf(width, span);
    const float x = (radius > 0.0f ? 1.0f : 0.65f) * sigma * scale;
    float p = 1.0f - 1.0f / (1.0f + x*x);
    // Near-camera samples still have a long shadow path to a distant sphere.
    // Cap p at (W / toCenter)^2 to keep sampling near the sphere as the gap grows.
    if (radius > 0.0f && toCenter > scale) {
        const float ratio = scale / toCenter;
        p = fminf(p, ratio * ratio);
    }
    return 0.025f + 0.8f * p;
}

// delta is the distance along the ray to closest approach. Width w sets the
// spread of the guide. begin and end are atan2(t - delta, w) at lo and hi.
struct EquiangularInterval {
    float lo, hi, delta, width;
    float begin, end;

    // For z = t - delta, d(theta)/dt = w / (w^2 + z^2). Divide by the total
    // guide mass, which is end - begin for an ordinary equiangular interval.
    float pdf(float radial, float mass) const {
        // Scale before squaring to avoid overflow for distant lights.
        const float scale = fmaxf(width, fabsf(radial));
        const float x = width / scale, y = radial / scale;
        return (x / (x*x + y*y)) / (mass * scale);
    }

    // Draw theta uniformly, then t = delta + w * tan(theta). When distance sampling
    // supplied t, keep it and evaluate only the competing angular PDF for MIS.
    float sample(bool draw, float u, float& t) const {
        if (draw) {
            // Keep the angular step rounded before adding begin, as in the sphere path.
            const float s = __fmul_rn(u, end - begin);
            t = clamp(delta + width * tanf(begin + s), lo, hi);
        }
        return pdf(t - delta, end - begin);
    }

    // A ray at perpendicular distance D < R from the center cuts a chord of half-length
    // h = sqrt(R^2 - D^2). Use the angular guide outside and a constant density
    // inside for two-sided emission. An outward-only sphere has zero interior mass.
    // Normalize all pieces together by left angle + density * (b-a) + right angle.
    bool sampleSphere(float radius, float chord2, float opticalDepth, bool twoSided,
                      bool draw, float u, float& t, float& pE) const {
        const float h = sqrtf(chord2);
        const float a = clamp(delta - h, lo, hi);
        const float b = clamp(delta + h, lo, hi);
        if (b <= a) {
            pE = sample(draw, u, t);
            return true;
        }

        const float edge = atan2f(h, width);
        const float left = a > lo ? fmaxf(0.0f, -edge - begin) : 0.0f;
        const float right = b < hi ? fmaxf(0.0f, end - edge) : 0.0f;
        // Match the exterior tail w/r^2 to the far-field solid angle pi*R^2/r^2.
        // The same scale maps the interior 4*pi to 4*w/R^2. The empirical divisor
        // 1 + 0.5*sigma*R reduces interior sampling in thick fog when entering from outside.
        const float interior = 4.0f / (1.0f + 0.5f * opticalDepth);
        const float density = twoSided ? interior * (width / radius) / radius : 0.0f;
        const float middle = density * (b - a);
        const float mass = left + middle + right;
        if (!(mass > 0.0f)) {
            // A fully interior one-sided segment contributes nothing. Keep tiny exterior slivers.
            if (a == lo && b == hi) return false;
            pE = sample(draw, u, t);
            return true;
        }

        if (draw) {
            const float s = u * mass;
            if (s >= left && s < left + middle) {
                t = clamp(a + (s - left) / density, a, b);
            } else {
                const bool front = s < left || (b == hi && middle == 0.0f);
                const float angle = front ? begin + s : end - (mass - s);
                t = clamp(delta + width * tanf(angle), lo, hi);
                // Round outward before and after adding delta to stay outside the chord.
                const float outer = nextafterf(h, FLT_MAX);
                t = front ? fminf(t, fmaxf(lo, nextafterf(delta - outer, lo)))
                          : fmaxf(t, fminf(hi, nextafterf(delta + outer, hi)));
            }
        }
        const float radial = t - delta;
        pE = radial * radial <= chord2 ? density / mass : pdf(radial, mass);
        return true;
    }
};

// Choose one fog location before sampling the emitter. With probability alpha use
// the RGB distance proposal, otherwise use the angular guide. Evaluate both at t.
//   line_pdf = alpha * pD(t) + (1 - alpha) * pE(t)  (one-sample balance MIS).
// DirectLighting includes this density once in lightPickProb. The phase function
// is evaluated separately and does not compete with either distance proposal.
static float sampleVolumeLine(const vec3& sigma, float length, float lo, float hi,
                              float delta, float D, float radius, bool twoSided,
                              float u, float& t) {
    const vec3 weights = restrictedDistanceWeights(sigma, length, lo, hi);
    // If closest approach lies outside the clipped interval, add the gap to the nearer end.
    const float offset = fmaxf(0.0f, fmaxf(lo - delta, delta - hi));
    // The empirical R/2 floor prevents a spike on rays through a sphere's center.
    const float width = fmaxf(D, 0.5f * radius);
    // The weighted mean tunes the guide. Transport still uses each RGB extinction.
    const float extinction = dot(sigma, weights);
    // Starting inside uses the general technique split and disables chord damping.
    const float toCenter = delta - lo;
    const float chord2 = (radius - D) * (radius + D);
    const float exteriorRadius = toCenter * toCenter < chord2 ? 0.0f : radius;
    // Use at least one radius for the technique split, capped by the clipped length.
    const float alpha = distanceTechniqueProbability(extinction, fmaxf(width + offset, radius),
                                                      hi - lo, exteriorRadius, toCenter);
    const bool distance = u < alpha;
    const float xi = LightSelection::unitSample(distance ? u / alpha : (u - alpha) / (1.0f - alpha));
    // The incoming full-segment draw conditioned on [lo,hi] already follows pD.
    // On a miss use the remapped xi to draw from pD, preserving the same distribution.
    if (distance && !(t >= lo && t <= hi))
        t = sampleRestrictedDistance(sigma, weights, lo, hi, xi);

    const float begin = atan2f(lo - delta, width);
    const float end = atan2f(hi - delta, width);
    const EquiangularInterval guide{lo, hi, delta, width, begin, end};
    float pE;
    // Use a uniform guide if the angle is undefined or its span is too small for
    // stable endpoint subtraction. The 1e-3 radian cutoff matches sampleEquiAngular.
    if (width <= 0.0f || end - begin <= 1.e-3f) {
        if (!distance) t = clamp(mix(lo, hi, xi), lo, hi);
        pE = 1.0f / (hi - lo);
    } else if (D < radius) {
        if (!guide.sampleSphere(radius, chord2, extinction * exteriorRadius, twoSided, !distance, xi, t, pE))
            return 0.0f;
    } else {
        pE = guide.sample(!distance, xi, t);
    }
    const float pD = restrictedDistancePDF(sigma, weights, lo, hi, t);
    return alpha * pD + (1.0f - alpha) * pE;
}

namespace detail {
    template <typename T> struct is_void {
        static constexpr bool value = false;
    };
    template <> struct is_void<void> {
        static constexpr bool value = true;
    };
}

#ifdef ZENO_SURFACE_SUN
// Aim the receiver leg using the mean interface. Resolve its end against the
// displaced triangles, so a boat above water and a fish below it cast shadows
// along different directions. Ordinary shadow programs still own cutouts.
static __forceinline__ __device__ float bendWaterSun(ShadowPRD& shadow,float3& light) {
    using namespace zeno_water_device;
    const auto world=shadow.origin+params.cam.eye;
    auto remaining=params.water.sunMask;
    float nearest=FLT_MAX;
    float3 underwater{};
    float weight=1.f;
    while(remaining) {
        const unsigned slot=__ffsll(remaining)-1;
        remaining&=remaining-1;
        const auto& s=params.water.objects[slot].interfaceSun;
        if(dot(s.sun,light)<s.cosAngle)continue;
        const auto n=make_float3(s.plane.x,s.plane.y,s.plane.z);
        const float ci=dot(n,light),depth=-dot(n,world)-s.plane.w;
        if(!(ci>.02f && depth>.001f && depth<s.maxDepth))continue;
        const float ct=sqrtf(fmaxf(0.f,1.f-s.eta*s.eta*(1.f-ci*ci)));
        const float distance=depth/ct;
        if(distance>=nearest)continue;
        const float3 ray=s.eta*light+(ct-s.eta*ci)*n;
        const float4 q=make_float4(world+distance*ray,1.f);
        const float x=dot(s.x,q),z=dot(s.z,q);
        if((s.ellipse?x*x+z*z:fmaxf(fabsf(x),fabsf(z)))>1.f)continue;
        nearest=distance;
        underwater=ray;
        // The cached gain measures horizontal flux. Let the actual receiver
        // BSDF supply its own cosine with the underwater direction.
        weight=ci/ct;
    }
    if(nearest==FLT_MAX)return 1.f;
    shadow.airDirection=light;
    shadow.waterLeg=true;
    light=underwater;
    return weight;
}
#endif

template<bool _MIS_, bool CHEAP_BXDF=false, typename TypeEvalBxDF, typename TypeAux = void, typename TypeMnee = void>
static __forceinline__ __device__
void DirectLighting(ShadowPRD& shadowPRD, float3 shadingP, const float3& ray_dir, 
                    TypeEvalBxDF& evalBxDF, TypeAux* taskAux=nullptr, const float3* oppositeOrigin=nullptr,
                    TypeMnee* taskMnee=nullptr) {

    const float3 wo = normalize(-ray_dir);

    float scatterPDF = 1.f;

    auto prd = &shadowPRD;
    const auto selection = params.lightSelection.sample(prd->rndf());
    if (selection.group == LightSelection::Group::None) return;
    float UF = selection.u;

    if (selection.group == LightSelection::Group::Local) {

#if defined(ZENO_NO_LOCAL_LIGHTS)
        return;
#else
        if (params.num_lights == 0u || params.lightTreeSampler == 0u) return;

        auto lightTree = reinterpret_cast<pbrt::LightTreeSampler*>(params.lightTreeSampler);
        if (lightTree == nullptr) return;

        float lightPickProb = selection.pmf;

        const Vector3f& SP = reinterpret_cast<const Vector3f&>(shadingP);
        const Vector3f& SN = reinterpret_cast<const Vector3f&>(shadowPRD.ShadowNormal);

        auto pick = lightTree->sample(UF, SP, SN, shadowPRD.fog_tmax);
        if (pick.prob <= 0.0f) { return; }

        uint lighIdx = min(pick.lightIdx, params.num_lights-1);
        auto& light = params.lights[lighIdx];

        lightPickProb *= pick.prob;
        LightSampleRecord lsr;

        float line_dt = 0.0f;
        float line_pdf = 1.0f;
        const auto* fogExtinction = shadowPRD.fog_extinction;

        if (shadowPRD.fog_tmax > 0) {

            const float side = copysignf(1.0f, pick.sidePMF);
            const float sideProbability = fabsf(pick.sidePMF);
            float t0 = 0;
            float t1 = shadowPRD.fog_tmax;

            float3 lightPos;
            float guideWidth = 0.0f;

            if (zeno::LightShape::Point == light.shape) 
            {
                lightPos = light.point.p;
                // PointIntensity softens the inverse-square peak. An empirical 0.8*r floor
                // broadens the sampling guide near the point without changing its falloff.
                if (light.type == zeno::LightType::Diffuse) guideWidth = 0.8f * light.point.r;
                lightPos -= params.cam.eye;

                if (zeno::LightType::Spot == light.type) {

                    Interval I = intersectCone(shadowPRD.origin, ray_dir, lightPos, light.cone.dir, light.cone.cosFalloffEnd);
                    if (!I.hit) return;
                    
                    t0 = max(I.t_in, 0.0f);
                    t1 = min(I.t_out, shadowPRD.fog_tmax);

                    if (t0 >= t1) return;

                } else if (zeno::LightType::Projector == light.type) {

                    auto spreadU = clamp(light.spreadMajor, 0.001f, 0.999f);
                    auto spreadV = clamp(light.spreadMinor, 0.000f, 0.999f);
                    if (spreadV <= 0) { spreadV = spreadU; }

                    auto angleU = (spreadU * 0.5f * M_PIf);
                    auto angleV = (spreadV * 0.5f * M_PIf);

                    Interval I = intersectPyramid(shadowPRD.origin, ray_dir, lightPos, light.N, light.T, light.B, angleU, angleV);
                    if (!I.hit) return;

                    t0 = max(I.t_in, 0.0f);
                    t1 = min(I.t_out, shadowPRD.fog_tmax);
                }
            }
            else if (zeno::LightShape::Sphere == light.shape) 
            {
                lightPos = light.sphere.center - params.cam.eye;
            }
            else if (zeno::LightShape::Plane == light.shape || zeno::LightShape::Ellipse == light.shape) 
            {
                const auto rect = light.planar.frame(light.N);
                const float3 normal = side * rect.normal;
                
                const float angle = light.type == zeno::LightType::Direction ? 0.0f : light.spreadMajor * 0.5f * M_PIf;
                Interval I = intersectFrustum(shadowPRD.origin, ray_dir, rect.geometry.corner-params.cam.eye,
                    rect.axisX, rect.lenX, rect.axisY, rect.lenY, angle, angle, normal, shadowPRD.fog_tmax);
                if (!I.hit) return;
                t0 = I.t_in;
                t1 = I.t_out;

                let center = rect.center() - params.cam.eye;
                let& axisX = rect.axisX;
                let& axisY = rect.axisY;
                let& lenX = rect.lenX;
                let& lenY = rect.lenY;

                float3 pp[2]; 
                auto& p0 = pp[0];
                auto& p1 = pp[1];
                p0 = shadowPRD.origin + ray_dir * t0;
                p1 = shadowPRD.origin + ray_dir * t1;

                #pragma unroll
                for (char i=0; i<2; ++i)
                {
                    auto& p = pp[i];
                    auto delta = (p - center);
                    auto deltaX = dot(delta, axisX); 
                    auto deltaY = dot(delta, axisY);

                    auto tx = (rect.lenX * 0.5f) / deltaX;
                    auto ty = (rect.lenY * 0.5f) / deltaY;

                    if (!isfinite(tx)) tx = 1e20f;
                    if (!isfinite(ty)) ty = 1e20f;
                    
                    auto tt = fminf(abs(tx), abs(ty));
                    p = center + tt * deltaX * axisX + tt * deltaY * axisY;
                }

                auto scale = fmaxf(lenX, lenY) * 0.5f;
                lightPos = mix(p0, p1, prd->rndf());
                lightPos -= normal * scale;
            } 
            else if (zeno::LightShape::TriMesh == light.shape) {
                lightPos = light.triangle.center() - params.cam.eye;
                // Only a flat, one-sided emitter is dark everywhere behind its plane.
                if (!(light.config & zeno::LightConfigDoubleside) && light.triangle.normalBufferOffset == UINT_MAX &&
                    !light.triangle.clipVolumeRay(shadowPRD.origin, ray_dir, params.cam.eye, 1.0f, t0, t1)) return;
                // A ray through the centroid still sees a finite emitter. Half the
                // equal-area disk radius is a heuristic floor for the angular guide.
                guideWidth = 0.5f * sqrtf(light.triangle.area / M_PIf);
            }

            // An empty selected side contributes zero. Retrying would change its probability.
            if (!(t1 > t0)) return;
            const float lineU = sideProbability < 1.0f ? pick.u : shadowPRD.rndf();
#if 0 // Equiangular-only reference for local lights.
            sampleEquiAngular(shadowPRD.origin, ray_dir, t0, t1, lineU, lightPos, line_dt, line_pdf);
            line_dt = clamp(line_dt, t0, t1); // The uniform fallback can round outside the interval.
#else
            const float delta = dot(lightPos - shadowPRD.origin, ray_dir);
            const float D = fmaxf(guideWidth, length(shadowPRD.origin + delta * ray_dir - lightPos));
            const float radius = light.shape == zeno::LightShape::Sphere && light.type == zeno::LightType::Diffuse
                ? light.sphere.radius : 0.0f;
            line_dt = shadowPRD.fog_dt;
            line_pdf = sampleVolumeLine(*fogExtinction, shadowPRD.fog_tmax, t0, t1,
                delta, D, radius, (light.config & zeno::LightConfigDoubleside) != 0, lineU, line_dt);
#endif
            if (!(line_pdf > 0.0f) || !isfinite(line_pdf)) return;

            shadingP         += ray_dir * line_dt; // wolrd space
            shadowPRD.origin += ray_dir * line_dt; // camera space

            // Both distance proposals share q(side | light). Include it once in the joint PDF.
            lightPickProb *= sideProbability * line_pdf;
            shadowPRD.fog_dt = line_dt;
        }

        const float* iesProfile = reinterpret_cast<const float*>(light.ies);

        if (light.type == zeno::LightType::IES && nullptr != iesProfile) {

            auto radius = (light.shape == zeno::LightShape::Sphere)? light.sphere.radius : 0.0f;
        
            sampleSphereIES(lsr, {}, shadingP, light.cone.p, radius);
            if (lsr.PDF <= 0.0f) return; 

            // IES azimuth runs from T toward B around the full circle. At a pole use plane 0.
            const float x = dot(-lsr.dir, light.T), y = dot(-lsr.dir, light.B);
            float h_angle = (x == 0.0f && y == 0.0f) ? 0.0f : atan2f(y, x);
            if (h_angle < 0.0f) h_angle += 2.0f * M_PIf;
            const float v_angle = atan2f(sqrtf(x*x + y*y), dot(-lsr.dir, light.N));

            auto intensity = sampleIES(iesProfile, h_angle, v_angle);
            if (intensity <= 0.0f) return;
            lsr.intensity *= intensity;
        } 
        else if (light.type == zeno::LightType::Spot) {

            light.cone.sample(&lsr, {0,0}, shadingP);
            lsr.isDelta = true;
            
            if (lsr.PDF <= 0.0f || lsr.intensity <= 0) { return; }

            auto n_len = dot(-lsr.dir, light.N);
            auto t_len = dot(-lsr.dir, light.T);
            auto b_len = dot(-lsr.dir, light.B);

            auto tanU = t_len / n_len;
            auto tanV = b_len / n_len;

            auto hfov = tanf(light.spreadMajor * 0.5f * M_PIf);
            if (fabsf(tanU) > hfov || fabsf(tanV) > hfov) {return;}
            lsr.uv = 0.5f + 0.5f * float2 { tanU/hfov, tanV/hfov };
        }
        else if (light.type == zeno::LightType::Projector) {

            light.point.SampleAsLight(&lsr, {}, shadingP);
            if (lsr.PDF <= 0.0f) return;
            lsr.isDelta = true;

            auto n_len = dot(-lsr.dir, light.N);
            auto t_len = dot(-lsr.dir, light.T);
            auto b_len = dot(-lsr.dir, light.B);

            if (n_len <= 0) {return;}

            auto d = n_len * lsr.dist;
            lsr.intensity = PointIntensity(d * d, d, 1.0f);

            auto tanU = t_len / n_len;
            auto tanV = b_len / n_len;

            auto spreadU = clamp(light.spreadMajor, 0.001f, 0.999f);
            auto spreadV = clamp(light.spreadMinor, 0.000f, 0.999f);
            if (spreadV <= 0) { spreadV = spreadU; }

            auto Ufov = tanf(spreadU * 0.5f * M_PIf);
            auto Vfov = tanf(spreadV * 0.5f * M_PIf);
            
            if (fabsf(tanU) > Ufov || fabsf(tanV) > Vfov) {return;}
            lsr.uv = 0.5f + 0.5f * float2 { tanU/Ufov, tanV/Vfov };
        }
        else if(light.shape == zeno::LightShape::Point) {
            light.point.SampleAsLight(&lsr, {}, shadingP);
            if (lsr.PDF <= 0.0f) return;
        }
        else if (light.type == zeno::LightType::Direction) {

            bool valid = false;
            switch (light.shape) {
                case zeno::LightShape::Plane:
                case zeno::LightShape::Ellipse: {
                    auto frame=light.planar.frame(light.N);
                    if (light.config & zeno::LightConfigDoubleside) {
                        // Fog already selected a side before clipping. A surface determines its own side.
                        const float side = shadowPRD.fog_tmax > 0 ? pick.sidePMF : dot(shadingP-light.planar.corner, light.N);
                        if (side < 0) frame.normal = -light.N;
                    }
                    valid = light.shape==zeno::LightShape::Ellipse ?
                        EllipseShape{frame}.hitAsLight(&lsr,shadingP,-frame.normal) :
                        RectShape{frame}.hitAsLight(&lsr,shadingP,-frame.normal);
                    break;
                }
                case zeno::LightShape::Sphere: {
                    auto dir = normalize(light.sphere.center - shadingP);
                    valid = light.sphere.hitAsLight(&lsr, shadingP, dir); 
                    if (valid) {
                        cihouSphereLightUV(lsr, light);
                        lsr.intensity *= 1.0f / (lsr.dist * lsr.dist); 
                    }
                    break;
                }
                default: return;
            }
            if (!valid) { return; }

            // A planar beam carries the diffuse hemisphere's integrated power per side.
            lsr.intensity *= light.shape == zeno::LightShape::Sphere ? 2.0f * M_PIf : M_PIf;
            lsr.PDF = 1.0f;
            lsr.NoL = 1.0f;
            lsr.isDelta = true;

        } else { // Diffuse

            float2 uu = prd->rnd2f();

            switch (light.shape) {
                case zeno::LightShape::Plane: {

                    const auto frame=light.planar.frame(light.N);
                    RectShape{frame}.SampleWithSpread(&lsr,uu,shadingP,light.spreadMajor);
                    if (!(lsr.PDF > 0.0f)) return;
                    break;
                }
                case zeno::LightShape::Ellipse: { 
                    const auto frame=light.planar.frame(light.N);
                    EllipseShape{frame}.SampleWithSpread(&lsr, uu, shadingP, light.spreadMajor);
                    if (!(lsr.PDF > 0.0f)) return;
                    break;
                }   
                case zeno::LightShape::Sphere: {
                    light.sphere.SampleAsLight(&lsr, uu, shadingP, light.spreadMajor);
                    if (lsr.PDF <= 0.0f) return;
                    cihouSphereLightUV(lsr, light);
                    break; 
                }   
                case zeno::LightShape::TriMesh: {
                    float3* normalBuffer = reinterpret_cast<float3*>(params.triangleLightNormalBuffer);
                    float2* coordsBuffer = reinterpret_cast<float2*>(params.triangleLightCoordsBuffer);
                    // Homogeneous fog uses ShadowNormal for the tree's ray direction.
                    const float3 shadingN = fogExtinction ? make_float3(0.0f) : shadowPRD.ShadowNormal;
                    light.triangle.SampleAsLight(&lsr, uu, shadingP, shadingN, normalBuffer, coordsBuffer);
                    if (lsr.PDF <= 0.0f) return;
                    break;
                }
                default: break;
            }

            if (light.spreadMajor < 1.0f && light.spreadNormalize != 0.0f) {

                lsr.intensity *= light_spread_attenuation(lsr, light);
            }
        }

        lsr.p -= params.cam.eye;
        if (oppositeOrigin && dot(lsr.dir, shadowPRD.ShadowNormal) < 0.f)
            shadowPRD.origin = *oppositeOrigin;
        lsr.dist = length(lsr.p - shadowPRD.origin);

        if (!cihouMaxDistanceContinue(lsr, light)) { return; }
        
        const auto rgba = cihouLightEmission(lsr, light, max(prd->depth, 1));
        float3 emission = *(float3*)&rgba;
        lsr.PDF *= lightPickProb;

        if (light.config & zeno::LightConfigDoubleside) {
            lsr.NoL = abs(lsr.NoL);
        }
        if (light.falloffExponent != 2.0f) {
            lsr.intensity *= powf(lsr.dist, 2.0f-light.falloffExponent);
        }
        emission *= lsr.intensity;
        if (sum(emission)==0) return;

        // A valid joint PDF can be tiny when the tree rarely selects this light.
        if (lsr.NoL > _FLT_EPL_ && LightSelection::positiveFinite(lsr.PDF)) {

            shadowPRD.lightIdx = lighIdx;
            shadowPRD.maxDistance = lsr.dist;

            if constexpr (!detail::is_void<TypeMnee>::value) {
                if (taskMnee != nullptr) {
                    float3 mneeRadiance = {};
                    float3 mneeIllumination = {};
                    const bool fixedDirection = light.type == zeno::LightType::Direction;
                    const bool doubleSided = (light.config & zeno::LightConfigDoubleside) != 0;
                    if ((*taskMnee)(lsr, emission, fixedDirection, doubleSided, mneeRadiance, mneeIllumination)) {
                        prd->radiance += mneeRadiance;
                        if constexpr (!detail::is_void<TypeAux>::value) {
                            (*taskAux)(mneeIllumination);
                        }
                        return;
                    }
                }
            }
            
            traceOcclusion(params.handle, shadowPRD.origin, lsr.dir, 0, lsr.dist, &shadowPRD, ~LightMatMask & EverythingMask);
            
            const auto& light_attenuation = shadowPRD.attanuation;
            if (lengthSquared(shadowPRD.attanuation)==0) return;
            auto bxdf_value = evalBxDF(lsr.dir, wo, scatterPDF);
            auto misWeight = 1.0f;

            if constexpr(_MIS_) {
                // Homogeneous local-light distance MIS is already in line_pdf.
                if (fogExtinction == nullptr && !light.isDeltaLight() && !lsr.isDelta) {
                    misWeight = BRDFBasics::PowerHeuristic(lsr.PDF, scatterPDF);
                }
            }
                misWeight = misWeight / lsr.PDF;
                if (!isfinite(misWeight)) return;

                float3 radianceNoShadow = emission * bxdf_value;
                radianceNoShadow *= misWeight;

                if constexpr (!detail::is_void<TypeAux>::value) {
                    auto tmp = light_attenuation * misWeight;
                    (*taskAux)(emission * tmp);
                }// TypeAux

                prd->radiance += radianceNoShadow * light_attenuation; // with shadow
        } 
    
#endif
    }
    else{
        auto dlights = reinterpret_cast<const DistantLightList*>(params.dlights_ptr);
        auto plights = reinterpret_cast<const PortalLightList*>(params.plights_ptr);

        if (shadowPRD.fog_tmax > 0) {
            shadingP         += ray_dir * shadowPRD.fog_dt; // wolrd space
            shadowPRD.origin += ray_dir * shadowPRD.fog_dt; // camera space
        }

        LightSampleRecord lsr;
        lsr.dist = FLT_MAX;
        lsr.PDF = 0.0f;
        float3 lcolor;

        if (selection.group == LightSelection::Group::Distant) {
            const auto pick = LightSelection::sampleCDF(dlights->cdf, int(dlights->COUNT()), UF);
            if (pick.index < 0) return;
            auto& dlight = dlights->list[pick.index];
            auto dlight_dir = reinterpret_cast<vec3&>(dlight.direction);
            if (dlight.intensity <= 0) return;

            lsr.dir = BRDFBasics::halfPlaneSample(prd->seed, dlight_dir, dlight.angle/180.0f);
            // halfPlaneSample uses GGX with alpha = (angle/180)^2. Match
            // its median tangent to a uniform disk, in radians for small suns.
            const float extent=dlight.angle/180.f;
            shadowPRD.sunRadius=1.41421356f*extent*extent;
            lsr.PDF = pick.pmf;
            lsr.intensity = dlight.intensity;
            lcolor = dlight.color;
        }
        else if (selection.group == LightSelection::Group::Portal) {
            const auto pick = LightSelection::sampleCDF(plights->cdf, int(plights->COUNT()), UF);
            if (pick.index < 0) return;
            const auto plight = &plights->list[pick.index];

            float2 uu = prd->rnd2f();
            
            plight->sample(lsr, reinterpret_cast<const Vector3f&>(shadingP), uu, lcolor);
            // Portal images contain unscaled HDR texels; match live sky energy.
            lsr.intensity = params.sky_strength;
            
            lsr.PDF *= pick.pmf;
            if (lsr.PDF <= 0) return;
                //auto suv = sphereUV(lsr.dir, true);
                //color = (vec3)texture2D(params.sky_texture, vec2(suv.x, suv.y));
        } 
        else { // SKY
            shadowPRD.sunRadius=params.skySunRadius;
            float2 skyuv = {};
            float envpdf = 1.0f;
            if(prd->samplerPixel!=0xffffffffu) {
                const float choice=prd->rndf();const auto uv=prd->rnd2f();
                lsr.dir=ImportanceSampleEnv(params.skycdf,params.sky_start,params.skynx,params.skyny,choice,envpdf,skyuv,uv.x,uv.y);
            } else {
                lsr.dir = ImportanceSampleEnv(params.skycdf, params.sky_start, params.skynx, params.skyny,
                                                rnd(prd->seed), envpdf, skyuv, prd->rndf(), prd->rndf());
            }
            lcolor = sampleSkyTexture(skyuv, 100, 0, lsr.PDF);
            
            if (lsr.PDF <= 0.0f) { return; }
            lsr.intensity = 1.0f;
        }

        // Store the complete sampling density, just like the local-light path.
        // MNEE and direct-light MIS must see group PMF * conditional density.
        lsr.PDF *= selection.pmf;
        if (!LightSelection::positiveFinite(lsr.PDF)) return;
        float3 bxdf_value {};
        if constexpr (CHEAP_BXDF) {
            bxdf_value = evalBxDF(lsr.dir, wo, scatterPDF);
            if (bxdf_value.x<=0 && bxdf_value.y<=0 && bxdf_value.z<=0) return;
        }
        
        float3 illum = lcolor * lsr.intensity;

        if constexpr (!detail::is_void<TypeMnee>::value) {
            if (taskMnee != nullptr) {
                float3 mneeRadiance = {};
                float3 mneeIllumination = {};
                if ((*taskMnee)(lsr, illum, true, true, mneeRadiance, mneeIllumination)) {
                    prd->radiance += mneeRadiance;
                    if constexpr (!detail::is_void<TypeAux>::value) {
                        (*taskAux)(mneeIllumination);
                    }
                    return;
                }
            }
        }

        shadowPRD.attanuation = vec3(1.0);
        shadowPRD.maxDistance = FLT_MAX;
#ifndef ZENO_WATER_ONLY
        // A wave shadowing another wave is not an underwater receiver.
        shadowPRD.sunCandidate = selection.group == LightSelection::Group::Distant ||
                                 selection.group == LightSelection::Group::Environment;
#endif
        if (oppositeOrigin && dot(lsr.dir, shadowPRD.ShadowNormal) < 0.f)
            shadowPRD.origin = *oppositeOrigin;
#ifdef ZENO_SURFACE_SUN
        float gain=1.f;
        if(shadowPRD.sunCandidate && params.water.sunMask && shadowPRD.fog_tmax<=0.f)
            gain=bendWaterSun(shadowPRD,lsr.dir);
        traceOcclusion<true>(params.handle,shadowPRD.origin,lsr.dir,0,FLT_MAX,
                             &shadowPRD,~LightMatMask & EverythingMask);
        if(shadowPRD.waterLeg)shadowPRD.attanuation*=gain;
        else if(gain!=1.f)lsr.dir=shadowPRD.airDirection;
#else
        traceOcclusion(params.handle,shadowPRD.origin,lsr.dir,0,FLT_MAX,
                       &shadowPRD,~LightMatMask & EverythingMask);
#endif
        if (lengthSquared(shadowPRD.attanuation)==0) return;

        if constexpr (!CHEAP_BXDF) {
            bxdf_value = evalBxDF(lsr.dir, wo, scatterPDF);
            if (bxdf_value.x<=0 && bxdf_value.y<=0 && bxdf_value.z<=0) return;
        }
        float tmp = 1.0f / lsr.PDF;
        if constexpr (_MIS_) {
            // Only HDR emission has a matching BSDF-hit estimator in the miss
            // shader. Distant and baked portal lights are currently NEE-only;
            // assigning them a competing BSDF PDF would discard energy.
            if (selection.group == LightSelection::Group::Environment) {
                tmp *= BRDFBasics::BalanceHeuristic(lsr.PDF, scatterPDF);
            }
        }
        float3 radianceNoShadow = illum * tmp * bxdf_value;

        if constexpr (!detail::is_void<TypeAux>::value) {
            (*taskAux)(illum * tmp * shadowPRD.attanuation);
        }// TypeAux
        
        prd->radiance += radianceNoShadow * shadowPRD.attanuation; // with shadow
    }
};
