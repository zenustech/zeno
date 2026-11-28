#pragma once
#include <vector_types.h>
#ifndef __CUDACC_RTC__
#include <cmath>
#endif

#ifdef __CUDACC__
#define ZENO_DLSS_REFLECTANCE_HD __host__ __device__
#else
#define ZENO_DLSS_REFLECTANCE_HD
#endif

// Match SampleDisney3's opaque specular lobe. Its dielectric F0 is untinted
// 0.04 * specular, independently of the older Disney closures in this engine.
ZENO_DLSS_REFLECTANCE_HD inline float3 dlssDisneySpecularF0(float3 base, float metallic, float specular)
{
    const float m = fminf(fmaxf(metallic, 0.f), 1.f);
    const float d = .04f * fmaxf(specular, 0.f) * (1.f - m);
    return {fminf(fmaxf(d + m * base.x, 0.f), 1.f),
            fminf(fmaxf(d + m * base.y, 0.f), 1.f),
            fminf(fmaxf(d + m * base.z, 0.f), 1.f)};
}

// Directional hemispherical GGX reflectance, using the rational fit from
// Ray Tracing Gems chapter 32 / NVIDIA's DLSS-RR integration guide, section 4.2.1:
// https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md
// The fit takes microfacet alpha; the renderer stores perceptual roughness.
ZENO_DLSS_REFLECTANCE_HD inline float3 dlssSpecularAlbedo(float3 f0, float roughness, float noV)
{
    const float n = fminf(fabsf(noV), 1.f), n2 = n*n, n3 = n2*n;
    const float r = fminf(fmaxf(roughness, 0.f), 1.f), a = r*r, a3 = a*a*a;
    float bias = ((.99044f - 1.28514f*n) + a*(1.29678f - .755907f*n)) /
        ((1.f + 2.92338f*n + 59.4188f*n3) + a*(20.3225f - 27.0302f*n + 222.592f*n3) +
         a3*(121.563f + 626.13f*n + 316.627f*n3));
    const float scale = fmaxf(0.f, ((.0365463f + 3.32707f*n) + a*(9.0632f - 9.04756f*n)) /
        ((1.f + 3.59685f*n2 - 1.36772f*n3) + a*(9.04401f - 16.3174f*n2 + 9.22949f*n3) +
         a3*(5.56589f + 19.7886f*n2 - 20.2123f*n3)));
    bias = fmaxf(bias, 0.f) * fminf(fmaxf(f0.y * 50.f, 0.f), 1.f);
    return {fminf(f0.x*scale + bias, 1.f), fminf(f0.y*scale + bias, 1.f), fminf(f0.z*scale + bias, 1.f)};
}

struct DlssMaterialGuide
{
    float3 diffuse, specular;
    float roughness;
};

// Guide representation only: preserve the rendered BSDF and the OptiX guides.
// Diffuse closures have roughness 1; glossy closures contribute their own
// perceptual roughness. Rough glossy energy transitions into the diffuse guide.
ZENO_DLSS_REFLECTANCE_HD inline DlssMaterialGuide dlssMaterialGuide(float3 diffuse, float3 specular,
                                                                   float roughness)
{
    const float d = (diffuse.x+diffuse.y+diffuse.z)/3.f;
    const float s = (specular.x+specular.y+specular.z)/3.f;
    const float r = fminf(fmaxf(roughness,0.f),1.f);
    const float weightedRoughness = d+s>0.f ? (d+s*r)/(d+s) : r;
    const float u = fminf(r*r/.15f,1.f);
    const float weight = u*u*(3.f-2.f*u);
    diffuse = {fminf(fmaxf(diffuse.x+weight*specular.x,0.f),1.f),
               fminf(fmaxf(diffuse.y+weight*specular.y,0.f),1.f),
               fminf(fmaxf(diffuse.z+weight*specular.z,0.f),1.f)};
    return {{diffuse.x/(1.f+diffuse.x),diffuse.y/(1.f+diffuse.y),diffuse.z/(1.f+diffuse.z)},
            {specular.x*(1.f-weight),specular.y*(1.f-weight),specular.z*(1.f-weight)},
            weightedRoughness};
}

#undef ZENO_DLSS_REFLECTANCE_HD
