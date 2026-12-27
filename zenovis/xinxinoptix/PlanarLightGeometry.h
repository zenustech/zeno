#pragma once

#include <Sampling.h>
#include <LightBounds.h>

struct PlanarLightFrame;

// CUDA fast tanf loses about 1% of the radius at spread 1e-5.
// For half-angles up to 0.01 radians the cubic's relative error is below 2e-9.
inline float planarSpreadTangent(float angle) {
    return angle < 0.01f ? angle * (1.0f + angle * angle / 3.0f) : tanf(angle);
}

// Canonical FP32 geometry used by both the GAS and planar-light algorithms.
// Rectangle/ellipse identity belongs to GenericLight::shape.
struct PlanarLightGeometry {
    float3 corner;
    float3 edgeX;
    float3 edgeY;

    float3 center() const {
        return corner + edgeX * 0.5f + edgeY * 0.5f;
    }

    float3 point(const float2& uv) const {
        return corner + edgeX * uv.x + edgeY * uv.y;
    }

    PlanarLightFrame frame(const float3& emissionNormal) const;

    pbrt::Bounds3f bounds() const {
        float3 pmin=corner, pmax=corner;
        const float3 corners[3]={corner+edgeX,corner+edgeY,corner+edgeX+edgeY};
        for (int i=0;i<3;++i) {
            pmin=fminf(pmin,corners[i]);
            pmax=fmaxf(pmax,corners[i]);
        }
        pbrt::Bounds3f result;
        result.pMin=reinterpret_cast<const Vector3f&>(pmin);
        result.pMax=reinterpret_cast<const Vector3f&>(pmax);
        return result;
    }
};

// Decoded once for an operation, then shared by the independent shape views.
// The existing FP32 light normal preserves emission orientation, including flips.
struct PlanarLightFrame {
    const PlanarLightGeometry& geometry;
    float3 axisX; float lenX;
    float3 axisY; float lenY;
    float3 normal;

    float3 center() const { return geometry.center(); }
    float Area() const { return lenX*lenY; }

    bool hitAsLight(LightSampleRecord* lsr, const float3& rayOrigin, const float3& rayDirection) const {
        const float denom=dot(normal,-rayDirection);
        if (denom<=__FLT_DENORM_MIN__) return false;
        const float t=dot(normal,rayOrigin-geometry.corner)/denom;
        if (!(t>0)) return false;
        float3 p=rayOrigin+rayDirection*t;
        p-=normal*dot(normal,p-geometry.corner);
        const float3 delta=p-geometry.corner;
        const float x=dot(delta,axisX), y=dot(delta,axisY);
        if (x<0 || x>lenX || y<0 || y>lenY) return false;
        lsr->uv=make_float2(x/lenX,y/lenY);
        lsr->p=p; lsr->PDF=1.0f; lsr->n=normal; lsr->NoL=denom;
        lsr->dir=rayDirection; lsr->dist=length(p-rayOrigin);
        return true;
    }

    pbrt::LightBounds BoundAsLight(float phi, float area, float spread, bool doubleSided) const {
        const float cosTheta_e=clamp(cosf(spread*M_PIf*0.5f),0.0f,1.0f);
        return pbrt::LightBounds(geometry.bounds(),reinterpret_cast<const Vector3f&>(normal),
            phi*M_PIf*area*(doubleSided?2.0f:1.0f),1,cosTheta_e,doubleSided,true);
    }
};

inline PlanarLightFrame PlanarLightGeometry::frame(const float3& emissionNormal) const {
    const float lenX=length(edgeX), lenY=length(edgeY);
    return {*this,lenX>0 ? edgeX/lenX : make_float3(0),lenX,
                  lenY>0 ? edgeY/lenY : make_float3(0),lenY,emissionNormal};
}

static_assert(sizeof(PlanarLightGeometry)==36,"Planar-light storage must contain exactly three FP32 vectors");
#ifndef __CUDACC_RTC__
#include <cstddef>
#include <type_traits>
static_assert(std::is_standard_layout<PlanarLightGeometry>::value &&
              std::is_trivially_copyable<PlanarLightGeometry>::value &&
              offsetof(PlanarLightGeometry,corner)==0 &&
              offsetof(PlanarLightGeometry,edgeX)==12 && offsetof(PlanarLightGeometry,edgeY)==24,
              "Planar-light host/device storage layout changed");
#endif
