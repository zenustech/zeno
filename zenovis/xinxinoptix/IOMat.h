#pragma once

#include "Sampling.h"
#include "zxxglslvec.h"
#include <cuda_fp16.h>
#include <optix_device.h>
#include <zeno/types/AlternativeAttribute.h>

// Keep the callable return value compact without changing arithmetic in the BSDF.
// CUDA half and half3 operators would also evaluate expressions at half precision.
struct MatOutput {
    struct Scalar {
        __half value;
        __forceinline__ __device__ Scalar& operator=(float v) {
            value = __float2half_rn(v);
            return *this;
        }
        __forceinline__ __device__ operator float() const { return __half2float(value); }
    };

    struct Color {
        Scalar x, y, z;
        __forceinline__ __device__ Color& operator=(vec3 v) {
            x = v.x;
            y = v.y;
            z = v.z;
            return *this;
        }
        __forceinline__ __device__ operator vec3() const { return vec3(x, y, z); }
    };

    // Keep path selection, distance, normal and HDR emission in full precision.
    float roughness;
    float opacity;
    float ior;
    float clearcoatIOR;
    float specTrans;
    float transTintDepth;
    vec3 sssParam;
    float scatterDistance;
    float shadowTerminatorOffset;
    vec3 nrm;
    vec3 emission;

    Color basecolor;
    Scalar anisotropic;
    Scalar anisoRotation;
    Scalar metallic;
    Scalar specular;
    Scalar specularTint;
    Scalar sheen;
    Scalar sheenTint;
    Scalar clearcoat;
    Scalar clearcoatRoughness;
    Scalar F0;
    Color transColor;
    Color transTint;
    Scalar diffraction;
    Color diffractColor;
    Scalar subsurface;
    Color sssColor;
    Scalar smoothness;
    Scalar hair_rough2;
    Scalar m0_rough;
    // Imported glTF has a colored dielectric F0 independent of the base color.
    Color specularColor{{1.f}, {1.f}, {1.f}};

    bool sssFxiedRadius : 1;
    bool importedFresnel : 1;
    bool flatness : 1;
    bool shadowReceiver : 1;
    bool emissionOnly : 1;
    bool isHair : 1;
    bool scatterStep : 1;
    bool doubleSide : 1;
    bool thin : 1;
    };
static_assert(sizeof(MatOutput) == 136, "Material callable return layout");

__forceinline__ float3 transformPoint(float3 p, const float4* matrix) {
    const auto& m0 = *(matrix+0);
    const auto& m1 = *(matrix+1);
    const auto& m2 = *(matrix+2);
    return optix_impl::optixTransformPoint(m0, m1, m2, p);
}

__forceinline__ float3 transformVector(float3 v, const float4* matrix) {
    const auto& m0 = *(matrix+0);
    const auto& m1 = *(matrix+1);
    const auto& m2 = *(matrix+2);
    return optix_impl::optixTransformVector(m0, m1, m2, v);
}

__forceinline__ float3 transformNormal(float3 n, const float4* matrix) {
    const auto& m0 = *(matrix+0);
    const auto& m1 = *(matrix+1);
    const auto& m2 = *(matrix+2);
    return optix_impl::optixTransformNormal(m0, m1, m2, n);
}

struct MatInput {
    OptixPrimitiveType ptype;
    float waterFoam=0.f;
    uint64_t gas;
    uint32_t sbtIdx;
    
    uint32_t priIdx;
    uint32_t instId;
    uint32_t instIdx;

    vec3 ray;
    vec3 pOffset = vec3(0);
    int depth;

    uint32_t seed;

    float3 objPos;
    float3 objNorm;
    float3 wldPos;
    float3 wldNorm;

    float2 barys2;
    float3* vertices;
    uint3 vertex_idx;
    float waterBubbles=0.f;
    // Optional corner UVs for procedural triangles without mesh GAS metadata.
    const float2* triangleUVs=nullptr;

    float4 objectToWorld[3];
    float4 worldToObject[3];

    __forceinline__ auto getGasPointer() const {
        return (void**)optixGetGASPointerFromHandle(gas);
    }

    float rayLength;
    bool isBackFace  : 1;
    bool isShadowRay : 1;
    bool proceduralTriangle : 1;
    
    vec3 reflectance;

    vec3 N;
    vec3 T;
    vec3 B;

    // Non-mesh primitives have no alternative mesh buffers. Default getters
    // return the same cached world-space directions exposed by ShaderInputAttr.
    inline vec3 nrm(unsigned alter=0) const { return alter ? vec3{} : N; }
    inline vec3 tang(unsigned alter=0) const { return alter ? vec3{} : T; }

    vec3 V;
    vec3 fresnel;
};

struct TriangleInput : MatInput {

    __forceinline__ float3 barys() const {
        return { 1.0f-barys2.x-barys2.y, barys2.x, barys2.y };
    }

    inline vec3 interpNorm(float smooth=1.0f) const {
        if(proceduralTriangle)return smooth==0.f?vec3(wldNorm):N;
        let gas_ptr = getGasPointer();
        let nrm_ptr = reinterpret_cast<const ushort3*>(*(gas_ptr-4) );
        if (nrm_ptr == nullptr) { return wldNorm; }

        float3 n0, n1, n2;
        if (0.0f == smooth) {
            n0 = n1 = n2 = objNorm; 
        } else {
            n0 = decodeHalf( nrm_ptr[ vertex_idx.x ] );
            n1 = decodeHalf( nrm_ptr[ vertex_idx.y ] );
            n2 = decodeHalf( nrm_ptr[ vertex_idx.z ] );
            if (1.0f > smooth) {
                n0 = dot(n0, objNorm)>(1-smooth)?n0:objNorm;
                n1 = dot(n1, objNorm)>(1-smooth)?n1:objNorm;
                n2 = dot(n2, objNorm)>(1-smooth)?n2:objNorm;
            }
        }

        auto tmp = interp(barys2, n0, n1, n2);
        if (tmp.x==0 && tmp.y==0 && tmp.z==0) return wldNorm;
        tmp = transformNormal(tmp, worldToObject);
        return normalize(tmp);
    }

    inline vec3 interpTang() const {
        if(proceduralTriangle)return T;
        let gas_ptr = getGasPointer();
        let tan_ptr = reinterpret_cast<const ushort3*>(*(gas_ptr-5) );
        if (tan_ptr == nullptr) { return {}; }

        auto t0 = decodeHalf( tan_ptr[ vertex_idx.x ] );
        auto t1 = decodeHalf( tan_ptr[ vertex_idx.y ] );
        auto t2 = decodeHalf( tan_ptr[ vertex_idx.z ] );

        auto tmp = interp(barys2, t0, t1, t2);
        if (tmp.x==0 && tmp.y==0 && tmp.z==0) return {};
        tmp = transformNormal(tmp, worldToObject);
        return normalize(tmp);
    }

    inline const float2* uvPtr() const {
        if(proceduralTriangle)return triangleUVs;
        let gas_ptr = getGasPointer();
        let uv_ptr  = reinterpret_cast<const float2*>( *(gas_ptr-2) );
        return uv_ptr;
    }
    
    template<class T, zeno::MeshAttributeScalar Scalar=zeno::MeshAttributeScalar::Float32>
    inline bool attributeValues(zeno::MeshAttributeSemantic semantic, unsigned alter,T &v0,T &v1,T &v2) const {
        if(proceduralTriangle || !alter || alter>zeno::MeshAttributeAlterCount) return false;
        const auto gas_ptr=getGasPointer();
        const auto semanticIndex=unsigned(semantic);
        if(semanticIndex>=unsigned(zeno::MeshAttributeSemantic::Count)) return false;
        const auto mask=unsigned(reinterpret_cast<unsigned long long>(*(gas_ptr-8)));
        const auto views=reinterpret_cast<const zeno::AlternativeAttributeView*>(*(gas_ptr-7));
        const auto bit=1u<<(semanticIndex*zeno::MeshAttributeAlterCount+alter-1);
        if(!views || !(mask&bit)) return false;
        const auto view=views[__popc(mask&(bit-1u))];
        if(!view.values || view.elementSize!=sizeof(T) || view.scalar!=Scalar) return false;
        const auto values=reinterpret_cast<const T*>(view.values);
        if(view.domain==zeno::MeshAttributeDomain::Face) {
            if(priIdx>=view.count) return false;
            v0=v1=v2=values[priIdx]; return true;
        }
        uint3 ids=vertex_idx;
        if(view.domain==zeno::MeshAttributeDomain::Corner) {
            if(priIdx>=view.count/3) return false;
            ids={3*priIdx,3*priIdx+1,3*priIdx+2};
        }
        if(ids.x>=view.count || ids.y>=view.count || ids.z>=view.count) return false;
        v0=values[ids.x]; v1=values[ids.y]; v2=values[ids.z]; return true;
    }

    inline vec3 uv(unsigned alter=0) const {
        if(alter) {
            float2 a, b, c;
            if(!attributeValues(zeno::MeshAttributeSemantic::UV, alter, a, b, c)) return {};
            const auto tmp = interp(barys2, a, b, c); return {tmp.x, tmp.y, 0};
        }

        const auto uv_ptr=uvPtr();
        if (uv_ptr == nullptr) { return {}; }

        const auto& uv0 = uv_ptr[ vertex_idx.x ];
        const auto& uv1 = uv_ptr[ vertex_idx.y ];
        const auto& uv2 = uv_ptr[ vertex_idx.z ];

        auto tmp = interp(barys2, uv0, uv1, uv2);
        return {tmp.x, tmp.y, 0.0f};
    }
    inline vec3 nrm(unsigned alter=0) const {
        if(!alter) return N;
        float3 a, b, c;
        if(!attributeValues(zeno::MeshAttributeSemantic::Normal, alter, a, b, c)) return {};
        auto value=transformNormal(interp(barys2, a, b, c), worldToObject);
        const auto length2=dot(value, value);
        if(!(length2>0.0f) || !isfinite(length2)) return {};
        return normalize(value);
    }
    inline vec3 tang(unsigned alter=0) const {
        if(!alter) return T;
        float3 a, b, c;
        if(!attributeValues(zeno::MeshAttributeSemantic::Tangent, alter, a, b, c)) return {};
        // Tangents are vectors: use the forward transform, including under
        // nonuniform scale. The legacy default tangent path is unchanged.
        auto value=transformVector(interp(barys2, a, b, c), objectToWorld);
        const auto length2=dot(value, value);
        if(!(length2>0.0f) || !isfinite(length2)) return {};
        return normalize(value);
    }
    inline vec3 clr(unsigned alter=0) const {
        if(alter) {
            float3 a, b, c;
            if(!attributeValues(zeno::MeshAttributeSemantic::Color, alter, a, b, c)) return {};
            return interp(barys2, a, b, c);
        }
        if(proceduralTriangle)return {};
        let gas_ptr = getGasPointer();
        let clr_ptr = reinterpret_cast<const ushort3*>(*(gas_ptr-3) );
        if (clr_ptr == nullptr) { return {}; }

        auto clr0 = decodeHalf( clr_ptr[ vertex_idx.x ] );
        auto clr1 = decodeHalf( clr_ptr[ vertex_idx.y ] );
        auto clr2 = decodeHalf( clr_ptr[ vertex_idx.z ] );

        return interp(barys2, clr0, clr1, clr2);
    }
    
    inline float area(bool local=false) const {
        auto e0 = vertices[1] - vertices[0];
        auto e1 = vertices[2] - vertices[0];

        if (!local) {
            e0 = transformVector(e0, objectToWorld);
            e1 = transformVector(e1, objectToWorld);
        }
        return 0.5f*length(cross(e0,e1));
    }
    inline float3 els(bool local=false) const {
        auto e0 = vertices[1] - vertices[0];
        auto e1 = vertices[2] - vertices[1];
        auto e2 = vertices[0] - vertices[2];

        if (!local) {
            e0 = transformVector(e0, objectToWorld);
            e1 = transformVector(e1, objectToWorld);
            e2 = transformVector(e2, objectToWorld);
        }
        auto res = vec3(length(e0), length(e1), length(e2));
        res = area(local) / (res+0.000001);
        return res;
    }
};

struct SphereInput : MatInput {

    inline vec3 interpNorm(float smooth=0.0f) const {
        return wldNorm;
    }
    inline vec3 interpTang() const {
        return {};
    }
    inline vec3 uv(unsigned alter=0) const {
        return sphereUV(objNorm, false);
    }
    __forceinline__ float3 barys() const {
        return uv();
    }
    inline vec3 clr(unsigned alter=0) const {
        if(alter) return {};
        let gas_ptr = getGasPointer();
        let clr_ptr = (float3*)( *(gas_ptr-1) );
        if (clr_ptr == nullptr) return {0,0,0};
        return clr_ptr[priIdx]; 
    }
    inline float area(bool local=false) const {
        return 0.0f;
    }
    inline float3 els(bool local=false) const {
        return {};
    }
};

struct CurveInput : MatInput {

    inline vec3 interpNorm(float smooth=0.0f) const {
        return N;
    }
    inline vec3 interpTang() const {
        return T;
    }
    inline vec3 uv(unsigned alter=0) const {
        return {barys2.x, barys2.y, 0.0};
    }
    __forceinline__ float3 barys() const {
        return uv();
    }
    inline vec3 clr(unsigned alter=0) const {
        return {}; 
    }
    inline float area(bool local=false) const {
        return 0.0f;
    }
    inline float3 els(bool local=false) const {
        return {};
    }
};

template<typename Func>
inline auto dispatch(const MatInput* input, int16_t ptype, Func&& func) {
    switch (ptype) {
        case OPTIX_PRIMITIVE_TYPE_TRIANGLE:
            return func(*reinterpret_cast<const TriangleInput*>(input));
        case OPTIX_PRIMITIVE_TYPE_SPHERE:
            return func(*reinterpret_cast<const SphereInput*>(input));
        default: // Curve
            return func(*reinterpret_cast<const CurveInput*>(input));
    }
}

struct WrapperInput : MatInput {
    inline vec3 nrm(unsigned alter=0) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.nrm(alter); });
    }
    inline vec3 tang(unsigned alter=0) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.tang(alter); });
    }
    inline vec3 interpNorm(float smooth=0.0f) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.interpNorm(smooth); });
    }
    inline vec3 interpTang() const {
        return dispatch(this, ptype, [&](const auto& in) { return in.interpTang(); });
    }
    inline vec3 uv(unsigned alter=0) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.uv(alter); });
    }
    __forceinline__ float3 barys() const {
        return dispatch(this, ptype, [&](const auto& in) { return in.barys(); });
    }
    inline vec3 clr(unsigned alter=0) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.clr(alter); });
    }
    inline float area(bool local=false) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.area(local); });
    }
    inline float3 els(bool local=false) const {
        return dispatch(this, ptype, [&](const auto& in) { return in.els(local); });
    }
    inline float3 eLength(bool local=false) const {
        return els(local);
    }
};
