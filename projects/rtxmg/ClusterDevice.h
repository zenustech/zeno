#pragma once
#if !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#include <cmath>
#define ZENO_CLUSTER_INLINE inline
#else
#define ZENO_CLUSTER_INLINE __forceinline__ __host__ __device__
#endif
namespace zeno_cluster_device {
// Positions are build-only and live in staging until the CLAS build completes.
// Hit positions come from optixGetTriangleVertexData; only shading normals
// need persistent vertex storage. The on-disk Vertex layout is unchanged.
struct VertexNormal {
    float normal[3];
};
struct ShadingVertex {
    float uv[2];
    // Low 10 bits: signed tangent-frame angle; bit 30: UV; bit 31: tangent.
    unsigned int tangent;
};
enum VertexNormalEncoding : unsigned int { FloatNormal = 0, OctSnorm16 = 1, RtxmgOct11 = 2 };
enum ClusterInfo : unsigned int {
    TriangleMask = 0xffffu, NormalShift = 16, NormalMask = 3u << NormalShift,
    HasUV = 1u << 18, HasTangent = 1u << 19, AuthoredUV = 1u << 20,
    UniformMaterial = 1u << 21, NativeUV = 1u << 22, NativeTangent = 1u << 23
};
// Shared host/NVRTC layout; keep ClusterSmoke's standalone shader in sync.
struct Cluster {
    const void *normals;
    const unsigned char *indices;
    unsigned int lod, geometry, group, info;
    const void* attributes;
    const unsigned short* materials; // Source slots; never resolved placement IDs.
};
static_assert(sizeof(Cluster)==48,"Resident shading tags must not grow the descriptor table");
ZENO_CLUSTER_INLINE unsigned int triangleCount(const Cluster& c) {return c.info&TriangleMask;}
ZENO_CLUSTER_INLINE VertexNormalEncoding normalEncoding(const Cluster& c) {return VertexNormalEncoding((c.info&NormalMask)>>NormalShift);}
ZENO_CLUSTER_INLINE unsigned int normalStride(VertexNormalEncoding encoding) {return encoding==FloatNormal?12u:4u;}
ZENO_CLUSTER_INLINE const void* normalVertex(const Cluster& c,unsigned int index) {
    return static_cast<const unsigned char*>(c.normals)+index*normalStride(normalEncoding(c));
}
// Use the original codecs, including their distinct normalization order.
// Explicitly rounded device operations also preserve CPU decode decisions at
// coarse-normal and tangent-frame branch boundaries under NVRTC fast math.
namespace normalCodec {
ZENO_CLUSTER_INLINE float add(float a,float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a,b);
#else
    return a+b;
#endif
}
ZENO_CLUSTER_INLINE float sub(float a,float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a,b);
#else
    return a-b;
#endif
}
ZENO_CLUSTER_INLINE float mul(float a,float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a,b);
#else
    return a*b;
#endif
}
ZENO_CLUSTER_INLINE float div(float a,float b) {
#if defined(__CUDA_ARCH__)
    // Normal-codec divisors are finite and bounded away from zero. Share one
    // reciprocal across components, then correct its rounded product.
    const float inverse=__frcp_rn(b);
    const float quotient=__fmul_rn(a,inverse);
    const float remainder=__fmaf_rn(-quotient,b,a);
    return __fmaf_rn(remainder,inverse,quotient);
#else
    return a/b;
#endif
}
ZENO_CLUSTER_INLINE float root(float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return ::sqrtf(a);
#endif
}
ZENO_CLUSTER_INLINE float absolute(float a) {return a<0.f?-a:a;}
}
struct DecodedNormal {float x,y,z;};
ZENO_CLUSTER_INLINE DecodedNormal readNormal(const void* vertex,VertexNormalEncoding encoding) {
    if(encoding==FloatNormal) {const auto* n=static_cast<const float*>(vertex);return {n[0],n[1],n[2]};}
    using namespace normalCodec;
    const auto packed=*static_cast<const unsigned int*>(vertex);
    float x,y,z;
    if(encoding==OctSnorm16) {
        if(packed==0x80008000u)return {0,0,0};
        const int ix=int(packed&65535u)-(packed&32768u?65536:0);
        const int iy=int(packed>>16)-(packed&0x80000000u?65536:0);
        x=div(float(ix),32767.f);y=div(float(iy),32767.f);
        z=sub(sub(1.f,absolute(x)),absolute(y));
        const float t=z<0.f?-z:0.f;
        x=sub(x,x<0.f?-t:t);y=sub(y,y<0.f?-t:t);
        const float length=root(add(add(mul(x,x),mul(y,y)),mul(z,z)));
        return {div(x,length),div(y,length),div(z,length)};
    }
    x=sub(mul(float(packed&2047u),div(2.f,2047.f)),1.f);
    y=sub(mul(float((packed>>11)&2047u),div(2.f,2047.f)),1.f);
    z=sub(sub(1.f,absolute(x)),absolute(y));
    if(z<0.f) {const float oldX=x;x=mul(sub(1.f,absolute(y)),oldX>=0.f?1.f:-1.f);y=mul(sub(1.f,absolute(oldX)),y>=0.f?1.f:-1.f);}
    const float inverse=div(1.f,root(add(add(mul(x,x),mul(y,y)),mul(z,z))));
    return {mul(x,inverse),mul(y,inverse),mul(z,inverse)};
}
ZENO_CLUSTER_INLINE DecodedNormal readNormal(const Cluster& c,unsigned int index) {return readNormal(normalVertex(c,index),normalEncoding(c));}
ZENO_CLUSTER_INLINE unsigned int uvBytes(unsigned int info) {
    return info&NativeUV ? 4u : info&HasUV ? 8u : 0u;
}
ZENO_CLUSTER_INLINE unsigned int attributeStride(unsigned int info) {
    return uvBytes(info)+((info&HasTangent) && !(info&NativeTangent)?4u:0u);
}
ZENO_CLUSTER_INLINE unsigned int attributeStride(const Cluster& c) {return attributeStride(c.info);}
ZENO_CLUSTER_INLINE const void* attributeVertex(const Cluster& c,unsigned int index) {
    if (!c.attributes) return nullptr;
    return static_cast<const unsigned char*>(c.attributes)+(c.info&NativeUV?16u:0u)+index*attributeStride(c);
}
ZENO_CLUSTER_INLINE float attributeUV(const void* vertex,const void* attributes,unsigned int info,unsigned int axis) {
    if (!(info&HasUV) || !vertex) return 0.f;
    if (!(info&NativeUV)) return static_cast<const float*>(vertex)[axis];
    // Match the original shard reader's separate multiply and add even
    // when compiling device code with fast math and contraction enabled.
    const auto* transform=static_cast<const float*>(attributes);
    const auto q=(*static_cast<const unsigned int*>(vertex)>>(16u*axis))&65535u;
    return normalCodec::add(transform[axis],normalCodec::mul(float(q),transform[axis+2]));
}
ZENO_CLUSTER_INLINE unsigned int attributeTangent(const void* vertex,const void* normal,unsigned int info) {
    const auto uvFlag=info&AuthoredUV?0x40000000u:0u;
    if (info&NativeTangent) return uvFlag | 0x80000000u | (*static_cast<const unsigned int*>(normal)>>22);
    if (!(info&HasTangent) || !vertex) return uvFlag;
    return *reinterpret_cast<const unsigned int*>(static_cast<const unsigned char*>(vertex)+uvBytes(info));
}
ZENO_CLUSTER_INLINE ShadingVertex readAttribute(const Cluster& c,unsigned int index) {
    ShadingVertex a{};
    const auto* v=attributeVertex(c,index);
    for(unsigned int k=0;k<2;++k)a.uv[k]=attributeUV(v,c.attributes,c.info,k);
    a.tangent=attributeTangent(v,c.info&NativeTangent?normalVertex(c,index):nullptr,c.info);
    return a;
}
ZENO_CLUSTER_INLINE unsigned int materialSlot(const Cluster& c,unsigned int triangle) {return c.materials[c.info&UniformMaterial?0:triangle];}
// Optional, sampled primary-hit hints. These only order missing-page requests;
// they never change the selected LOD or remove off-screen geometry.
struct ViewFeedback {
    const int* refinement; // Global child group per descriptor slot, or -1.
    unsigned long long* requested; // Last primary-hit epoch per group.
    unsigned long long epoch;
};
enum DebugView {
    Shaded = 0, Lod = 1, Clusters = 2, FlatGray = 3,
    GeometricNormal = 4, ShadingNormal = 5, GeometricFacing = 6, NormalAgreement = 7
};
} // namespace zeno_cluster_device
#undef ZENO_CLUSTER_INLINE
