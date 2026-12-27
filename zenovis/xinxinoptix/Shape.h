#pragma once 
#include <Sampling.h>
#include <LightBounds.h>
#include <EllipseShape.h>
#include <sutil/vec_math.h>


#ifdef __CUDACC_RTC__
#include "zxxglslvec.h"
#else
#include "Host.h"
#endif

static constexpr float MinSphericalSampleArea = 3e-4f;
static constexpr float MaxSphericalSampleArea = 6.22f;

struct TriangleShape {
    float3 p0, p1, p2;
    float3 faceNormal;
    float  area;

    uint32_t coordsBufferOffset;
    uint32_t normalBufferOffset;

    int planeMajorAxis() const {
        const float3 a=make_float3(fabsf(faceNormal.x),fabsf(faceNormal.y),fabsf(faceNormal.z));
        return a.x>=a.y && a.x>=a.z ? 0 : (a.y>=a.z ? 1 : 2);
    }

    static float planeAdd(float a,float b) {
#ifdef __CUDA_ARCH__
        return __fadd_rn(a,b);
#else
        return a+b;
#endif
    }

    static float2 planeSum(float a,float b) {
        const float s=planeAdd(a,b), v=planeAdd(s,-a);
        return make_float2(s,planeAdd(planeAdd(a,-planeAdd(s,-v)),planeAdd(b,-v)));
    }

    static float2 planeSum(float2 a,float2 b) {
        const float2 s=planeSum(a.x,b.x);
        return planeSum(s.x,planeAdd(planeAdd(s.y,a.y),b.y));
    }

    static float2 planeProduct(float2 a,float2 b) {
#ifdef __CUDA_ARCH__
        const float p=__fmul_rn(a.x,b.x);
#else
        const float p=a.x*b.x;
#endif
        float e=fmaf(a.x,b.x,-p);
        e=fmaf(a.x,b.y,e);e=fmaf(a.y,b.x,e);e=fmaf(a.y,b.y,e);
        return planeSum(p,e);
    }

    void volumePlaneNormal(float2 n[3]) const {
        float2 a[3],b[3];
        for (int i=0;i<3;++i) {
            a[i]=planeSum((&p1.x)[i],-(&p0.x)[i]);
            b[i]=planeSum((&p2.x)[i],-(&p0.x)[i]);
        }
        for (int i=0;i<3;++i) {
            const int j=(i+1)%3,k=(i+2)%3;
            const float2 opposite=planeProduct(a[k],b[j]);
            n[i]=planeSum(planeProduct(a[j],b[k]),make_float2(-opposite.x,-opposite.y));
        }
        // A common scale cancels in -height/slope. Do not normalize: it would
        // introduce another rounding error into this very sensitive plane.
        const float orientation=copysignf(1.0f,dot(make_float3(n[0].x,n[1].x,n[2].x),faceNormal));
        for (int i=0;i<3;++i) { n[i].x*=orientation;n[i].y*=orientation; }
    }

    // Float pairs retain rounding residuals through the cross product and
    // n . (cameraEye + cameraPoint - p0). Neither the rounded centroid nor a
    // rounded world-space point is used to decide the ray's emitting side.
    // Explicit rounding keeps this compensation intact under fast-math.
    float planeDot(const float2 n[3],const float3& v,const float3& cameraEye,bool point) const {
        const float* value=&v.x;
        const float* eye=&cameraEye.x;
        const float* anchor=&p0.x;
        float2 result=make_float2(0);
        for (int i=0;i<3;++i) {
            const float2 delta=point ? planeSum(planeSum(eye[i],-anchor[i]),make_float2(value[i],0)) : make_float2(value[i],0);
            result=planeSum(result,planeProduct(n[i],delta));
        }
        return planeAdd(result.x,result.y);
    }

    static float3 planeAccumulate(float3 a,float b) {
        const float2 s=planeSum(a.x,b),t=planeSum(a.y,s.y),u=planeSum(a.z,t.y);
        const float2 v=planeSum(s.x,t.x),w=planeSum(v.y,u.x),r=planeSum(v.x,w.x);
        const float2 lo=planeSum(r.y,planeAdd(w.y,u.y));
        return make_float3(r.x,lo.x,lo.y);
    }

    static float3 planeAccumulateProduct(float3 a,float b,float c) {
#ifdef __CUDA_ARCH__
        const float p=__fmul_rn(b,c);
#else
        const float p=b*c;
#endif
        return planeAccumulate(planeAccumulate(a,p),fmaf(b,c,-p));
    }

    void volumePlaneRay(const float3& origin,const float3& direction,const float3& cameraEye,
                        float& height,float& slope) const {
        float2 n[3];volumePlaneNormal(n);
        height=planeDot(n,origin,cameraEye,true);
        slope=planeDot(n,direction,make_float3(0),false);
        float heightScale=0,slopeScale=0;
        for (int i=0;i<3;++i) {
            heightScale+=fabsf(n[i].x)*(fabsf((&cameraEye.x)[i]-(&p0.x)[i])+fabsf((&origin.x)[i]));
            slopeScale+=fabsf(n[i].x*(&direction.x)[i]);
        }
        // Extremely close/grazing rays need another residual component. Most
        // rays use the pair calculation above; this is still entirely float.
        if (fabsf(height)>1.e-8f*heightScale && fabsf(slope)>1.e-8f*slopeScale) return;
        float2 a[3],b[3];float3 delta[3];
        for (int i=0;i<3;++i) {
            a[i]=planeSum((&p1.x)[i],-(&p0.x)[i]);b[i]=planeSum((&p2.x)[i],-(&p0.x)[i]);
            delta[i]=planeAccumulate(planeAccumulate(make_float3((&cameraEye.x)[i],0,0),-(&p0.x)[i]),(&origin.x)[i]);
        }
        float3 h=make_float3(0),s=make_float3(0);
        for (int i=0;i<3;++i) {
            const int j=(i+1)%3,k=(i+2)%3;
            float3 normal=make_float3(0);
            for (int x=0;x<2;++x) for (int y=0;y<2;++y) {
                normal=planeAccumulateProduct(normal,(&a[j].x)[x],(&b[k].x)[y]);
                normal=planeAccumulateProduct(normal,-(&a[k].x)[x],(&b[j].x)[y]);
            }
            for (int x=0;x<3;++x) {
                h=planeAccumulateProduct(h,(&normal.x)[x],delta[i].x);
                h=planeAccumulateProduct(h,(&normal.x)[x],delta[i].y);
                h=planeAccumulateProduct(h,(&normal.x)[x],delta[i].z);
                s=planeAccumulateProduct(s,(&normal.x)[x],(&direction.x)[i]);
            }
        }
        const float orientation=copysignf(1.0f,dot(make_float3(n[0].x,n[1].x,n[2].x),cross(p1-p0,p2-p0)));
        height=orientation*planeAdd(planeAdd(h.x,h.y),h.z);
        slope=orientation*planeAdd(planeAdd(s.x,s.y),s.z);
    }

    bool clipVolumeRay(const float3& origin,const float3& direction, const float3& cameraEye, float side, float& t0, float& t1) const {
#if 0 // Full-ray reference for single-sided triangles. The emission test rejects back-facing samples.
        return t1>t0;
#else
        float height, slope;
        volumePlaneRay(origin,direction,cameraEye,height,slope);
        height*=side; slope*=side;
        if (slope==0) return height>=0 && t1>t0;
        const float crossing=-height/slope;
        if (slope>0) t0=fmaxf(t0,crossing);
        else t1=fminf(t1,crossing);
        return t1>t0;
#endif
    }

    inline float areaPDF() {
        return 1.0f / area;
    }

    inline float3 center() {
        return p0/3.0f + p1/3.0f + p2/3.0f;
    }
    
    float Area() const {
        return 0.5f * length(cross(p1 - p0, p2 - p0));
    }

    pbrt::Bounds3f bounds() {

        float3 pmax = make_float3(-FLT_MAX);
        float3 pmin = make_float3( FLT_MAX);

        float3 tmp[3] = {p0, p1, p2};

        for (int i=0; i<3; i++) {
            pmax = fmaxf(pmax, tmp[i]);
            pmin = fminf(pmin, tmp[i]);
        }

        pbrt::Bounds3f result;
        result.pMax = reinterpret_cast<Vector3f&>(pmax);
        result.pMin = reinterpret_cast<Vector3f&>(pmin);

        return result;
    }

    pbrt::LightBounds BoundAsLight(float phi, bool doubleSided) {

        auto& nnn = reinterpret_cast<Vector3f&>(faceNormal);
        auto dc = pbrt::DirectionCone(nnn);

        return pbrt::LightBounds(bounds(), nnn, phi * M_PIf * area * (doubleSided ? 2.0f : 1.0f),
                dc.cosTheta, fmaxf(cosf(M_PIf / 2.0f), 0.0f), doubleSided, true);   
    }

    // Sampling Function Definitions
    float3 SampleSphericalTriangle(const Vector3f& v0, const Vector3f& v1, const Vector3f& v2, 
                                   const Vector3f& p, const float2& uu, float *pdf) {
        if (pdf)
            *pdf = 0;
        // Compute vectors _a_, _b_, and _c_ to spherical triangle vertices
        Vector3f a(v0 - p), b(v1 - p), c(v2 - p);

        DCHECK(lengthSquared(a) > 0);
        DCHECK(lengthSquared(b) > 0);
        DCHECK(lengthSquared(c) > 0);
        a = normalize(a);
        b = normalize(b);
        c = normalize(c);

        // Compute normalized cross products of all direction pairs
        Vector3f n_ab = cross(a, b), n_bc = cross(b, c), n_ca = cross(c, a);
        if (lengthSquared(n_ab) == 0 || lengthSquared(n_bc) == 0 || lengthSquared(n_ca) == 0)
            return {};
        n_ab = normalize(n_ab);
        n_bc = normalize(n_bc);
        n_ca = normalize(n_ca);

        // Find angles $\alpha$, $\beta$, and $\gamma$ at spherical triangle vertices
        float alpha = pbrt::AngleBetween(n_ab, -n_ca);
        float beta  = pbrt::AngleBetween(n_bc, -n_ab);
        float gamma = pbrt::AngleBetween(n_ca, -n_bc);

        // Uniformly sample triangle area $A$ to compute $A'$
        // The spherical excess alpha+beta+gamma-pi catastrophically cancels
        // for small projected triangles. Use the determinant/atan2 area, and
        // never add a tiny sampled area to pi before evaluating trigonometry.
        const float A = SphericalTriangleArea(a,b,c);
        const float Ap = uu.x*A;
        if (pdf) {
            *pdf = (A <= 0) ? 0 : 1 / A;
        }
        if (!(A>0)) return {};

        // Find $\cos\beta'$ for point along _b_ for sampled area
        float cosAlpha = cosf(alpha), sinAlpha = sinf(alpha);
        const float sinAp=sinf(Ap), cosAp=cosf(Ap);
        const float oneMinusCosAp=2*pbrt::Sqr(sinf(.5f*Ap));
        float sinPhi = sinAlpha*cosAp-cosAlpha*sinAp;
        float cosPhi = -cosAlpha*cosAp-sinAlpha*sinAp;
        float k1 = cosAlpha*oneMinusCosAp-sinAlpha*sinAp;
        float k2 = sinAlpha*(.5f*lengthSquared(a-b)-oneMinusCosAp)-cosAlpha*sinAp;
        float cosBp = (k2 + (pbrt::DifferenceOfProducts(k2, cosPhi, k1, sinPhi)) * cosAlpha) /
                    ((pbrt::SumOfProducts(k2, sinPhi, k1, cosPhi)) * sinAlpha);
        // Happens if the triangle basically covers the entire hemisphere.
        // We currently depend on calling code to detect this case, which
        // is sort of ugly/unfortunate.
        DCHECK(!isnan(cosBp));
        cosBp = clamp(cosBp, -1.0f, 1.0f);

        // Sample $c'$ along the arc between $b'$ and $a$
        float sinBp = pbrt::SafeSqrt(1 - pbrt::Sqr(cosBp));
        Vector3f cp = cosBp * a + sinBp * normalize(pbrt::GramSchmidt(c, a));

        // Compute sampled spherical triangle direction and return barycentrics
        const float height=uu.y*.5f*lengthSquared(cp-b);
        float cosTheta = 1-height;
        float sinTheta = pbrt::SafeSqrt(height*(2-height));
        Vector3f w = cosTheta * b + sinTheta * normalize(pbrt::GramSchmidt(cp, b));

        // Find barycentric coordinates for sampled direction _w_
        Vector3f e1 = v1 - v0, e2 = v2 - v0;
        Vector3f s1 = cross(w, e2);
        float divisor = dot(s1, e1);

        //CHECK_RARE(1e-6, divisor == 0);
        if (divisor == 0) {
            // This happens with triangles that cover (nearly) the whole
            // hemisphere.
            return {1.f / 3.f, 1.f / 3.f, 1.f / 3.f};
        }
        float invDivisor = 1.0f / divisor;
        Vector3f s = p - v0;
        float b1 = dot(s, s1) * invDivisor;
        float b2 = dot(w, cross(s, e1)) * invDivisor;

        // Return clamped barycentrics for sampled direction
        b1 = clamp(b1, 0.0f, 1.0f);
        b2 = clamp(b2, 0.0f, 1.0f);
        if (b1 + b2 > 1) {
            const float sum = b1 + b2;
            b1 /= sum;
            b2 /= sum;
        }
        return {float(1 - b1 - b2), float(b1), float(b2)};
    }

    template<class V>
    inline float SphericalTriangleArea(const V& a, const V& b, const V& c) {
        return fabsf(2 * atan2f(dot(a, cross(b, c)), 1 + dot(a, b) + dot(a, c) + dot(b, c)));
    }

    inline float3 UniformSampleTriangle(const float2 &uu) {
        // float su0 = sqrtf(uu.x);
        // return make_float2(1 - su0, uu.y * su0);
        float b0, b1;
        if (uu.x < uu.y) {
            b0 = uu.x / 2;
            b1 = uu.y - b0;
        } else {
            b1 = uu.y / 2;
            b0 = uu.x - b1;
        }
        return {b0, b1, 1 - b0 - b1};
    }

    inline float SolidAngle(const float3& p, bool* spherical = nullptr) {

        auto v0 = normalize(p0 - p);
        auto v1 = normalize(p1 - p);
        auto v2 = normalize(p2 - p);

        const float omega = SphericalTriangleArea(v0, v1, v2);
        if (spherical) {
            // Very thin projected triangles make the spherical inversion
            // ill-conditioned. Both sampling and hit PDFs use the same area
            // fallback; the ratio is independent of world scale and distance.
            const float3 e0=v0-v1, e1=v1-v2, e2=v2-v0;
            const float chord2 = fmaxf(dot(e0,e0),fmaxf(dot(e1,e1),dot(e2,e2)));
            *spherical = isfinite(omega) && omega >= MinSphericalSampleArea &&
                omega <= MaxSphericalSampleArea && omega > 0.01f*chord2;
        }
        return omega;
    }

    inline void SampleAsLight(LightSampleRecord* lsr, float2& uu, const float3& shadingP, const float3& shadingN, 
                              const float3* vertexNormalBuffer, const float2* vertexCoordsBuffer) { 

        lsr->PDF = 0.0f;
        lsr->NoL = 0.0f;
        lsr->dist = 0.0f;
        lsr->uv = make_float2(0.5f);
        if (!(area > 0.0f)) return;
        bool spherical;
        float solidAngle = SolidAngle(shadingP, &spherical);
        if (!spherical) {
#if 0 // Original area fallback. Switch the matching PDF in EvalAfterHit too.
            constexpr bool hemisphere = false;
            auto bary3 = UniformSampleTriangle(uu);
            lsr->p = bary3.x * p0 + bary3.y * p1 + bary3.z * p2;
            lsr->n = faceNormal;

            lsr->dir = lsr->p - shadingP;
            lsr->dist = length(lsr->dir);

            if (lsr->dist == 0.0f) return;
            lsr->dir = lsr->dir / lsr->dist;
#else
            float3 bary3;
            const bool hemisphere = solidAngle > MaxSphericalSampleArea && dot(shadingN, shadingN) == 0.0f;
            if (hemisphere) {
                // Near the plane an area sample can have arbitrarily small p(w).
                // Fold a uniform sphere direction toward the plane using the sign
                // of the line intersection. Misses contribute zero, so p(w)=1/(2*pi).
                const float z = 1.0f - 2.0f * uu.x, phi = 2.0f * M_PIf * uu.y;
                const float r = pbrt::SafeSqrt(1.0f - z*z);
                const float3 w = make_float3(r*cosf(phi), r*sinf(phi), z);
                const float3 e1 = p1-p0, e2 = p2-p0, s = shadingP-p0;
                const float3 h = cross(w, e2), q = cross(s, e1);
                const float det = dot(h, e1);
                if (det == 0.0f) return;
                const float u = dot(s, h)/det, v = dot(w, q)/det, t = dot(e2, q)/det;
                if (!(u >= 0 && v >= 0 && u+v <= 1 && fabsf(t) > 0 && isfinite(t))) return;
                bary3 = make_float3(1-u-v, u, v);
                lsr->dir = t > 0 ? w : -w;
                lsr->dist = fabsf(t);
                lsr->p = shadingP + lsr->dist * lsr->dir;
            } else {
                bary3 = UniformSampleTriangle(uu);
                lsr->p = bary3.x * p0 + bary3.y * p1 + bary3.z * p2;
                lsr->dir = lsr->p - shadingP;
                lsr->dist = length(lsr->dir);
                if (lsr->dist == 0.0f) return;
                lsr->dir = lsr->dir / lsr->dist;
            }
            lsr->n = faceNormal;
#endif

            if (coordsBufferOffset != UINT_MAX && vertexCoordsBuffer != nullptr) { // has vertex UV coord
                auto& uv0 = vertexCoordsBuffer[coordsBufferOffset + 0];
                auto& uv1 = vertexCoordsBuffer[coordsBufferOffset + 1];
                auto& uv2 = vertexCoordsBuffer[coordsBufferOffset + 2];

                lsr->uv = bary3.x * uv0 + bary3.y * uv1 + bary3.z * uv2;
            }

            if (normalBufferOffset != UINT_MAX && vertexNormalBuffer != nullptr) { // has vertex normal
                auto& vn0 = vertexNormalBuffer[normalBufferOffset + 0];
                auto& vn1 = vertexNormalBuffer[normalBufferOffset + 1];
                auto& vn2 = vertexNormalBuffer[normalBufferOffset + 2];

                lsr->n = bary3.x * vn0 + bary3.y * vn1 + bary3.z * vn2;
            } 

            lsr->NoL = dot(-lsr->dir, lsr->n);
            lsr->PDF = 0.0f;

            if (hemisphere) {
                lsr->PDF = 1.0f / (2.0f * M_PIf);
            } else if (fabsf(lsr->NoL) > __FLT_EPSILON__) {
                const float geometricCos = fabsf(dot(-lsr->dir,faceNormal));
                lsr->PDF = geometricCos > 0 ? lsr->dist * lsr->dist * areaPDF() / geometricCos : 0;
            }
            return;
        }

        float pdf = 1.0f;

        if (dot(shadingN, shadingN) > 0) { // shading point not in volume

            float3 wi[3] = { normalize(p0 - shadingP), 
                             normalize(p1 - shadingP), 
                             normalize(p2 - shadingP) };

            float4 v = {   fmaxf(0.01, fabsf(dot(shadingN, wi[1]))),
                           fmaxf(0.01, fabsf(dot(shadingN, wi[1]))),
                           fmaxf(0.01, fabsf(dot(shadingN, wi[0]))),
                           fmaxf(0.01, fabsf(dot(shadingN, wi[2])))
                        };
            uu = pbrt::SampleBilinear(uu, v);
            DCHECK(uu[0] >= 0 && uu[0] < 1);
            DCHECK(uu[1] >= 0 && uu[1] < 1);
            pdf = pbrt::BilinearPDF(uu, v);
        }

        float triPDF;

        float3 bary3 = SampleSphericalTriangle(reinterpret_cast<Vector3f&>(p0),
                                               reinterpret_cast<Vector3f&>(p1),
                                               reinterpret_cast<Vector3f&>(p2), 
                                               reinterpret_cast<const Vector3f&>(shadingP), uu, &triPDF);
        if (triPDF == 0) { return; }
        pdf *= triPDF;

        float3 p = bary3.x * p0 + bary3.y * p1 + bary3.z * p2;
        // Compute surface normal for sampled point on triangle
        float3 n = faceNormal; //normalize( cross(p1 - p0, p2 - p0) );

        lsr->p = p;
        lsr->n = n;

        lsr->dir = lsr->p - shadingP;
        lsr->dist = length(lsr->dir);
        lsr->dir = lsr->dir / lsr->dist;

        if (coordsBufferOffset != UINT_MAX && vertexCoordsBuffer != nullptr) { // has vertex UV coord
            auto& uv0 = vertexCoordsBuffer[coordsBufferOffset + 0];
            auto& uv1 = vertexCoordsBuffer[coordsBufferOffset + 1];
            auto& uv2 = vertexCoordsBuffer[coordsBufferOffset + 2];

            lsr->uv = bary3.x * uv0 + bary3.y * uv1 + bary3.z * uv2;
        }

        if (normalBufferOffset != UINT_MAX && vertexNormalBuffer != nullptr) { // has vertex normal
            auto& vn0 = vertexNormalBuffer[normalBufferOffset + 0];
            auto& vn1 = vertexNormalBuffer[normalBufferOffset + 1];
            auto& vn2 = vertexNormalBuffer[normalBufferOffset + 2];

            lsr->n = bary3.x * vn0 + bary3.y * vn1 + bary3.z * vn2;
        }

        lsr->NoL = dot(-lsr->dir, lsr->n);
        lsr->PDF = pdf;
    }

    // Via Jim Arvo's SphTri.C
    float2 InvertSphericalTriangleSample(const Vector3f& v0, const Vector3f& v1, const Vector3f& v2,
                                         const Vector3f& p, const Vector3f& w) {
        // Compute vectors _a_, _b_, and _c_ to spherical triangle vertices
        Vector3f a(v0 - p), b(v1 - p), c(v2 - p);
        DCHECK(LengthSquared(a) > 0);
        DCHECK(LengthSquared(b) > 0);
        DCHECK(LengthSquared(c) > 0);
        a = normalize(a);
        b = normalize(b);
        c = normalize(c);

        // Find vertex $\VEC{c'}$ along $\VEC{a}\VEC{c}$ arc for $\w{}$
        if (lengthSquared(w-b)<=1.e-20f) return make_float2(.5f,0);
        const Vector3f crossing = cross(cross(b, w), cross(c, a));
        if (!(lengthSquared(crossing)>0)) return make_float2(.5f,0);
        Vector3f cp = normalize(crossing);
        if (dot(cp, a + c) < 0)
            cp = -cp;

        // Invert uniform area sampling to find _u0_
        float u0;
        if (lengthSquared(a-cp) <= 1.e-20f)
            u0 = 0;
        else {
            // Determinant areas need no edge-normal normalization. In
            // particular, cp==a is an edge sample, not the square's center.
            float Ap = SphericalTriangleArea(a,b,cp);

            // Compute sample _u0_ that gives the area $A'$
            float A = SphericalTriangleArea(a,b,c);
            u0 = Ap / A;
        }

        // Invert arc sampling to find _u1_ and return result
        float u1 = lengthSquared(w-b) / lengthSquared(cp-b);
        return make_float2(clamp(u0, 0.f, 1.f), clamp(u1, 0.f, 1.f));
    }

    inline void EvalAfterHit(LightSampleRecord* lsr, const float3& dir, const float& dist, 
                            const float3& shadingP, const float3& shadingN, const float3& barys3, 
                            const float3* vertexNormalBuffer, const float2* vertexCoordsBuffer) {

        lsr->PDF = 0.0f;
        lsr->uv = make_float2(0.5f);
        lsr->p = barys3.x * p0 + barys3.y * p1 + barys3.z * p2;

        lsr->n = faceNormal;
        if (normalBufferOffset != UINT_MAX && vertexNormalBuffer != nullptr) { // has vertex normal
            auto& vn0 = vertexNormalBuffer[normalBufferOffset + 0];
            auto& vn1 = vertexNormalBuffer[normalBufferOffset + 1];
            auto& vn2 = vertexNormalBuffer[normalBufferOffset + 2];

            lsr->n = barys3.x * vn0 + barys3.y * vn1 + barys3.z * vn2;
        }

        if (coordsBufferOffset != UINT_MAX && vertexCoordsBuffer != nullptr) { // has vertex UV coord
            auto& uv0 = vertexCoordsBuffer[coordsBufferOffset + 0];
            auto& uv1 = vertexCoordsBuffer[coordsBufferOffset + 1];
            auto& uv2 = vertexCoordsBuffer[coordsBufferOffset + 2];

            lsr->uv = barys3.x * uv0 + barys3.y * uv1 + barys3.z * uv2;
        }

        bool spherical;
        float solidAngle = SolidAngle(shadingP, &spherical);
        if (!spherical) {
            // Compute PDF in solid angle measure from shape intersection point

            float lightNoL = dot(-dir, lsr->n);
#if 0 // Original area fallback in SampleAsLight.
            float lightPDF = ( dist * dist / Area()) / fabsf(dot(-dir,faceNormal));
#else
            float lightPDF = solidAngle > MaxSphericalSampleArea && dot(shadingN, shadingN) == 0.0f
                ? 1.0f / (2.0f * M_PIf)
                : ( dist * dist / Area()) / fabsf(dot(-dir,faceNormal));
#endif

            if (isinf(lightPDF) || isnan(lightPDF))
                lightPDF = 0;

            lsr->dir = dir;
            lsr->dist = dist;
            lsr->NoL = lightNoL;
            lsr->PDF = lightPDF;
            return;   
        }

        float pdf = 1.0f / solidAngle;
        // Adjust PDF for warp product sampling of triangle $\cos\theta$ factor
        if (dot(shadingN, shadingN) > 0.0f) { // not in volume

            float2 uu = InvertSphericalTriangleSample(reinterpret_cast<const Vector3f&>(p0),
                                                      reinterpret_cast<const Vector3f&>(p1), 
                                                      reinterpret_cast<const Vector3f&>(p2), 
                                                      reinterpret_cast<const Vector3f&>(shadingP), 
                                                      reinterpret_cast<const Vector3f&>(dir));
                                                     
            float3 vvv[3] { 
                normalize(p0 - shadingP), 
                normalize(p1 - shadingP), 
                normalize(p2 - shadingP) 
            };

            float4 w { 
                fmaxf(0.01, pbrt::AbsDot(shadingN, vvv[1])),
                fmaxf(0.01, pbrt::AbsDot(shadingN, vvv[1])),
                fmaxf(0.01, pbrt::AbsDot(shadingN, vvv[0])),
                fmaxf(0.01, pbrt::AbsDot(shadingN, vvv[2]))
            };

            pdf *= pbrt::BilinearPDF(uu, w);
        }

        lsr->dir = dir;
        lsr->dist = dist;
        lsr->PDF = pdf;
        lsr->NoL = dot(-dir, lsr->n);

        return;
    } 
};

struct PointShape {
    float3 p;
    float r;

    inline float PDF() {return 0.25f / M_PIf;}

    inline void SampleAsLight(LightSampleRecord* lsr, const float2& uu, const float3& shadingP) {

        auto vector = p - shadingP;
        auto dist2 = dot(vector, vector);
        // The radius bounds intensity, but a coincident point has no direction.
        if (!(dist2 > 0.0f) || !isfinite(dist2)) { lsr->PDF = 0.0f; return; }
        auto dist = sqrtf(dist2);

        lsr->dist = dist;
        lsr->dir = vector / dist;
        lsr->p = p;
        lsr->n = -lsr->dir;

        lsr->PDF = 1.0f; //PDF();
        lsr->NoL = 1.0f;
        lsr->isDelta = true;

        lsr->intensity = PointIntensity(dist2, dist, r * r);
    }

    pbrt::LightBounds BoundAsLight(float phi, bool doubleSided) {

        float Phi = 4 * M_PIf * phi; 

        auto& tmp = reinterpret_cast<Vector3f&>(p);
        auto bounds = pbrt::Bounds3f{tmp, tmp};
        
        return pbrt::LightBounds(bounds, Vector3f(0, 0, 1), 
            Phi, cosf(M_PIf), cosf(M_PIf / 2), false, true);
    }
};

struct SphericalRect {
    float3 o, x, y, z;
    float z0, z0sq;
    float x0, y0, y0sq;
    float x1, y1, y1sq;
    float b0, b1, b0sq, k;
    float S;
};

__device__ inline void SphericalRectInit(SphericalRect& srect, 
    const float3& o, const float3& s, 
    const float3& axisX, const float& lenX, 
    const float3& axisY, const float& lenY) {

    srect.o = o; 
    
    float exl = lenX, eyl = lenY;
    // compute local reference system ’R’
    srect.x = axisX;
    srect.y = axisY;
    srect.z = cross(srect.x, srect.y);
    // compute rectangle coords in local reference system
    float3 d = s - o;
    srect.z0 = dot(d, srect.z);
    // flip ’z’ to make it point against ’Q’
    if (srect.z0 > 0) {
        srect.z *= -1.f;
        srect.z0 *= -1.f;
    }
    srect.z0sq = srect.z0 * srect.z0;
    srect.x0 = dot(d, srect.x);
    srect.y0 = dot(d, srect.y);
    srect.x1 = srect.x0 + exl;
    srect.y1 = srect.y0 + eyl;
    srect.y0sq = srect.y0 * srect.y0;
    srect.y1sq = srect.y1 * srect.y1;
    // create vectors to four vertices
    float3 v00 = {srect.x0, srect.y0, srect.z0};
    float3 v01 = {srect.x0, srect.y1, srect.z0};
    float3 v10 = {srect.x1, srect.y0, srect.z0};
    float3 v11 = {srect.x1, srect.y1, srect.z0};
    // compute normals to edges
    float3 n0 = normalize(cross(v00, v10));
    float3 n1 = normalize(cross(v10, v11));
    float3 n2 = normalize(cross(v11, v01));
    float3 n3 = normalize(cross(v01, v00));
    // compute internal angles (gamma_i)
    float g0 = acosf(-dot(n0,n1));
    float g1 = acosf(-dot(n1,n2));
    float g2 = acosf(-dot(n2,n3));
    float g3 = acosf(-dot(n3,n0));
    // compute predefined constants
    srect.b0 = n0.z;
    srect.b1 = n2.z;
    srect.b0sq = srect.b0 * srect.b0;
    srect.k = 2.0f * M_PIf - g2 - g3;
    // compute solid angle from internal angles
    srect.S = g0 + g1 - srect.k;
}

static inline float2 SphericalRectSample(SphericalRect& srect, float u, float v) {
    // 1. compute ’cu’
    float au = u * srect.S + srect.k;
    // if(abs(sinf(au))<1e-5)
    // {
    //   return {0, 0};
    // }
    float fu = (cosf(au) * srect.b0 - srect.b1) / sinf(au) ;
    float cu = (fu>0 ? +1.f:-1.f) /sqrtf(fu*fu + srect.b0sq);
    cu = clamp(cu, -1.0f, 1.0f); // avoid NaNs
    // 2. compute ’xu’
    float xu = -(cu * srect.z0) / sqrtf(1.f - cu*cu);
    xu = clamp(xu, srect.x0, srect.x1); // avoid Infs
    // 3. compute ’yv’
    float d = sqrtf(xu*xu + srect.z0sq);
    float h0 = srect.y0 / sqrtf(d*d + srect.y0sq);
    float h1 = srect.y1 / sqrtf(d*d + srect.y1sq);
    float hv = h0 + v * (h1-h0), hv2 = hv*hv;
    float yv = (hv2 < 1.f-__FLT_EPSILON__) ? (hv*d)/sqrtf(1.f-hv2) : srect.y1;
    // 4. transform (xu,yv,z0) to world coords
    //return (squad.o + xu*squad.x + yv*squad.y + squad.z0*squad.z);

    return { (xu-srect.x0) / (srect.x1 - srect.x0),
             (yv-srect.y0) / (srect.y1 - srect.y0) };
}

// Below this spread even the full crop subtends at most 4*tan(pi*spread/2)^2
// steradians, less than MinSphericalSampleArea. Sample it in the receiver's frame.
static constexpr float SmallRectSpread = 0.005f;

__device__ inline bool SpreadClampRect(float3& v,
                    const float3& axisX, float& lenX, 
                    const float3& axisY, float& lenY,
                    const float3& normal, const float3& shadingP, 
                    float spread, float2& uvScale, float2& uvOffset) {

    if (spread >= 1.0f) {
        uvScale  = {1.0f, 1.0f};
        uvOffset = {0.0f, 0.0f}; 
        return true;
    }

    auto diff = shadingP - v;
    
    auto vDistance = fabsf(dot(diff, normal));
    auto spread_angle = 0.5f * spread * M_PIf;
    auto spread_radius = planarSpreadTangent(spread_angle) * vDistance;

    auto posU = dot(diff, axisX);
    auto posV = dot(diff, axisY);

    if (spread <= SmallRectSpread) {
        // Near the emitter, posU +/- radius can round to the same float.
        // Clip relative to the projected receiver and keep v relative to shadingP.
        const float2 lo = make_float2(fmaxf(-posU,-spread_radius), fmaxf(-posV,-spread_radius));
        const float2 hi = make_float2(fminf(lenX-posU,spread_radius), fminf(lenY-posV,spread_radius));
        if (lo.x >= hi.x || lo.y >= hi.y) return false;
        uvOffset = {(posU+lo.x)/lenX, (posV+lo.y)/lenY};
        uvScale = {(hi.x-lo.x)/lenX, (hi.y-lo.y)/lenY};
        v = lo.x*axisX + lo.y*axisY - dot(diff,normal)*normal;
        lenX = hi.x-lo.x;
        lenY = hi.y-lo.y;
        return true;
    }

    auto minU = fmaxf(posU-spread_radius, 0.0f);
    auto maxU = fminf(posU+spread_radius, lenX);

    auto minV = fmaxf(posV-spread_radius, 0.0f);
    auto maxV = fminf(posV+spread_radius, lenY);

    if (minU > maxU || minV > maxV) return false;
    minU = fminf(minU, maxU);
    minV = fminf(minV, maxV);

    auto lenU = fmaxf(0.0f, maxU - minU);
    auto lenV = fmaxf(0.0f, maxV - minV);

    uvScale  = {lenU/lenX, lenV/lenY};
    uvOffset = {minU/lenX, minV/lenY};

    v = v + minU * axisX + minV *axisY;

    lenX = lenU;
    lenY = lenV;

    return true;
}

// Rectangle algorithms view the decoded frame; no shape tag or geometry is copied.
struct RectShape {
    const PlanarLightFrame& frame;

    float Area() const { return frame.Area(); }
    float PDF() const { return 1.0f/Area(); }
    float3 center() const { return frame.center(); }

    // A clipped beam can subtend much less than FLT_EPSILON steradians.
    // Keep the reciprocal finite even with CUDA flush-to-zero enabled.
    static float SolidAnglePdf(float solidAngle) {
        return solidAngle >= __FLT_MIN__ ? 1.0f / solidAngle : 0.0f;
    }

    float SpreadPdfAsLight(const float3& shadingP, const float2& uv, float dist, float spread) const {
        if (!(dist>0 && frame.lenX>0 && frame.lenY>0 && spread>0) ||
            !(fabsf(dot(frame.geometry.corner-shadingP,frame.normal))>0)) return 0;
        float3 v=frame.geometry.corner;
        float lenX=frame.lenX, lenY=frame.lenY;
        float2 scale, offset;
        if (!SpreadClampRect(v,frame.axisX,lenX,frame.axisY,lenY,frame.normal,shadingP,spread,scale,offset)) return 0;
        if (!(scale.x>0 && scale.y>0)) return 0;
        const float2 upper=offset+scale;
        if (uv.x<offset.x || uv.y<offset.y || uv.x>upper.x || uv.y>upper.y) return 0;
        if (spread <= SmallRectSpread) {
            const float cosine=fabsf(dot(frame.normal,frame.geometry.corner-shadingP))/dist;
            return SolidAnglePdf(cosine*(lenX*lenY)/(dist*dist));
        }
        const float cosine=fabsf(dot(frame.normal,(frame.geometry.point(uv)-shadingP)/dist));
        if (!(cosine>__FLT_EPSILON__)) return 0;
        SphericalRect squad;
        SphericalRectInit(squad,shadingP,v,frame.axisX,lenX,frame.axisY,lenY);
        if (isfinite(squad.S) && squad.S>MinSphericalSampleArea) return 1.0f/squad.S;
        const float solidAngle=cosine*(lenX*lenY)/(dist*dist);
        return SolidAnglePdf(solidAngle);
    }

    bool EvalAfterHit(LightSampleRecord* lsr, const float3& dir, const float& dist, const float3& shadingP) const {
        lsr->p=shadingP+dir*dist;
        lsr->n=frame.normal; lsr->dir=dir; lsr->dist=dist;
        float3 delta=lsr->p-frame.geometry.corner;
        delta-=dot(delta,frame.normal)*frame.normal;
        lsr->uv=make_float2(dot(delta,frame.axisX)/frame.lenX,dot(delta,frame.axisY)/frame.lenY);
        lsr->PDF=SpreadPdfAsLight(shadingP,lsr->uv,dist,1.0f);
        lsr->NoL=dot(-dir,frame.normal);
        return true;
    }

    void SampleWithSpread(LightSampleRecord* lsr, const float2& u, const float3& shadingP, float spread) const {
        lsr->PDF=0.0f;
        if (!(frame.lenX>0 && frame.lenY>0 && spread>0)) return;
        float3 v=frame.geometry.corner;
        float lenX=frame.lenX, lenY=frame.lenY;
        float2 scale, offset;
        if (!SpreadClampRect(v,frame.axisX,lenX,frame.axisY,lenY,frame.normal,shadingP,spread,scale,offset) ||
            !(lenX>0 && lenY>0)) return;
        SphericalRect squad;
        const bool smallSpread=spread <= SmallRectSpread;
        if (!smallSpread) SphericalRectInit(squad,shadingP,v,frame.axisX,lenX,frame.axisY,lenY);
        const bool spherical=!smallSpread && isfinite(squad.S) && squad.S>MinSphericalSampleArea;
        const float2 local=spherical ? SphericalRectSample(squad,u.x,u.y) : u;
        lsr->uv=offset+local*scale;
        lsr->p=frame.geometry.point(lsr->uv);
        lsr->n=normalize(frame.normal);
        lsr->dir=smallSpread ? v+(u.x*lenX)*frame.axisX+(u.y*lenY)*frame.axisY : lsr->p-shadingP;
        const float dist2=dot(lsr->dir,lsr->dir);
        lsr->dist=sqrtf(dist2);
        if (!(lsr->dist>0)) return;
        lsr->dir/=lsr->dist;
        lsr->NoL=dot(-lsr->dir,lsr->n);
        const float solidAngle=spherical ? squad.S : fabsf(lsr->NoL)*(lenX*lenY)/dist2;
        if (fabsf(lsr->NoL)>__FLT_EPSILON__) lsr->PDF=SolidAnglePdf(solidAngle);
    }

    void SampleAsLight(LightSampleRecord* lsr, const float2& u, const float3& shadingP) const {
        SampleWithSpread(lsr,u,shadingP,1.0f);
    }

    bool hitAsLight(LightSampleRecord* lsr, const float3& origin, const float3& direction) const {
        return frame.hitAsLight(lsr,origin,direction);
    }
};

struct ConeShape {
    float3 p;
    float range;

    float3 dir;
    float cosFalloffStart;
    float cosFalloffEnd;

    inline void sample(LightSampleRecord* lsr, const float2& uu, const float3& shadingP) {
        auto vector = p - shadingP;
        auto dist2 = dot(vector, vector);
        if (!(dist2 > 0.0f) || !isfinite(dist2)) { lsr->PDF = 0.0f; return; }
        auto dist = sqrtf(dist2);

        lsr->dir = vector / dist;
        lsr->dist = dist;

        lsr->n = dir;
        lsr->NoL = dot(-lsr->dir, dir);

        lsr->p = p;
        lsr->PDF = 1.0f;

        lsr->intensity = smoothstep(cosFalloffEnd, cosFalloffStart, lsr->NoL);
        lsr->intensity *= PointIntensity(dist2, dist, 1.0f);
    }

    inline float Phi() {
        return 2 * M_PIf * ((1.0f - cosFalloffStart) + (cosFalloffStart - cosFalloffEnd) / 2.0f);
    }

    pbrt::LightBounds BoundAsLight(float phi, bool doubleSided) {

        auto Phi = M_PIf * 4 * phi;

        if (!(cosFalloffEnd >= -1 && cosFalloffEnd <= cosFalloffStart && cosFalloffStart <= 1))
            return {};
        float cosTheta_e = cosf(acosf(cosFalloffEnd) - acosf(cosFalloffStart));
        // Allow a little slop here to deal with fp round-off error in the computation of
        // cosTheta_p in the importance function.
        if (cosTheta_e == 1 && cosFalloffEnd != cosFalloffStart)
            cosTheta_e = 0.999f;

        auto& w = reinterpret_cast<Vector3f&>(dir);
        auto& tmp = reinterpret_cast<Vector3f&>(p);
        auto bounds = pbrt::Bounds3f{tmp, tmp};

        return pbrt::LightBounds(bounds, w, Phi, cosFalloffStart, cosTheta_e, false, true);
    }
};

struct SphereShape {
    float3 center;
    float  radius;
    float  area;

    inline float PDF() {
        return 1.0f / area;
    }

    static inline float3 CompensatedCross(const float3& a,const float3& b) {
        return make_float3(
            pbrt::DifferenceOfProducts(a.y,b.z,a.z,b.y),
            pbrt::DifferenceOfProducts(a.z,b.x,a.x,b.z),
            pbrt::DifferenceOfProducts(a.x,b.y,a.y,b.x));
    }

    inline float PDF(const float3& shadingP, float dist2, float NoL) {

        if (dist2 <= radius * radius) {
            return 0.25f / M_PIf;
        }

        float dist = sqrtf(dist2);
        float sinThetaMax = radius / dist;
        float cosThetaMax = sqrtf(fmaxf(0.0f, 1.0f - sinThetaMax * sinThetaMax));
        //if (cosTheta < cosThetaMax) return 0.0f; // outside the cone

        // Stable computation: 1 - cosThetaMax
        float one_minus_cosThetaMax = (sinThetaMax * sinThetaMax) / (1.0f + cosThetaMax);
        return 1.0f / ( 2.0f * M_PIf * one_minus_cosThetaMax );
    }

    bool Intersect(const float3& origin,const float3& direction,float& t0,float& t1) const {
        const float3 f=origin-center;
        const float a=dot(direction,direction),b=dot(f,direction);
        if (!(radius>0 && a>0)) return false;
        // |f x d| avoids subtracting two large squared distances. Compensated
        // products also retain the small perpendicular offset of oblique rays.
        const float3 perpendicular=CompensatedCross(f,direction);
        const float discriminant=fmaf(a,radius*radius,-dot(perpendicular,perpendicular));
        if (!(discriminant>=0)) return false;
        const float root=sqrtf(discriminant),q=-b-copysignf(root,b);
        if (q==0) return false;
        const float c=dot(f,f)-radius*radius;
        t0=fminf(c/q,q/a);t1=fmaxf(c/q,q/a);
        return true;
    }

    inline bool hitAsLight(LightSampleRecord* lsr, const float3& ray_origin, const float3& ray_dir) {
        float t0,t1;
        if (!Intersect(ray_origin,ray_dir,t0,t1)) return false;
        const float t=t0>0 ? t0 : t1;
        if (!(t>0)) return false;
        lsr->dir=ray_dir;
        lsr->p=ray_origin+t*ray_dir;
        lsr->n=normalize(lsr->p-center);
        lsr->p=center+radius*lsr->n;
        lsr->dist=length(lsr->p-ray_origin);
        return true;
    }

    inline void EvalAfterHit(LightSampleRecord* lsr, const float3& dir, const float& distance, const float3& shadingP) {

        auto vector = center - shadingP;
        auto dist2 = dot(vector, vector);
        auto dist = sqrtf(dist2);

        lsr->p = shadingP + dir * distance;
        lsr->n = normalize(lsr->p - center);

        lsr->NoL = dot(lsr->n, -dir);
        lsr->PDF = PDF(shadingP, dist2, lsr->NoL);

        lsr->dir = dir;
        lsr->dist = distance;
    }

    inline void SampleAsLight(LightSampleRecord* lsr,  float2& uu, const float3& shadingP, float spread) {

        lsr->PDF=0.0f;lsr->NoL=0.0f;lsr->dist=0.0f;

        float3 vector = center - shadingP;
        float  dist2 = dot(vector, vector);
        float  dist = sqrtf(dist2);
        float3 dir;

        float radius2 = radius * radius;

        if (!(radius > 0)) { lsr->PDF=0; return; }
        if (dist2 <= radius2) {
            // Uniform directions have the stated 1/(4*pi) solid-angle PDF
            // even off-center. Use the forward exit and outward normal;
            // the caller applies the optional inward emitting side.
            const float3 direction=pbrt::UniformSampleSphere(uu);
            if (!hitAsLight(lsr,shadingP,direction)) { lsr->PDF=0; return; }
            lsr->NoL=dot(-direction,lsr->n);
            lsr->PDF=.25f/M_PIf;
            return;
        }

        dir = vector / dist;
        // Sample sphere uniformly inside subtended cone
        float invDc = 1.0f / dist;
        float3& wc = dir; float3 wcX, wcY;
        pbrt::CoordinateSystem(wc, wcX, wcY);
        // Compute $\theta$ and $\phi$ values for sample in cone
        float sinThetaMax = radius * invDc;

        // Keep spread in the API; sphere lights always sample the full cone.
        const float sinThetaMax2 = sinThetaMax * sinThetaMax;
        float invSinThetaMax = 1.0f / sinThetaMax;
        const float cosThetaMax = sqrtf(fmaxf(1.0f - sinThetaMax2, 0.0f));

        float cosTheta  = (cosThetaMax - 1) * uu.x + 1;
        float sinTheta2 = 1 - cosTheta * cosTheta;

        if (sinThetaMax2 < 0.00068523f /* sin^2(1.5 deg) */) {
            /* Fall back to a Taylor series expansion for small angles, where
            the standard approach suffers from severe cancellation errors */
            sinTheta2 = sinThetaMax2 * uu.x;
            cosTheta = sqrtf(1 - sinTheta2);
        }

        // Compute angle $\alpha$ from center of sphere to sampled point on surface
        float cosAlpha = sinTheta2 * invSinThetaMax +
              cosTheta * sqrtf(fmaxf(0.f, 1.f - sinTheta2 * invSinThetaMax * invSinThetaMax));
        // Avoid cancellation when cosAlpha rounds to one near the surface.
        const float root = radius * sqrtf(fmaxf(0.f, 1.f - sinTheta2 / sinThetaMax2));
        const float rayDistance = (dist - radius) * ((dist + radius) / (dist * cosTheta + root));
        float sinAlpha = rayDistance * (sqrtf(sinTheta2) / radius);
        float phi = uu.y * 2 * M_PIf;

        // Compute surface normal and sampled point on sphere
        float3 nWorld = pbrt::SphericalDirection(sinAlpha, cosAlpha, phi, -wcX, -wcY, -wc);
        float3 pWorld = center + radius * nWorld;

        lsr->p = pWorld;
        lsr->n = nWorld;

        // Keep the sampled direction; nearby surface positions lose precision.
        dir = pbrt::SphericalDirection(sqrtf(sinTheta2), cosTheta, phi, -wcX, -wcY, wc);

        lsr->dist = rayDistance;
        lsr->dir  = dir;

        // stable: avoid 1 - cosThetaMax cancellation
        // note: (1 + cosThetaMax) >= 1 here because cosThetaMax in [0,1]
        float one_minus_cosThetaMax = sinThetaMax2 / (1.0f + cosThetaMax);
        
        lsr->PDF = 1.0f / (2.0f * M_PIf * one_minus_cosThetaMax); // Uniform cone PDF.
        lsr->NoL = dot(-lsr->dir, lsr->n);
    }

    pbrt::Bounds3f bounds() {

        auto pmax = center + make_float3(abs(radius));
        auto pmin = center - make_float3(abs(radius));

        pbrt::Bounds3f result;
        result.pMax = reinterpret_cast<Vector3f&>(pmax);
        result.pMin = reinterpret_cast<Vector3f&>(pmin);

        return result;
    }

    pbrt::LightBounds BoundAsLight(float phi, bool doubleSided) {

        auto dc = pbrt::DirectionCone::EntireSphere();

        // A closed sphere's importance represents outward scene power.
        // Enabling inward emission does not double its exterior contribution.
        return pbrt::LightBounds(bounds(), dc.w, phi * M_PIf * area,
            dc.cosTheta, fmaxf(cos(M_PIf / 2.0f), 0.0f), doubleSided, true);   
    }
};

struct Interval {
    bool hit;
    float t_in;
    float t_out; // may be +INFINITY when no forward exit
};

static Interval intersectCone(
    const float3& O, const float3& D,     // ray origin, dir
    const float3& C, const float3& A,     // apex, unit axis
    float cosTheta)
{
    Interval H = {0, 0.0f, 0.0f};
    const float EPS = 1e-6f;
    const float INF_F = 1e30f;
    float cos2 = cosTheta * cosTheta;

    float3 v = O - C;
    float dv = dot(D, A);
    float vv = dot(v, A);
    float dd = dot(D, D);
    float vd = dot(v, D);
    float vvlen = dot(v, v);

    float a = dv*dv - cos2*dd;
    float b = 2.0f*(dv*vv - cos2*vd);
    float c = vv*vv - cos2*vvlen;

    // check if origin inside front cone
    int originInside = 0;
    if (vv > 0.0f) {
        float len = sqrtf(fmaxf(vvlen, EPS));
        if (vv / len >= cosTheta - EPS) originInside = 1;
    }

    float disc = b*b - 4*a*c;
    if (fabsf(a) < EPS) {
        if (fabsf(b) < EPS) {
            if (originInside) { H.hit=1; H.t_in=0.0f; H.t_out=INF_F; }
            return H;
        }
        float t = -c / b;
        if (t >= 0.0f && dot((O+ t*D) - C, A) >= 0.0f) {
            H.hit=1;
            if (originInside) { H.t_in=0.0f; H.t_out=t; }
            else { H.t_in=t; H.t_out=INF_F; }
        }
        return H;
    }
    if (disc < 0.0f) {
        if (originInside) { H.hit=1; H.t_in=0.0f; H.t_out=INF_F; }
        return H;
    }

    float s = sqrtf(disc);
    float t0 = (-b - s) / (2*a);
    float t1 = (-b + s) / (2*a);
    if (t0 > t1) { float tmp=t0; t0=t1; t1=tmp; }

    int ok0 = (t0 >= 0.0f && dot((O+t0*D)-C, A) >= 0.0f);
    int ok1 = (t1 >= 0.0f && dot((O+t1*D)-C, A) >= 0.0f);

    if (!ok0 && !ok1) {
        if (originInside) { H.hit=1; H.t_in=0.0f; H.t_out=INF_F; }
        return H;
    }
    H.hit=1;
    if (originInside) {
        if (ok0) { H.t_in=0.0f; H.t_out=t0; }
        else if (ok1) { H.t_in=0.0f; H.t_out=t1; }
        else { H.t_in=0.0f; H.t_out=INF_F; }
    } else {
        if (ok0 && ok1) { H.t_in=t0; H.t_out=t1; }
        else if (ok0) { H.t_in=t0; H.t_out=INF_F; }
        else { H.t_in=t1; H.t_out=INF_F; }
    }
    return H;
}

static Interval intersectFrustum(
    const float3& ray_o, const float3& ray_d,
    const float3& corner,
    const float3& axisX, const float& lenX,
    const float3& axisY, const float& lenY,
    float theta_x, float theta_y,
    const float3& normal, float tmax)
{
    auto DX = lenX * 0.5f;
    auto DY = lenY * 0.5f;

    // The emission side is independent of UV-axis winding.
    const auto& axisZ = normal;
    const auto center = corner + axisX * DX + axisY * DY;
    const auto o = ray_o - center;
    float ox = dot(o, axisX), oy = dot(o, axisY), oz = dot(o, axisZ);
    float dx = dot(ray_d, axisX), dy = dot(ray_d, axisY), dz = dot(ray_d, axisZ);

    float tmin = 0.0f;

    // f(t) = num + t*den ; we want f(t) <= 0 (inside the half-space)
    auto clip = [&](float num, float den) -> bool {
        if (den == 0.0f) {
            return (num <= 0.0f);
        }
        float t = -num / den; // root where f(t) = 0
        if (den > 0.0f) {
            // f increases with t → solution is t <= root → constrain tmax
            if (t < tmax) tmax = t;
        } else {
            // den < 0: f decreases → solution is t >= root → raise tmin
            if (t > tmin) tmin = t;
        }
        return tmax > tmin;
    };

    if (!clip(-oz, -dz)) return {};

    // Direct plane equations avoid far-away apex cancellation at narrow spread.
    if (theta_x < 0.5f * M_PIf) {
        float tanx = planarSpreadTangent(fmaxf(theta_x, 0.0f));
        if (!clip( ox - DX - oz * tanx,  dx - dz * tanx)) return {};
        if (!clip(-ox - DX - oz * tanx, -dx - dz * tanx)) return {};
    }

    if (theta_y < 0.5f * M_PIf) {
        float tany = planarSpreadTangent(fmaxf(theta_y, 0.0f));
        if (!clip( oy - DY - oz * tany,  dy - dz * tany)) return {};
        if (!clip(-oy - DY - oz * tany, -dy - dz * tany)) return {};
    }
    
    return Interval {
        (tmax > tmin && tmax > 0.0f),
        tmin, tmax
    };
}

static Interval intersectPyramid(
    const float3& ray_o, const float3& ray_d,
    const float3& apex, const float3& axis_z, 
    const float3& axis_x, const float3& axis_y,
    float theta_x, float theta_y)
{
    // local basis coords
    float3 o = ray_o - apex;
    float ox = dot(o, axis_x), oy = dot(o, axis_y), oz = dot(o, axis_z);
    float dx = dot(ray_d, axis_x), dy = dot(ray_d, axis_y), dz = dot(ray_d, axis_z);

    float tanx = tanf(theta_x);
    float tany = tanf(theta_y);

    float tmin = 0.0f;
    float tmax = __FLT_MAX__;

    // f(t) = num + t*den ; we want f(t) <= 0 (inside the half-space)
    auto clip = [&](float num, float den) -> bool {
        const float EPS = __FLT_EPSILON__;
        if (fabs(den) < EPS) {
            // ray direction parallel to plane normal: f is constant
            return (num <= 0.0f); // if f(0) <= 0, ray is in that half-space for all t
        }
        float t = -num / den; // root where f(t) = 0
        if (!isfinite(t)) return false;
        if (den > 0.0f) {
            // f increases with t → solution is t <= root → constrain tmax
            if (t < tmax) tmax = t;
        } else {
            // den < 0: f decreases → solution is t >= root → raise tmin
            if (t > tmin) tmin = t;
        }
        return tmax > tmin;
    };

    // Ensure point has positive w (pyramid opens in +w direction)
    if (!clip(-oz, -dz)) return {};

    // Four side planes:
    // u - w*tanx <= 0  and  -u - w*tanx <= 0   (same idea for v)
    if (!clip( ox - oz * tanx,  dx - dz * tanx)) return {};
    if (!clip(-ox - oz * tanx, -dx - dz * tanx)) return {};
    if (!clip( oy - oz * tany,  dy - dz * tany)) return {};
    if (!clip(-oy - oz * tany, -dy - dz * tany)) return {};

    return Interval {
        (tmax > tmin && tmax > 0.0f),
        tmin, tmax
    };
}
