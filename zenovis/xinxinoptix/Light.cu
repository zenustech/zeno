#include <optix.h>
#include <cuda/random.h>
#include <cuda/helpers.h>

#include "optixPathTracer.h"
#include "TraceStuff.h"
#include "zeno/types/LightObject.h"
#include "zxxglslvec.h"
#include "DisneyBRDF.h"

#include "Shape.h"
#include "Light.h"
#include "Sampling.h"
#include "LightTree.h"
#include "DlssReflection.h"

static __inline__ __device__ bool isPlaneLightGAS(uint instanceId) {
    return ( instanceId == 1 );
}

static __inline__ __device__ bool isTriangleLightGAS(uint instanceId) {
    return ( instanceId == 0 );
}

#ifdef ZENO_SPHERE_LIGHT_INTERSECTION
extern "C" __global__ void __intersection__sphere_light() {
    const uint index=params.firstSphereLightIdx+optixGetPrimitiveIndex();
    if (index>=params.num_lights) return;
    const auto& sphere=params.lights[index].sphere;
    const float3 origin=optixGetObjectRayOrigin();
    const float3 d=optixGetObjectRayDirection();
    float t0,t1;
    if (!sphere.Intersect(origin,d,t0,t1)) return;
    // Rejected or previously visited entry hits must still allow the exit.
    if (t0>optixGetRayTmin() && t0<optixGetRayTmax() && optixReportIntersection(t0,0)) return;
    if (t1>optixGetRayTmin() && t1<optixGetRayTmax() && t1!=t0) optixReportIntersection(t1,0);
}
#endif

extern "C" __global__ void __closesthit__radiance()
{
    RadiancePRD* prd = getPRD();
    
    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint        primitiveIndex = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    // HitGroupData* rt_data = (HitGroupData*)optixGetSbtDataPointer();
    // auto zenotex = rt_data->textures;

    auto instanceId = optixGetInstanceId();

    if (params.num_lights == 0) {
        prd->depth += 1;
        prd->done = true;
        return;
    }

    uint light_index = 0;
    bool ignore = false;
    const auto pType = optixGetPrimitiveType();
    if (instanceId == 2) {
        ignore = params.firstSphereLightIdx == UINT_MAX;
        light_index = primitiveIndex + params.firstSphereLightIdx;

    } else {

        if (isPlaneLightGAS(instanceId)) {

            ignore = params.firstRectLightIdx == UINT_MAX;
            auto rect_idx = primitiveIndex / 2;
            light_index = rect_idx + params.firstRectLightIdx;

        } else if (isTriangleLightGAS(instanceId)) {

            ignore = params.firstTriangleLightIdx == UINT_MAX;
            light_index = primitiveIndex + params.firstTriangleLightIdx;

        } else { ignore = true; }
    }

    if (ignore) {
        prd->alphaHit = true;
        prd->_tmin_ = optixGetRayTmax();
        return;
    }

    light_index = min(light_index, params.num_lights - 1);
    auto& light = params.lights[light_index];

    vec3 light_normal {};

    if (instanceId == 2) {
        light_normal = normalize(P - light.sphere.center);
    } else {
        light_normal = light.N;
    }

    auto visible = (light.config & zeno::LightConfigVisible);

    if (!visible && prd->depth == 0) {
        prd->alphaHit = true;
        prd->_tmin_ = optixGetRayTmax();
        return;
    }

    float3 lightDirection = optixGetWorldRayDirection(); //light_pos - P;
    float  lightDistance  = optixGetRayTmax();  //length(lightDirection);

    LightSampleRecord lsr;

    if (light.type != zeno::LightType::Diffuse) {
        if (prd->depth > 0) {
            prd->alphaHit = true;
            prd->_tmin_ = optixGetRayTmax();
            return;
        }
        lsr.PDF = 1.0f;
        lsr.isDelta = true;
    }

    const auto lightShape = light.shape;
    const auto shadingP = ray_orig + params.cam.eye;

	const auto rectUV = [&]() -> float2 {
		float2 uv0, uv1, uv2;
		if (primitiveIndex % 2 == 0) {
			uv0 = float2{0, 0};
			uv1 = float2{1, 0};
			uv2 = float2{1, 1};
		} else {
			uv0 = float2{0, 0};
			uv1 = float2{1, 1};
			uv2 = float2{0, 1};
		}

		float2 barys = optixGetTriangleBarycentrics();
		return interp(barys, uv0, uv1, uv2);
	};

	const auto insideEllipse = [&]() -> bool {
		float2 uv = rectUV();
		auto uvd = uv - 0.5f;
		return length(uvd) <= 0.5f;
	};

    if (lightShape != zeno::LightShape::Ellipse) 
    {
        prd->maxDistance = optixGetRayTmax(); 
    } else {

        if (insideEllipse()) {
            prd->maxDistance = optixGetRayTmax();
        } else {
            prd->alphaHit = true;
            prd->_tmin_ = optixGetRayTmax();
            return;
        }
    }

    if (prd->test_distance) {
        prd->done = true;
        prd->_tmax_ = optixGetRayTmax();
        prd->test_distance = false;
        return;
    }

	switch (lightShape) {
	case zeno::LightShape::Ellipse:
	case zeno::LightShape::Plane: {
    
		lsr.uv = rectUV();

		if (prd->depth > 0) {

            const auto frame=light.planar.frame(light.N);
            if (lightShape == zeno::LightShape::Ellipse) {
                lsr.PDF = EllipseShape{frame}.SpreadPdfAsLight(shadingP, lsr.uv, lightDistance, light.spreadMajor);
            } else {
                lsr.PDF = RectShape{frame}.SpreadPdfAsLight(shadingP, lsr.uv, lightDistance, light.spreadMajor);
                if (!isfinite(lsr.PDF)) return;
            }
		}

		lsr.n = light.N;
		lsr.NoL = dot(light.N, -ray_dir);

		lsr.dir = lightDirection;
		lsr.dist = lightDistance;
		lsr.p = ray_orig + ray_dir * lightDistance;
		break;
	}
    case zeno::LightShape::Sphere: {
        light.sphere.EvalAfterHit(&lsr, lightDirection, lightDistance, shadingP);
        cihouSphereLightUV(lsr, light); break;
    }
    case zeno::LightShape::TriMesh: {
    
        float2 bary2 = optixGetTriangleBarycentrics();
        float3 bary3 = { 1.0f-bary2.x-bary2.y, bary2.x, bary2.y };
        
        float3* normalBuffer = reinterpret_cast<float3*>(params.triangleLightNormalBuffer);
        float2* coordsBuffer = reinterpret_cast<float2*>(params.triangleLightCoordsBuffer);
        light.triangle.EvalAfterHit(&lsr, lightDirection, lightDistance, shadingP, prd->geometryNormal, bary3, normalBuffer, coordsBuffer);
        break;
    }
    default: return;
    }

    if (light.spreadNormalize!=0.0f && light.spreadMajor < 1.0f && prd->depth > 0) {
        lsr.intensity *= light_spread_attenuation(lsr, light);
    }

    if (!cihouMaxDistanceContinue(lsr, light)) { return; }
    const auto rgba = cihouLightEmission(lsr, light, prd->depth);
    if (rgba.w<=0.0f || (rgba.w<1.0f && prd->rndf()>=rgba.w)) {
        prd->alphaHit = true;
        prd->maxDistance = FLT_MAX;
        prd->_tmin_ = optixGetRayTmax();
        return;
    }
    // Opacity was already applied by stochastic acceptance. NEE needs the
    // premultiplied value; an accepted BSDF/camera hit needs unpremultiplied L.
    const float3 emission = *(const float3*)&rgba / rgba.w;

    if (light.config & zeno::LightConfigDoubleside) {
        lsr.NoL = abs(lsr.NoL);
    }

    const auto previousLightPoint = [&]() {
        // P and the previous hit are relative to their respective cameras.
        float3 previous = P + (params.cam.eye - params.dlss_previous_camera.eye);
        if (params.dlss.lightPreviousMinusCurrent && lightShape != zeno::LightShape::TriMesh)
            previous += params.dlss.lightPreviousMinusCurrent[light_index];
        return previous;
    };

    if (visible && 0==prd->depth ) {
        if (prd->denoise) {
            float3 normal = lsr.n;
            const float normalLength2 = dot(normal, normal);
            if (!(normalLength2 > 0.f) || !isfinite(normalLength2)) normal = light.N;
            normal = normalize(normal);
            if (dot(normal, ray_dir) > 0.f) normal = -normal;
            // A visible emitter has no reflective BRDF, but still has a surface
            // normal, depth and motion for reconstruction and disocclusion.
            prd->denoiser_albedo = denoiserPack3(make_float3(0.f));
            prd->denoiser_normal = denoiserPack3(normal);
            if (params.dlss.enabled) {
                const auto pixel = optixGetLaunchIndex();
                const unsigned image = pixel.y * params.width + pixel.x;
                const unsigned guide = (params.height - 1 - pixel.y) * params.width + pixel.x;
                params.normal_buffer[image].w = denoiserHalf(1.f);
                if (params.dlss.historyValid) {
                    const float3 previous = previousLightPoint();
                    params.dlss.motion[guide] = make_float2(previous.x, previous.y);
                    params.dlss.depth[guide] = previous.z;
                }
            }
        }
        prd->radiance = emission;
        if (lightShape == zeno::LightShape::Sphere)
            prd->radiance *= lsr.NoL > _FLT_EPL_ ? lsr.intensity : 0.0f;
        prd->_tmax_ = optixGetRayTmax();
        prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::Terminal);
        prd->done = true;
        prd->depth = 1;
        prd->attenuation = vec3(1.0f); 
        return;
    }

    if (lightShape == zeno::LightShape::Sphere && !(lsr.NoL > _FLT_EPL_)) {
        prd->alphaHit = true;
        prd->_tmin_ = optixGetRayTmax();
        prd->maxDistance = FLT_MAX;
        return;
    }

    if (params.dlss.enabled && params.dlss.reflectionMotion && prd->denoise &&
        prd->depth == 1 && lsr.NoL > _FLT_EPL_) {
        const auto pixel = optixGetLaunchIndex();
        const unsigned image = pixel.y * params.width + pixel.x;
        const unsigned guide = (params.height - 1 - pixel.y) * params.width + pixel.x;
        const float3 previous = previousLightPoint();
        dlssWriteReflection(params, guide, image, ray_orig, P, previous, true);
        prd->denoise = false;
    }

    if (light.falloffExponent != 2.0f) {
        lsr.intensity *= powf(lsr.dist, 2.0f-light.falloffExponent);
    }

    if (lsr.NoL > _FLT_EPL_) {

        auto lightTree = reinterpret_cast<pbrt::LightTreeSampler*>(params.lightTreeSampler);
        const float groupPMF = params.lightSelection.pmf(LightSelection::Group::Local);
        // If NEE cannot sample this group, a BSDF hit still contributes fully.
        const float PMF = groupPMF > 0.0f && lightTree != nullptr ?
        lightTree->PMF(reinterpret_cast<const Vector3f&>(shadingP),
                       reinterpret_cast<const Vector3f&>(prd->geometryNormal), light_index) : 0.0f;
        auto lightPickPDF = groupPMF * PMF;

        if (lightPickPDF < 0.0f || !isfinite(lightPickPDF)) {
            lightPickPDF = 0.0f;
        }
        
        float lightPDF = lightPickPDF * lsr.PDF;
        float scatterPDF = prd->samplePdf; //BxDF PDF from previous hit
        float misWeight = 1.0f;
        
        if (!lsr.isDelta) {
            misWeight = BRDFBasics::PowerHeuristic(scatterPDF, lightPDF);
        }

        prd->radiance = lsr.intensity * emission * misWeight;
        // if (scatterPDF > __FLT_DENORM_MIN__) {
        //     prd->radiance /= scatterPDF;
        // }
        auto tmp = float3{1, 1, 1};
        prd->updateAttenuation(tmp);
        prd->radianceCache.event = static_cast<uint8_t>(RadianceCacheEvent::Terminal);

        if (!prd->alphaHit) { // non block for secondary
            prd->_tmin_ = optixGetRayTmax();
            prd->_tmax_ = FLT_MAX;
        }
    }
    return;
}

#ifdef ZENO_PLANAR_RADIANCE_ANYHIT
extern "C" __global__ void __anyhit__planar_radiance()
{
    if (!isPlaneLightGAS(optixGetInstanceId()) || params.firstRectLightIdx == UINT_MAX) return;
    const uint index = params.firstRectLightIdx + optixGetPrimitiveIndex() / 2;
    if (index >= params.num_lights) return;

    // Reject the back face before closest-hit advances tmin past a coincident front face.
    const auto& light = params.lights[index];
    if (!(light.config & (zeno::LightConfigDoubleside | zeno::LightConfigVisible)) &&
        light.type == zeno::LightType::Diffuse && dot(light.N, -optixGetWorldRayDirection()) <= 0.0f)
        optixIgnoreIntersection();
}
#endif

extern "C" __global__ void __anyhit__shadow_cutout()
{
    const OptixTraversableHandle gas = optixGetGASTraversableHandle();
    const uint           sbtGASIndex = optixGetSbtGASIndex();
    const uint          primitiveIdx = optixGetPrimitiveIndex();

    const float3 ray_orig = optixGetWorldRayOrigin();
    const float3 ray_dir  = optixGetWorldRayDirection();
    // const float3 P = ray_orig + optixGetRayTmax() * ray_dir;

    auto instanceId = optixGetInstanceId();

    ShadowPRD* prd = getPRD<ShadowPRD>();

    if (params.num_lights == 0) {
        optixIgnoreIntersection();
        return;
    }

    uint light_index = 0;
    vec3 light_normal {};

    bool ignore = false;
    const auto pType = optixGetPrimitiveType();

    if (instanceId == 2) {

        ignore = params.firstSphereLightIdx == UINT_MAX;
        light_index = primitiveIdx + params.firstSphereLightIdx;
    } else {

        if (isTriangleLightGAS(instanceId)) {
            ignore = params.firstTriangleLightIdx == UINT_MAX;
            light_index = primitiveIdx + params.firstTriangleLightIdx;
        } else if (isPlaneLightGAS(instanceId)) {
            ignore = params.firstRectLightIdx == UINT_MAX;
            light_index = primitiveIdx / 2 + params.firstRectLightIdx;
        } else {
            ignore = true;
        }
    }

    if (light_index == prd->lightIdx) {
        ignore = true;
    }

    if (ignore) {
        optixIgnoreIntersection();
        return;
    }

    light_index = min(light_index, params.num_lights - 1);
    auto& light = params.lights[light_index];

    bool visible = (light.config & zeno::LightConfigVisible);

    if (zeno::LightShape::Ellipse == light.shape) {
        LightSampleRecord lsr;
        auto rayorig = ray_orig + params.cam.eye;
        const auto frame=light.planar.frame(light.N);
        visible &= EllipseShape{frame}.hitAsLight(&lsr, rayorig, ray_dir);
    }

    if (visible) {
        prd->attanuation = {};
        optixTerminateRay();
    }

    optixIgnoreIntersection();
    return;
}
