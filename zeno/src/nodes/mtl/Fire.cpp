#include <zeno/zeno.h>
#include <zeno/extra/ShaderNode.h>
#include <zeno/extra/GlobalState.h>
#include <zeno/types/PrimitiveObject.h>
#include <zeno/types/NumericObject.h>
#include <zeno/types/ShaderObject.h>
#include <cmath>
#include <cstdint>

namespace zeno {

// Three upright cards spaced 60 degrees apart and a horizontal core. The
// geometry is static. Only the material needs the current timeline frame.
struct MakeFire : INode {
    void apply() override {
        auto points = has_input("sources") ? get_input<PrimitiveObject>("sources") : nullptr;
        const size_t count = points ? points->size() : 1;
        const auto origin = get_input2<vec3f>("position");
        const float width = get_input2<float>("width");
        const float height = get_input2<float>("height");
        const auto seed = uint32_t(get_input2<int>("seed"));
        if (!(width > 0 && height > 0 && std::isfinite(width) && std::isfinite(height)) ||
            count > size_t(INT32_MAX) / 16)
            throw Exception("MakeFire requires positive finite dimensions and a valid point count");
        auto mesh = std::make_shared<PrimitiveObject>();
        mesh->resize(count * 16);
        mesh->tris.resize(count * 8);
        auto& color = mesh->add_attr<vec3f>("clr");
        auto& norm = mesh->add_attr<vec3f>("nrm");
        auto& uv0 = mesh->tris.add_attr<vec3f>("uv0");
        auto& uv1 = mesh->tris.add_attr<vec3f>("uv1");
        auto& uv2 = mesh->tris.add_attr<vec3f>("uv2");
        const auto* scales = points && points->has_attr("scale") ? &points->attr<float>("scale") : nullptr;
        for (size_t i = 0; i < count; ++i) {
            const vec3f foot = points ? origin + points->verts[i] : origin;
            const float scale = scales ? (*scales)[i] : 1.f;
            if (!(scale > 0 && std::isfinite(scale) && std::isfinite(foot[0]) &&
                  std::isfinite(foot[1]) && std::isfinite(foot[2])))
                throw Exception("MakeFire requires finite points and positive scales");
            uint32_t bits = seed + uint32_t(i) * 0x9e3779b9u;
            bits ^= bits >> 16;
            bits *= 0x7feb352du;
            bits ^= bits >> 15;
            const float phase = float(bits >> 8) / 16777216.f;
            const float w = width * scale, h = height * scale;
            // Stagger overlapping top cards. Coplanar hits at the same ray
            // distance cannot be visited separately by alpha continuation.
            const float coreHeight = (.14f + .06f*phase)*h;
            for (int plane = 0; plane < 4; ++plane) {
                const bool cap = plane == 3;
                const float a = (phase + plane) * 1.0471975512f;
                const vec3f right(std::cos(a), 0, std::sin(a));
                const vec3f side(-right[2], 0, right[0]);
                const vec3f up(0, 1, 0);
                const vec3f base = cap ? foot + coreHeight*up + (0.5f*w)*side : foot;
                const vec3f rise = cap ? (-w)*side : h*up;
                const int v = int(i)*16 + plane*4, t = v/2;
                for (int k = 0; k < 4; ++k) {
                    mesh->verts[v+k] = base + ((k&1) ? .5f*w : -.5f*w)*right + float(k>>1)*rise;
                    norm[v+k] = cap ? up : side;
                    color[v+k] = vec3f(phase, float(plane)/3.f, float(cap));
                }
                mesh->tris[t] = vec3i(v,v+1,v+2);
                mesh->tris[t+1] = vec3i(v+2,v+1,v+3);
                uv0[t] = vec3f(0,0,0);
                uv1[t] = uv1[t+1] = vec3f(1,0,0);
                uv2[t] = uv0[t+1] = vec3f(0,1,0);
                uv2[t+1] = vec3f(1,1,0);
            }
        }
        set_output("prim", std::move(mesh));
    }
};

ZENDEFNODE(MakeFire, {
    {
        {"prim", "sources", "", "Optional flame bases. A positive float scale per point scales both dimensions."},
        {"vec3f", "position", "0,0,0", "Base position or offset from the input points. Flames rise along local Y."},
        {"float", "width", "0.38"},
        {"float", "height", "0.6"},
        {"int", "seed", "42"},
    },
    {{"prim", "prim"}},
    {}, {"primitive"}
});

namespace {
constexpr char flameCode[] = R"FIRE(
#ifndef ZENO_FIRE_PROFILE
#define ZENO_FIRE_PROFILE
// Each graph can be linked into a separate OptiX callable in the same pipeline.
static __device__ float fireHash(unsigned x, unsigned y) {
    unsigned h = x*0x9e3779b9u + y*0x85ebca6bu;
    h = (h ^ (h>>16))*0x7feb352du;
    h = (h ^ (h>>15))*0x846ca68bu;
    return float(h>>8)*(2.f/16777216.f)-1.f;
}
static __device__ float fireNoise(float x,float y) {
    const float i=floorf(x), j=floorf(y);
    const unsigned a=unsigned(int(i)), b=unsigned(int(j));
    x-=i; y-=j;
    x=x*x*(3.f-2.f*x);
    y=y*y*(3.f-2.f*y);
    return (1.f-y)*((1.f-x)*fireHash(a,b)+x*fireHash(a+1,b))+
             y*((1.f-x)*fireHash(a,b+1)+x*fireHash(a+1,b+1));
}
static __device__ vec3 fireEmission(vec3 uv,vec3 card,float incidence,float t,float turbulence,vec3 tint) {
    // Sum of squared incidence across the vertical normals is 1.5 times
    // the horizontal ray length squared. The top card takes the remainder.
    const bool cap=card.z>.5f;
    const float weight=incidence*incidence*(cap?1.f:2.f/3.f);
    if(weight<.0001f) return vec3(0.f);
    const float s=card.x*143.f;
    t=t*(.88f+.24f*card.x)+s;
    const float u=2.f*uv.x-1.f, v=2.f*uv.y-1.f;
    const float h=cap?.17f:uv.y;
    const float id=s+card.y*25.f;
    const float flicker=fireNoise(s,4.7f*t);
    const float height=.78f+.12f*flicker+.07f*fireNoise(id,2.1f*t);
    const float y=h/height;
    const float rise=4.5f*h-4.3f*t;
    const float sway=fireNoise(id,rise*.67f)+.48f*fireNoise(id+7.f,1.3f*rise);
    const float x=u-y*(.31f*sway*turbulence);
    const float radial=cap?sqrtf(x*x+v*v):fabsf(x);
    const float b=cap?3.1f*v-t:rise;
    float n=fireNoise(id+4.3f*x,b);
    n+=.54f*fireNoise(id+10.f*x+n,2.1f*b+.5f*n);
    n+=.26f*fireNoise(id+22.f*x,4.1f*b+n);
    n+=.12f*fireNoise(id+46.f*x,8.f*b+n);
    // Narrow the hot core with height, allowing thin detached wisps.
    const float body=.54f+.12f*sinf(6.f*y)-.66f*y;
    const float contour=body-radial+turbulence*(.14f+.17f*y)*n;
    const float hot=__saturatef(contour*1.65f+.05f-.38f*y+.23f*n);
    const float sheet=__saturatef(contour*8.f+.17f)*(.51f+.72f*hot);
    const float halo=.10f*expf(-7.f*fabsf(contour));
    // Fade well before the four edges, including at HDR exposures.
    const float edge=1.f-(cap?sqrtf(u*u+v*v):fabsf(u));
    const float fade=__saturatef(edge*2.6f)*__saturatef(h*13.f)*__saturatef((1.f-h)*3.1f);
    const float envelope=fade*fade*__saturatef((1.23f-y)*3.f);
    const vec3 spectrum=vec3(1.f,.115f+.55f*hot*hot,.009f+.19f*hot*hot*hot);
    return tint*spectrum*(weight*envelope*(sheet+halo)*(1.f+.15f*flicker));
}
#endif
)FIRE";
}

struct ShaderFire : ShaderNodeClone<ShaderFire> {
    std::shared_ptr<NumericObject> secondsPerFrame;
    void apply() override {
        secondsPerFrame = std::make_shared<NumericObject>(float(getGlobalState()->frame_time));
        ShaderNode::apply();
    }
    int determineType(EmissionPass* em) override {
        em->determineType(secondsPerFrame.get());
        for (auto name : {"speed", "time", "turbulence"})
            if (em->determineType(get_input(name).get()) != 1)
                throw Exception("ShaderFire timing and turbulence require scalar values");
        if (em->determineType(get_input("tint").get()) != 3)
            throw Exception("ShaderFire tint requires a color");
        return 3;
    }
    void emitCode(EmissionPass* em) override {
        em->usesSceneFrame |= !has_input2<float>("speed") || get_input2<float>("speed") != 0.f;
        em->commonCode += flameCode;
        auto expr = [&](const char* key) { return em->determineExpr(get_input(key).get()); };
        auto time = expr("time") + " + float(params.sceneFrame)*" +
            em->determineExpr(secondsPerFrame.get()) + "*" + expr("speed");
        em->emitCode("fireEmission(vec3(att_uv), vec3(att_clr), float(att_incidence), " +
            time + ", " + expr("turbulence") + ", " + expr("tint") + ")");
    }
};

ZENDEFNODE(ShaderFire, {
    {
        {"float", "speed", "1", "Timeline speed. Set to zero to drive time manually."},
        {"float", "time", "0", "Time offset in seconds."},
        {"float", "turbulence", "1"},
        {"colorvec3f", "tint", "1,1,1"},
    },
    {{"shader", "out", "", "Connect to ShaderFinalize emission and enable additiveEmission on a MakeFire primitive."}},
    {}, {"shader"}
});

} // namespace zeno
