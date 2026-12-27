#include <zeno/zeno.h>
#include <zeno/extra/ShaderNode.h>
#include <zeno/types/StringObject.h>
#include <zeno/types/ShaderObject.h>
#include <zeno/types/MaterialObject.h>
#include <zeno/types/ListObject.h>
#include <zeno/types/TextureObject.h>
#include <zeno/utils/string.h>
#include <zeno/utils/logger.h>
#include <zeno/types/UserData.h>

#include <tinygltf/json.hpp>
#include <algorithm>
#include <cmath>

namespace zeno {

namespace {
// Use the same scalar expression path as connected shader nodes. This keeps
// foam in the compact callable and lets either socket be overridden alone.
struct WaterChannel : ShaderNodeClone<WaterChannel> {
    std::shared_ptr<IObject> base,amount;
    bool transmission=false;
    int determineType(EmissionPass* em) override {
        if(em->determineType(base.get())!=1 || em->determineType(amount.get())!=1)
            throw zeno::Exception("ShaderWater foam controls must be scalar");
        return 1;
    }
    void emitCode(EmissionPass* em) override {
        const auto v=em->determineExpr(base.get());
        const auto a=em->determineExpr(amount.get());
        if(transmission)
            em->emitCode(v+" * (1.0 - clamp(float(att_waterFoam) + float(att_waterBubbles) * "+a+", 0.0, 1.0))");
        else
            em->emitCode("clamp(float(att_waterFoam), 0.0, 1.0) * ("+a+" - "+v+") + "+v);
    }
};
}

struct ShaderFinalize : INode {
    void apply() override { emitSurface(false); }

protected:
    void emitSurface(bool water) {
        EmissionPass em;

        if (has_input("commonCode"))
            em.commonCode += get_input<StringObject>("commonCode")->get();

        // Linked expressions must be registered before finalizeCode emits temporaries.
        std::string switches;
        bool mayReceiveShadow = false;
        bool mayBeHair = false;
        for (const std::string input : {"scatterStep", "flatness", "shadowReceiver", "thin",
                                       "doubleSide", "emission_only", "isHair"}) {
            const bool receiver = input == "shadowReceiver";
            std::string expr;
            if (has_input<ShaderObject>(input)) {
                if (receiver) mayReceiveShadow = true;
                if (input == "isHair") mayBeHair = true;
                auto link = get_input<ShaderObject>(input);
                const auto type = em.determineType(link.get());
                expr = em.determineExpr(link.get());
                if (type == TypeHint.at("float"))
                    expr += receiver ? " > 0.0" : " > 0.5";
                else if (type != TypeHint.at("bool"))
                    throw zeno::Exception(input + " requires a bool or scalar");
            } else {
                const bool enabled = has_input2<float>(input)
                    ? get_input2<float>(input) > (receiver ? 0.f : 0.5f)
                    : get_input2<bool>(input, false);
                if (receiver) mayReceiveShadow = enabled;
                if (input == "isHair") mayBeHair = enabled;
                expr = enabled ? "true" : "false";
            }
            switches += "bool mat_" + (input == "emission_only" ? "emissionOnly" : input) + " = " + expr + ";\n";
        }

        const bool foam=water && get_input2<bool>("autoFoam",true);
        auto channel=[&](const std::string& name,float fallback,bool transmission) -> std::shared_ptr<IObject> {
            auto value=get_input<IObject>(name,std::make_shared<NumericObject>(fallback));
            if(!foam || inputBounds.count(name) || has_input<ShaderObject>(name))return value;
            WaterChannel node;
            node.transmission=transmission;
            node.base=std::move(value);
            node.amount=get_input<IObject>(transmission?"bubbleOpacity":"foamRoughness",
                std::make_shared<NumericObject>(transmission?.115f:.66f));
            return std::make_shared<ShaderObject>(&node);
        };

        auto code = em.finalizeCode({
            {1, "mat_base"},
            {3, "mat_basecolor"},
            {1, "mat_roughness"},
            {1, "mat_metallic"},
            {3, "mat_metalColor"},
            {1, "mat_specular"},
            {1, "mat_specularTint"},
            {1, "mat_anisotropic"},
            {1, "mat_anisoRotation"},

            {1, "mat_subsurface"},
            {3, "mat_sssParam"},
            {1, "mat_sssScale"},
            {3, "mat_sssColor"},
            {1, "mat_scatterDistance"},

            {1, "mat_sheen"},
            {1, "mat_sheenTint"},

            {1, "mat_clearcoat"},
            {3, "mat_clearcoatColor"},
            {1, "mat_clearcoatRoughness"},
            {1, "mat_clearcoatIOR"},

            {1, "mat_specTrans"},
            {1, "mat_F0"},
            {3, "mat_transColor"},
            {3, "mat_transTint"},
            {1, "mat_transTintDepth"},
            {1, "mat_transDistance"},
            {3, "mat_transScatterColor"},
            {1, "mat_ior"},

            {1, "mat_diffraction"},
            {3, "mat_diffractColor"},

            {1, "mat_shadowTerminatorOffset"},
            {3, "mat_normal"},
            {1, "mat_displacement"},
            {1, "mat_smoothness"},
            {1, "mat_emissionIntensity"},
            {3, "mat_emission"},
            {3, "mat_reflectance"}, 
            {1, "mat_opacity"},
            {1, "mat_thickness"},
            {1, "mat_HairRough2"},
            {1, "mat_FurCoat"}
        }, {
            get_input<IObject>("base", std::make_shared<NumericObject>(float(1.0f))),
            get_input<IObject>("basecolor", std::make_shared<NumericObject>(vec3f(1.0f))),
            channel("roughness",water?.02f:.4f,false),
            get_input<IObject>("metallic", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("metalColor", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("specular", std::make_shared<NumericObject>(float(0.5f))),//for disney principled model specular shall be 0.5
            get_input<IObject>("specularTint", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("anisotropic", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("anisoRotation", std::make_shared<NumericObject>(float(0.0f))),

            get_input<IObject>("subsurface", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("sssRadius", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("sssScale", std::make_shared<NumericObject>(float(1.0f))),
            get_input<IObject>("sssColor", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("scatterDistance", std::make_shared<NumericObject>(float(10000))),

            get_input<IObject>("sheen", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("sheenTint", std::make_shared<NumericObject>(float(0.5f))),

            get_input<IObject>("clearcoat", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("clearcoatColor", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("clearcoatRoughness", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("clearcoatIOR", std::make_shared<NumericObject>(float(1.5f))),

            channel("specTrans",water?1.f:0.f,true),
            get_input<IObject>("specF0", std::make_shared<NumericObject>(water ? .02037318f : .04f)),
            get_input<IObject>("transColor", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("transTint", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("transTintDepth", std::make_shared<NumericObject>(float(10000.0f))),
            get_input<IObject>("transDistance", std::make_shared<NumericObject>(float(1.0f))),
            get_input<IObject>("transScatterColor", std::make_shared<NumericObject>(vec3f(1.0f))),
            get_input<IObject>("ior", std::make_shared<NumericObject>(water ? 1.333f : 1.5f)),

            get_input<IObject>("diffraction", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("diffractColor", std::make_shared<NumericObject>(vec3f(0.0f))),

            get_input<IObject>("shadowTerminatorOffset", std::make_shared<NumericObject>(float(0.0f))), 
            get_input<IObject>("normal", std::make_shared<NumericObject>(vec3f(0, 0, 1))),
            get_input<IObject>("displacement", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("smoothness", std::make_shared<NumericObject>(float(1.0f))),
            get_input<IObject>("emissionIntensity", std::make_shared<NumericObject>(float(1))),
            get_input<IObject>("emission", std::make_shared<NumericObject>(vec3f(0))),
            get_input<IObject>("reflectance", std::make_shared<NumericObject>(vec3f(1))),
            get_input<IObject>("opacity", std::make_shared<NumericObject>(float(0.0))),
            get_input<IObject>("thickness", std::make_shared<NumericObject>(float(0.0f))),
            get_input<IObject>("HairRough2", std::make_shared<NumericObject>(float(1.0f))),
            get_input<IObject>("FurCoat", std::make_shared<NumericObject>(float(0.0f)))
        });
        code += switches;
        auto commonCode = em.getCommonCode();

        auto sssRadiusMethod = get_input2<std::string>("sssType", "Fixed");
        if (sssRadiusMethod == "Fixed") {
            code += "bool sssFxiedRadius = true;\n";
        } else {
            code += "bool sssFxiedRadius = false;\n";
        }

        auto mtl = std::make_shared<MaterialObject>();
        mtl->mtlidkey = get_input2<std::string>("mtlid");
        mtl->frag = std::move(code);

        nlohmann::json j;
        if (em.usesSceneFrame) j["usesSceneFrame"] = true;
        // AOV color is constant per material and independent of the BSDF.
        const auto mask = get_input2<vec3i>("mask_value", vec3i(0));
        if (mask[0] || mask[1] || mask[2])
            j["maskRGB"] = {mask[0], mask[1], mask[2]};
        if (has_input2<float>("opacity")) {
            auto opacity = get_input2<float>("opacity"); // It's actually transparency not opacity
            opacity = max(0.0f, 1.0f - opacity);
            j["opacity"] = opacity;
            if (!mayReceiveShadow && !mayBeHair && opacity > 0.f && opacity < 1.f)
                j["shadowTransparency"] = get_input2<float>("opacity");
        }
        if (mayReceiveShadow)
            j["opacity"] = 2.0f;
        if (get_input2<bool>("additiveEmission", false)) {
            j["additiveEmission"] = true;
            j["opacity"] = 0.f;
            j["shadowTransparency"] = 1.f;
        }
        const auto caustic = get_input2<std::string>("caustic:", "none");
        j["causticReceiver"] = caustic == "receiver";
        j["causticCaster"] = caustic == "caster";
        if (water) {
            // Numeric inputs may be driven by the scene graph. These controls
            // are uniform for a body of water and never enter its callable.
            auto direction = get_input2<vec3f>("causticLightDirection", vec3f(0.f));
            const float len = std::hypot(direction[0], direction[1], direction[2]);
            if (!std::isfinite(len)) throw zeno::Exception("Invalid ShaderWater light direction");
            direction = len > 1.e-6f ? direction / len : vec3f(0.f);
            auto parameter = [&](const char* name, float fallback, float lo, float hi) {
                const float x = get_input2<float>(name, fallback);
                if (!std::isfinite(x)) throw zeno::Exception(std::string("Invalid ShaderWater ") + name);
                return std::clamp(x, lo, hi);
            };
            // Refraction uses a minimum filter radius. Reflection uses the
            // pitch of its beam grid. Keep the two scales independent internally.
            const auto quality = get_input2<std::string>("causticQuality", "Medium");
            struct Sampling { float radius, pitch; };
            const Sampling samples = quality == "Low"   ? Sampling{.16f, .04f} :
                                     quality == "High"  ? Sampling{.05f, .022f} :
                                     quality == "Ultra" ? Sampling{.03125f, .015625f} :
                                                          Sampling{.09f, .025f};
            const float refraction=parameter("causticStrength",1.f,0.f,4.f);
            const float reflection=parameter("reflectionCausticStrength",0.f,0.f,8.f);
            // Presence of this block enables the two-segment light path for
            // every receiver, even when both strengths would evaluate to zero.
            if (refraction>0.f || reflection>0.f) j["waterCaustics"] = {
                {"ior", has_input<ShaderObject>("ior") ? 0.f : parameter("ior", 1.333f, 1.f, 5.f)},
                {"lightDirection", {direction[0], direction[1], direction[2]}},
                {"cosAngle", std::cos(parameter("causticLightAngle", 2.f, .05f, 30.f) * .01745329252f)},
                {"strength", refraction},
                {"spacing", samples.radius},
                {"reflectionStrength", reflection},
                {"reflectionDistance", parameter("reflectionCausticDistance", 3.2f, 0.f, 100.f)},
                {"reflectionSpacing", samples.pitch},
                {"reflectionRoughness", has_input<ShaderObject>("roughness") ? .02f : parameter("roughness", .02f, 0.f, 1.f)},
                {"focusDepth", parameter("focusDepth", 4.f, .05f, 100.f)},
                {"fadeDepth", parameter("fadeDepth", 22.f, .1f, 1000.f)}
            };
        }
        mtl->parameters = j.dump();

        if (has_input("extensionsCode"))
            mtl->extensions = get_input<zeno::StringObject>("extensionsCode")->get();

        {
            if (has_input("tex2dList")) {
                auto tex2dList = get_input<ListObject>("tex2dList")->get<zeno::Texture2DObject>();
                if (!tex2dList.empty() && !em.tex2Ds.empty()) {
                    throw zeno::makeError("Can not use both way!");
                }
                for (const auto& tex: tex2dList) {
                    em.tex2Ds.push_back(tex);
                }
            }
            if (!em.tex2Ds.empty()) {
                for (const auto& tex: em.tex2Ds) {
                    mtl->tex2Ds.push_back(tex);
                }
                auto texCode = "uniform sampler2D zenotex[32]; \n";
                mtl->common.insert(0, texCode);
            }
        }

        mtl->common = std::move(commonCode);
        set_output("mtl", std::move(mtl));
    }
};

// Share the Disney material generator, including linked shader expressions,
// compact callables and parameter-only RunMaterial edits.
struct ShaderWater : ShaderFinalize {
    void apply() override { emitSurface(true); }
};

ZENDEFNODE(ShaderWater, {
    {
        {"group-line", "Surface"},
        {"string", "mtlid", "Water"},
        {"float", "roughness", "0.02"},
        {"float", "ior", "1.333"},
        {"float", "specular", "0.5"},
        {"float", "specF0", "0.02037318"},
        {"float", "specTrans", "1"},
        {"colorvec3f", "basecolor", "1,1,1"},
        {"colorvec3f", "transColor", "1,1,1"},
        {"colorvec3f", "transTint", "0.68,0.91,0.96"},
        {"float", "transTintDepth", "1"},
        {"vec3f", "normal", "0,0,1"},
        {"group-line", "Foam and bubbles"},
        {"bool", "autoFoam", "1", "Apply foam to unconnected roughness and transmission. A connection replaces that channel."},
        {"float", "foamRoughness", "0.66", "Roughness at full surface foam coverage."},
        {"float", "bubbleOpacity", "0.115", "Transmission loss from submerged bubbles."},
        {"group-line", "Caustics (zero direction is Auto)"},
        {"vec3f", "causticLightDirection", "0,0,0", "World direction toward the light. Auto uses the strongest distant light or the HDR sky highlight."},
        {"float", "causticLightAngle", "2", "Half-angle in degrees for matching the light direction. The light itself sets its apparent size."},
        {"enum Low Medium High Ultra", "causticQuality", "Medium", "Controls underwater detail and reflected light sampling. Finer settings can narrow coverage on large surfaces."},

        {"group-line", "Refraction"},
        {"float", "causticStrength", "1", "Set to zero to disable underwater focusing."},
        {"float", "focusDepth", "4", "Maximum depth for focusing in water units."},
        {"float", "fadeDepth", "22", "Depth where caustics fully fade out."},

        {"group-line", "Reflection"},
        {"float", "reflectionCausticStrength", "0", "Strength of focused light above water. Set to zero to disable reflected caustics."},
        {"float", "reflectionCausticDistance", "3.2", "Maximum reflected light travel in water units."},
    },
    {
        {"MaterialObject", "mtl"},
    },
    {},
    {"shader"},
});

ZENDEFNODE(ShaderFinalize, {
    {
        {"float", "base", "1"},
        {"colorvec3f", "basecolor", "1,1,1"},
        {"float", "roughness", "0.4"},
        {"float", "metallic", "0.0"},
        {"colorvec3f", "metalColor","1.0,1.0,1.0"},
        {"float", "specular", "1.0"},
        {"float", "specularTint", "0.0"},
        {"float", "anisotropic", "0.0"},
        {"float", "anisoRotation", "0.0"},

        {"float", "subsurface", "0.0"},
        {"enum Fixed Adaptive", "sssType", "Fixed"},
        {"colorvec3f", "sssRadius", "1.0,1.0,1.0"},
        {"float", "sssScale", "1.0"},
        {"colorvec3f", "sssColor", "1.0,1.0,1.0"},
        {"float", "scatterDistance", "10000"},
        {"bool", "scatterStep", "0"},

        {"float", "sheen", "0.0"},
        {"float", "sheenTint", "0.0"},

        {"float", "clearcoat", "0.0"},
        {"vec3f", "clearcoatColor", "1.0,1.0,1.0"},
        {"float", "clearcoatRoughness", "0.0"},
        {"float", "clearcoatIOR", "1.5"},

        {"float", "specTrans", "0.0"},
        {"float", "specF0", "0.04"},
        {"colorvec3f", "transColor", "1.0,1.0,1.0"},
        {"colorvec3f", "transTint", "1.0,1.0,1.0"},
        {"float", "transTintDepth", "10000.0"},
        {"float", "transDistance", "10.0"},
        {"colorvec3f", "transScatterColor", "1.0,1.0,1.0"},
        {"float", "ior", "1.3"},

        {"float", "diffraction", "0.0"},
        {"vec3f", "diffractColor", "0.0,0.0,0.0"},

        {"bool", "flatness", "0"},
        {"bool", "shadowReceiver", "0"},
        {"float", "shadowTerminatorOffset", "0.0"},
        {"bool", "thin", "0"},
        {"bool", "doubleSide", "0"},
        {"vec3f", "normal", "0,0,1"},
        {"float", "displacement", "0"},
        {"float", "smoothness", "1.0"},
        {"float", "emissionIntensity", "1"},
        {"colorvec3f", "emission", "0,0,0"},
        {"bool", "emission_only", "0"},
        {"bool", "additiveEmission", "0", "Add emission along the ray and continue through the surface without shading or casting a shadow."},
        {"vec3f", "reflectance", "1,1,1"},
        {"float", "opacity", "0"},
        {"float", "thickness", "0.0"},
        {"bool", "isHair", "0"},
        {"float", "HairRough2", "1.0"},
        {"float", "FurCoat", "0.0"},
        {"string", "commonCode"},
        {"string", "extensionsCode"},
        {"string", "mtlid", "Mat1"},
        {"list", "tex2dList"},//TODO: bate's asset manager
        {"vec3i", "mask_value", "0,0,0"},
    },
    {
        {"MaterialObject", "mtl"},
    },
    {
        {"enum CUDA", "backend", "CUDA"},
        {"enum none caster receiver", "caustic", "none"},
    },
    {"shader"},
});


}
