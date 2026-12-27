#pragma once
#include <OptiXToolkit/DemandLoading/DeviceContext.h>
#include <vector_types.h>
#include "TextureDelivery.h"
#include "TextureSampling.h"

namespace zeno_cluster_device {
enum MaterialFlags { AlphaMask=1, AlphaBlend=2, DoubleSided=4, Unlit=8 };
enum TextureSlot { BaseColor, MetallicRoughness, Normal, Emissive, Specular, SpecularColor, Transmission, Occlusion, TextureSlots };
enum NormalEncoding { NormalRgb=0, NormalXY=1 };
struct TextureBinding {
    int id=-1;
    unsigned int width=1,height=1;
    unsigned int swizzle=0x03020100u,flip=0;
    unsigned int normalEncoding=NormalRgb;
    unsigned int sampling=0;
    float transform[6]={1,0,0,0,1,0};
};
struct Material {
    float baseColor[4]={1,1,1,1},emission[3]={0,0,0},specularColor[3]={1,1,1};
    float metallic=1,roughness=1,normalScale=1,specular=1,ior=1.5f,transmission=0,alphaCutoff=.5f,occlusionStrength=1;
    unsigned int flags=0;
    // Compatible base/MR/normal maps share sampled primary demand priority.
    unsigned int feedbackSet[3]={0,0,0};
    TextureBinding textures[TextureSlots];
};
struct PlacementMaterials { unsigned int offset,count; float transform[12]; };
// Generated tails of base-only images are fallbacks, never authored shading LOD.
constexpr unsigned int GeneratedCoarse = 1u << 31;
struct CoarseTexture { unsigned long long texture; unsigned int layer, firstLevel; };
struct MaterialLaunch {
    // Launch parameters must remain POD: OptiX declares Params __constant__.
    const Material* materials;
    const PlacementMaterials* placements;
    const unsigned int* materialIds;
    unsigned int materialCount,placementCount;
    unsigned int* missing;
    unsigned int missingMask;
    unsigned int reuseTriangleVertices;
    unsigned int opaqueShadowFastPath;
    unsigned int denseCoarseSampling;
    unsigned int diagnostics;
    unsigned int twoSidedOpaque;
    const CoarseTexture* coarseTextures;
    unsigned int* textureHistory;
    unsigned int* primaryReferences;
    unsigned char* primaryCoverage; // Optional diagnostic: touched/missing bits per pixel.
    unsigned int* lookAheadReferences;
    float3 lookAheadEye,lookAheadRight,lookAheadUp,lookAheadFront;
    float lookAheadSpread;
    unsigned int lookAheadPhase;
    TextureDemand* demandImportance;
    unsigned int minMip;
    unsigned int residencyEpoch;
    unsigned int materialSets;
    demandLoading::DeviceContext textures;
};
}
