#include <optix.h>
#include <cuda/helpers.h>
#include <sutil/vec_math.h>
#include "optixPathTracer.h"
extern "C" { extern __constant__ Params params; }
#include "ClusterTextureSampling.h"
#include "ClusterTextureSamplingImpl.h"

// Keep the library module in the linked pipeline without adding an SBT record.
extern "C" __global__ void __raygen__clusterTextureLibrary() {}
