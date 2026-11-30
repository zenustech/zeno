# DLSS viewport denoising

Zeno supports DLSS Ray Reconstruction through NGX's CUDA API,
following [NVIDIA's optix-subd sample](https://github.com/NVIDIA/optix-subd).
OptiX traces the scene; DLSS reconstructs the noisy HDR image before exposure,
tone mapping, and viewport display. It can reconstruct the full viewport from
the reduced interaction resolution. Frame generation is not enabled.

## Build

Build with the usual OptiX dependencies and add:

```text
-DZENO_ENABLE_OPTIX=ON -DZENO_ENABLE_DLSS=ON
```

DLSS support is optional and defaults to OFF. When enabled, CMake downloads SDK
310.9.16 with a pinned SHA256 checksum into the build directory. For offline builds,
set `-DZENO_DLSS_ROOT=/path/to/DLSS-310.9.16` instead. Use an SDK containing the CUDA
Ray Reconstruction headers, NGX loader library, and release runtime. SDK binaries
are not vendored in this repository.

The build copies `nvngx_dlssd.dll` (Windows x64) or `libnvidia-ngx-dlssd.so` (Linux
x86_64) beside the executables. Installation includes the runtime and SDK license.
A compatible NVIDIA RTX GPU and driver are required at runtime (driver 580 or newer
for DLSS 4.5 Ray Reconstruction). Initialization,
capability, or evaluation failures log a reason and use OptiX denoising.

## Use

In Preferences > Ray Tracing, enable **Denoise** and select
**DLSS-RR Preset D**, **DLSS-RR Preset E**, or **DLSS-RR Preset F** under
**Denoiser**, directly below **Denoise**. **OptiX** remains a single choice and the
default for new preferences. Existing DLSS preferences load as E. The exact choice
is saved; applying a preset change recreates the DLSS feature and resets its
temporal history without restarting the viewport.
The OptiX viewport's **View > Denoise** checkbox toggles denoising immediately
and shares the same saved preference across viewports. Backend selection remains
in Ray Tracing preferences.
`ZENO_OPTIX_DENOISER=dlss` can select the backend for a denoised viewport in a
renderer process, without changing saved preferences. Image recording/export
continues to use the existing OptiX path.

The current implementation supports perspective cameras without depth of field
or lens tilt. Panorama, depth of field, and tilted lenses use OptiX automatically.
Camera movement uses unjittered reprojection with world-space shading normals,
linear view depth, material reflectance, roughness, and specular hit distance
(or the experimental explicit reflection motion described below).
Guides and the fresh per-frame samples share one jitter and CUDA stream.

Motion vectors map current pixels to the previous displayed frame in top-left
pixel coordinates. All NGX images share that origin; the viewport image is
converted back for display. Jitter is excluded from motion vectors.
The camera matrices use NGX's row-vector multiplication convention (`p * M`)
as well as row-major storage, top-down clip Y and [0,1] clip depth. This is
required for correct reflection motion synthesized from normals, depth and
specular hit distance.

Triangle meshes retain previous vertex positions and logical instance transforms.
Rigid animation, nested instances, and deformation with stable vertex ordering
and triangle indices can reuse history, including when the GAS is rebuilt.
Instance arrays must preserve stable ordering/identity across frames. Mesh
positions are snapshotted after successful reconstruction; camera-only frames
reuse their geometry buffers. This adds approximately 12 bytes of GPU memory per
retained mesh vertex, plus an instance table and a CPU topology snapshot.

New/deleted instances, topology or material-assignment changes, actual material
or lighting changes, lens changes, large camera cuts, resize, backend changes,
and the start of viewport playback invalidate history. Identical materials and
lights reloaded by frame playback do
not invalidate it. Curves, volumes, and other non-triangle geometry do not yet retain
previous deformation and reset history on scene updates. Ambiguous coincident
instances and points behind the previous camera reject temporal reuse locally.
Ray Reconstruction uses an approximate material reflectance guide for the active
Disney BSDF, with its untinted dielectric F0 and a directional GGX reflectance fit
from [NVIDIA's integration guide](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md).
Diffuse and glossy reflectance weight the guide roughness; rough glossy energy
moves into the diffuse guide, which is compressed with `a / (1 + a)`. These
Blender-inspired guide changes do not alter the rendered BSDF or OptiX albedo.
Set `ZENO_DLSS_MATERIAL_GUIDES=0` before launch to compare the previous guide
representation. Changing that setting invalidates temporal history.
Specialized hair, transmission, and volume appearance needs scene
specific quality evaluation.

For an experimental alternative to NGX's synthesized reflection motion, set
`ZENO_DLSS_REFLECTION_MOTION=1` before launch. The first secondary ray tracks the
previous reflected hit using the same instance/vertex history as primary motion.
Its virtual reflection is projected using the current and previous reflector
planes, including reflector rotation. Previous smooth or textured normals are
approximated using the triangle frame; specialized lobes still require evaluation.
This path improved E's colored trail in the validation scene, while F's wall-color
error was slightly higher. It therefore remains off by default. It reuses the
four-byte hit-distance buffer as RG16F reflection motion, without adding a
per-pixel allocation or growing the ray payload.

Both denoisers display their current evaluated image. Exposure and the existing
color transform run after reconstruction, and resources are released before the
renderer context is destroyed.

Set `ZENO_DLSS_DIAGNOSTICS=1` to log evaluations, effective preset IDs (D=4,
E=5, F=6), input/output resolution, jitter, and history
resets. A successful feature creation logs `DLSS RR created`; fallback logs
explicitly identify OptiX denoising.

For preset comparisons, set the process environment variable `ZENO_DLSS_RR_PRESET`
to `D`, `E`, `F`, or `Default` before starting the renderer. The creation log records
the requested preset. This diagnostic override takes precedence over the saved
menu selection. Zeno uses the selected preset, or E for legacy/scripted DLSS
requests when the override is unset. SDK 310.9.16
supports these three models; `Default` lets NGX
choose and can change after updates. Preset F is the newer RR2 model introduced in
SDK 310.9.1. A-C were removed, and G-O fall back to Default. These are Ray
Reconstruction presets; Super Resolution uses a separate set of presets.

For assessing native-resolution motion quality, set the viewport motion resolution
reduction to 1; denoising comparisons use equal render and viewport dimensions.
Upscaling runs only when DLSS-RR is active and the render is smaller than the
viewport. A larger reduction traces fewer input pixels during interaction;
RR reconstructs the image to the full viewport dimensions instead of enlarging it
with nearest-neighbor scaling. Input/output size changes recreate the feature and
reset history. OptiX fallback retains the existing viewport scaling behavior.

The editable [motion validation scene](examples/DLSSMotionValidation.zsg) uses
ordinary Zeno nodes for rigid animation, vertex deformation, and camera orbit.
See its [playback instructions](examples/DLSSMotionValidation.md) for the frame
ranges and manual camera test. No private C++ scene generator is required.

`zeno_dlss_motion_test` is an optional build target for projection/sign and
reflectance checks, including a numerical GGX integration comparison.
Renderer diagnostics can read the exact submitted motion/depth buffers through
`getDlssGuideFrame` (in `DlssDenoiser.h`); this is an explicit GPU readback and is
not used by the normal render loop. Set `DlssGuideFrame::includeInputs` to also
capture the submitted radiance, normals, albedos, roughness, and hit distance.
It also reads the scene-linear reconstructed output (bottom-up), output size,
sampler identity, and next sample index for matched sampling comparisons.
With explicit reflection motion enabled, `reflectionMotion` is true and
`specularMotion` replaces `specularHitDistance` in that readback.

Both denoisers use FP16 guide vectors and share the primary-hit normal guide.
Its RGB channels contain the world normal and its fourth channel holds perceptual
roughness; OptiX ignores that fourth channel, and RR receives a single RGBA16F
normal/roughness texture. Diagnostic vectors decode the FP16 values to floats,
and `normal.w` therefore also contains roughness. OptiX's base-colour
albedo and RR's diffuse reflectance retain their distinct material meanings.
RR-specific material and primary motion guides are written to per-pixel buffers
instead of extending the payload carried by subsequent rays. The experimental
reflection path temporarily reuses guide slots until the first secondary trace
finishes, then restores the final guides. Transport arithmetic, HDR radiance,
depth, primary motion, and the default hit distance remain FP32; explicit
reflection motion is stored in FP16.
Ray generation's DLSS paths are inside `#if DENOISE`; the denoise-off shader does
not compile those paths.

## Path sampling

This branch uses Sobol-Burley only. It retains zeno-main's `sample1D`,
`sample2D`, `rndf` and `rnd2f` call interface, with no sampling masks or GPU
resource allocator. Its launch block contains only a sample index and seed.
FAST and revised legacy remain on the other development branch; their backend
implementations, data, build embedding and selection controls are omitted here.

Sobol-Burley uses four shuffled, Owen-scrambled Sobol dimensions, with
independently keyed groups for higher dimensions, following
[Burley's reference algorithm](https://jcgt.org/published/0009/04/01/).
The surface BSDF retains its sixteen dimensions per bounce. Camera filter/lens
samples share a separate four-dimensional block, roulette has an independent
block per bounce, and sequential/lighting streams have their own ranges.
Specialized opacity, hair and transport routines still retain PCG fallback draws.

Camera filter sampling uses Sobol-Burley for OptiX and undenoised rendering.
DLSS retains its global camera jitter reported to NGX. Lens sampling and path
Russian roulette use the shared sampler in either case; roulette probabilities
and throughput compensation are unchanged.

The path sample index advances once per traced sample, independently of camera
and frame changes, accumulation resets, DLSS history, and SHARC's additional
update pass. Set `ZENO_OPTIX_TEST_RANDOM_SEED` to a fixed unsigned integer for
repeatable undenoised comparisons of remaining fallback paths. Denoised rendering
retains the existing fixed-zero outside seed.

## Validation status

At 1 spp, preset E can retain colored trails on newly revealed surfaces in the
validation scene's camera orbit. Correcting the camera matrix conventions
reduces this artifact, and the material-guide changes improve the tested captures;
preset F is still cleaner in this case. Passing projection
checks alone does not establish ghost-free reconstruction.

Compute Sanitizer reports CUDA API errors inside NGX during reconstruction
(`cuTexObjectGetResourceDesc`); normal replays have not reported an NGX evaluation
failure. A separate NGX telemetry shutdown wait has occurred after completed
headless runs without sanitizer. These two issues still need investigation;
the shutdown observation has not established a failure of normal GUI closing.
Passing motion checks does not establish
clean shutdown or a clean sanitizer result. Larger textured scenes, specialized
materials, sustained interaction, and matched performance measurements also
remain to be validated.
