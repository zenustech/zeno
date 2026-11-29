# DLSS motion validation scene

Open [DLSSMotionValidation.zsg](DLSSMotionValidation.zsg) in Zeno and use the
OptiX viewport. The graph creates a floor, a red moving box, a reflective gold
box, and a fine checker wall. It uses ordinary geometry, scene-tree, material,
expression, and camera nodes. Lighting uses Zeno's bundled default HDR; no
external scene assets or private C++ test nodes are required.

In **Preferences > Ray Tracing**, enable **Denoise** and select
**DLSS-RR Preset E**. You can also toggle **View > Denoise** above the OptiX viewport.
These preferences are application settings
and are not embedded in the ZSG. Confirm `DLSS RR created` in the renderer log;
an unsupported configuration falls back to OptiX. Set viewport motion resolution
reduction to **1** when judging sharpness during interaction.

The saved camera uses 1 sample per pixel, full render ratio, no depth of field,
and no exposure or ACES transform. The timeline runs at 24 fps:

All four polygon materials have `ShaderFinalize.smoothness = 0`. Keep this flat
shading for the boxes, floor, and rectangular checker wall so interpolated corner
normals do not introduce shading artifacts into the denoiser comparison.

| Frames | Test |
| --- | --- |
| 0–47 | Red box translation and rotation through an instance transform |
| 48–95 | Red box translation and stable-topology vertex shear |
| 96–143 | Camera orbit around stationary geometry |

Play all three phases and watch checker detail, silhouettes, disoccluded areas,
and the reflection of the red box. Pause playback before manually orbiting,
panning, or flying the camera: playback reapplies the graph's saved camera on
each frame. Inspect motion while it is happening, including direction reversals;
a converged still does not test temporal reprojection.

The nodes have descriptive titles. Edit the translation and rotation
`NumericEval` nodes, the vertex `ParticlesWrangle`, and the two camera
`NumericEval` nodes to vary speed and direction. Keep object names, vertex
ordering, and triangle indices stable for the deformation test. The four object
scenes are collected and merged before the single scene-tree viewport output.

Deformation is evaluated by the CPU x64/SIMD `ParticlesWrangle` backend while the
graph runs, then stored in Zeno's per-frame mesh cache. Playback uploads the
cached vertices and triangles. This example uses `TotalChange`, which takes the
GAS rebuild path; it does not use a CUDA vertex-deformation kernel or demonstrate
GAS refitting. DLSS retains the previous displayed positions and instance
transforms independently of that rebuild.

For diagnostics, set `ZENO_DLSS_DIAGNOSTICS=1` before launching Zeno. Ordinary
playback starts with a history reset and preserves history on subsequent frames;
the loop boundary can
reset history because it jumps back to the starting camera. Camera cuts,
resizing, backend changes, and actual material or lighting edits should reset
history. Compare against the OptiX backend using the same resolution and camera.
Image recording/export uses OptiX denoising, so exported images alone do not
verify DLSS viewport behavior.

This small scene exercises the core triangle motion paths. It does not replace
quality and performance testing with large textured scenes, transparency, hair,
volumes, or long interactive sessions. See [DLSS viewport denoising](../DLSS.md)
for supported configurations and implementation details.
