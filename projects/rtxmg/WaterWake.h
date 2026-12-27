#pragma once

namespace zeno_water_device {
// Inline source descriptors keep the query kernel argument and render bank
// self-contained. Only moving sources own grids.
constexpr unsigned MaxWakes=8;
struct Wake {
    float x,z,fx,fz,speed,width,length,wavelength,amplitude,foam,phase,phaseRate;
    float hullLength;
    unsigned propeller;
    float impulseDuration,groupSpeed; // Zero for persistent wake and ripple sources.
    float entryAspect; // Projected major/minor ratio for a falling body, zero for manual sources.
    float iceLoad; // Relative to sheet strength at entry. Persists after wave decay.
};
// One half of the symmetric ship wave, in hull coordinates. Two guard
// samples at the edges allow cubic filtering without periodic wraparound.
constexpr int WakeCols=512,WakeRows=224;
constexpr int FoamCols=896,FoamRows=384;
struct WakeGrid {
    const float* heights;
    float ahead,alongScale,acrossScale,spread;
    const unsigned* whitewater;
    float foamScale,breakerFoam;
};
struct WakeSource {
    Wake wake;
    WakeGrid grid;
};
}
