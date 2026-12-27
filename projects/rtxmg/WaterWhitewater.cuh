#pragma once
#include "WaterSampling.h"
#include "WaterSettings.h"

namespace zeno::water::whitewater {
using namespace zeno_water_device;
constexpr size_t bytes=FoamCols*FoamRows*sizeof(unsigned);
namespace {
// Follow a parcel back toward its source through two scales of eddies.
// Each stream function generates a divergence-free horizontal velocity.
// The independent variable is age in beam lengths, not the frame number.
// Bounded integration keeps seeking and backwards playback deterministic.
__device__ float2 backtrace(float x,float y,float age) {
    float2 p=make_float2(x,y);
    const float step=.039f*log1pf(2.f*age);
    #pragma unroll 1
    for(int i=0;i<10;++i) {
        const float t=(10-i)*step;
        float2 g,h;
        foamNoise(1.83f*p.x-.42f*t,2.35f*p.y+.19f*t,&g);
        foamNoise(7.9f*p.x+3.9f*p.y+.73f*t,7.9f*p.y-3.9f*p.x-.57f*t,&h);
        const float vx=.45f*g.y+.024f*(3.9f*h.x+7.9f*h.y);
        const float vy=-.35f*g.x-.024f*(7.9f*h.x-3.9f*h.y);
        p.x-=step*vx;p.y-=step*vy;
    }
    return p;
}
__device__ float square(float v) { return v*v; }

// Local flow around a displacement hull. A spreading aerated jet behind
// the transom is visible under the thinner ropes of surface foam.
__global__ void transport(unsigned* out,Wake w,FoamSources sources,WakeRates rates,float2 current,float ahead,float scale) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=FoamCols || j>=FoamRows)return;
    const float a=(w.length+ahead)*i/(FoamCols-1.f)-ahead;
    const float b=(j-.5f*(FoamRows-1))/scale;
    const float length=w.hullLength>0.f?w.hullLength:2.7f*w.width;
    const float inv=1.f/w.width;
    const float bow=(a+.48f*length)/length,stern=(a-.415f*length)*inv;
    // Outside the local solver use travel time to approximate the same
    // drift and decay, without allocating a separate history grid.
    const float through=w.speed-(current.x*w.fx+current.y*w.fz);
    const float age=fmaxf(0.f,stern),seconds=age*w.width/fmaxf(.1f,through);
    const float side=(b-seconds*(current.x*w.fz-current.y*w.fx))*inv,dist=fabsf(side);
    const int index=j*FoamCols+i;
    if(bow<=0.f || dist>1.24f+.21f*age) {out[index]=0;return;}
    const float reach=rates.entrainment*wakeRamp((w.length-a)/(.40f*w.length))*wakeRamp(5.f*bow);
    const float track=(w.x*w.fx+w.z*w.fz-a)*inv;
    const float radius=.525f*wakeRamp(.18f+2.85f*bow);
    const float spread=1.f+.135f*age;
    const float lateral=side/spread;
    const float swash=foamNoise(1.55f*track,.6f*lateral-.28f*seconds)-.5f;
    const float plume=lateral+swash*(.06f+.045f*age);
    const float start=w.propeller?sources.propeller*wakeRamp(.55f+3.f*stern):0.f;
    const float velocity=.22f*log1pf(age)*expf(-square(plume/.41f));
    const auto p=backtrace(track+velocity,plume,.36f*wakeRamp(bow*2.f)+age);
    const float body=foamNoise(4.7f*p.x-2.5f*p.y,5.8f*p.y+2.1f*p.x);
    const float px=track+velocity,py=plume;
    const float mist=foamNoise(36.f*px+17.f*py,42.f*py-19.f*px);
    const float grit=foamNoise(63.f*px-33.f*py,75.f*py+23.f*px);
    const float vein=foamNoise(11.f*p.x+3.f*p.y,15.f*p.y-2.5f*p.x);
    const float froth=foamNoise(22.f*p.x-11.f*p.y,16.f*p.x+25.f*p.y);
    const float noise=.32f*body+.25f*vein+.21f*froth+.22f*mist;
    // Aeration spreads and stays visible below the surface as bubbles
    // rise. The dense front sheet fans out from the two shoulders.
    const float hull=dist-radius-.06f*age;
    const float rim=hull+.16f*(p.y-plume)+.09f*(body-.5f);
    const float entry=wakeRamp((.62f-bow)*2.5f);
    const float sheet=(sources.hull+(sources.bow-sources.hull)*entry)*expf(-square(rim)/(.014f+.025f*age))*
        (1.f-.5f*wakeRamp(bow))*expf(-.34f*age*rates.surfaceDecay);
    const float jetWidth=.23f+.065f*age;
    const float jet=side+(.09f+.03f*age)*swash+.21f*(p.y-plume);
    const float boil=start*expf(-square(jet/jetWidth));
    const float air=start*expf(-square(jet/(.31f+.076f*age)))*expf(-.38f*seconds*rates.bubbleDecay);
    const float bubbles=reach*(.28f*air+.11f*sheet)*(.66f+.41f*body+.25f*vein);
    // Shear collects bubbles into winding strands at the borders of the
    // jet. Thin patches open clear holes instead of fading uniformly.
    const float line=fabsf(.54f*body+.32f*vein+.14f*froth-.49f);
    const float lace=1.f-wakeRamp(17.f*line);
    const float edge=start*expf(-square((fabsf(jet)-jetWidth)/(.11f+.026f*age)));
    const float mass=.85f*sheet+(.85f*boil+.48f*edge)*expf(-.52f*seconds*rates.surfaceDecay);
    const float cells=wakeRamp(4.1f*(noise-.485f)+.52f*mass+.33f*lace-.10f);
    const float foam=reach*mass*(.05f+.72f*cells+.26f*lace)*(.15f+.63f*grit+.36f*mist);
    out[index]=__float2uint_rn(__saturatef(foam)*65535.f) |
               (__float2uint_rn(__saturatef(bubbles)*65535.f)<<16);
}
}
inline void evaluate(WakeGrid& grid,const Wake& w,FoamSources sources,const WakeConditions& water,
                     unsigned* out,cudaStream_t stream) {
    grid.whitewater=out;
    const auto rates=water.rates();
    grid.breakerFoam=sources.breaker*rates.entrainment;
    grid.foamScale=(FoamRows-1.f)/(.4f*w.length+2.7f*w.width);
    transport<<<dim3((FoamCols+31)/32,(FoamRows+7)/8),dim3(32,8),0,stream>>>(
        out,w,sources,rates,make_float2(water.current[0],water.current[1]),grid.ahead,grid.foamScale);
}
} // namespace zeno::water::whitewater
