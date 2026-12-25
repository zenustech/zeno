#pragma once
// Shared by the rigid-body emitter and the OptiX coat. The cap is a disk
// in stereographic coordinates. Its coordinates move downhill as it slips.
#if defined(__CUDACC__)
#define SNOW_INLINE __forceinline__ __device__
#else
#include <cmath>
#define SNOW_INLINE inline
#endif
namespace snow_breakup {
constexpr unsigned Marker=0x80000000u;
constexpr float pitch=.175f;
SNOW_INLINE float random01(unsigned i) {
    i^=i>>16; i*=0x7feb352du; i^=i>>15; i*=0x846ca68bu; i^=i>>16;
    return float(i>>8)*(1.f/16777216.f);
}
SNOW_INLINE float slide(float phase) {
    return phase*(.075f+.12f*phase);
}
SNOW_INLINE float bend(float s) {
    return .26f*sinf(1.83f*s)+.13f*sinf(3.75f*s+.77f);
}
// A smooth front, with some islands holding on longer than their neighbours.
// Each lattice centre is a release site. Both sides use this exact clock.
SNOW_INLINE float releaseTime(int i,int j) {
    const unsigned h=unsigned(i)*0x85ebca6bu+unsigned(j)*0xc2b2ae35u;
    return fminf(.885f,fmaxf(.115f,.56f-.103f*(j-3.5f)+.24f*(random01(h+17u)-.5f)));
}
SNOW_INLINE float smooth(float v) {
    v=fminf(1.f,fmaxf(0.f,v));
    return v*v*(3.f-2.f*v);
}
SNOW_INLINE float bendSlope(float s) {
    return (.26f*1.83f)*cosf(1.83f*s)+(.13f*3.75f)*cosf(3.75f*s+.77f);
}
// Differentiate the moving thickness field for the lip normal. Keep the
// shear derivatives so the highlights and the release front move together.
SNOW_INLINE float remaining(float x,float z,float phase,float* gradient=nullptr) {
    // Reversible shear keeps the front irregular without a texture or a
    // per-pixel search for the closest piece.
    const float u=x/pitch+3.5f+bend(z/pitch);
    const float v=z/pitch+3.5f+bend(u);
    const int i=int(floorf(u)),j=int(floorf(v));
    const float a=smooth(u-i),b=smooth(v-j);
    const float q00=releaseTime(i,j),q10=releaseTime(i+1,j);
    const float q01=releaseTime(i,j+1),q11=releaseTime(i+1,j+1);
    const float lo=(1-a)*q00+a*q10,hi=(1-a)*q01+a*q11;
    constexpr float rate=4.65f;
    const float s=.5f+((1-b)*lo+b*hi-phase)*rate;
    if(gradient) {
        gradient[0]=gradient[1]=0.f;
        if(s>0.f && s<1.f) {
            const float k=36.f*s*(1.f-s)*rate/pitch;
            const float dv=k*(v-j)*(1.f-(v-j))*(hi-lo);
            const float du=k*(u-i)*(1.f-(u-i))*((1-b)*(q10-q00)+b*(q11-q01))+dv*bendSlope(u);
            gradient[0]=du;
            gradient[1]=dv+du*bendSlope(z/pitch);
        }
    }
    return smooth(s);
}
} // namespace snow_breakup
#undef SNOW_INLINE
