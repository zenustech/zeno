#pragma once
#include "WaterRain.h"
#if !defined(__CUDACC__)
#include <cmath>
#endif

// The surface material and the static snow mesh sample the same depth in
// metres. The map lives in camera space, the drift pattern in world space.
namespace zeno_water_device::accumulation {
#if defined(__CUDACC__)
#define ZENO_SNOW_FN __forceinline__ __device__
#else
#define ZENO_SNOW_FN inline
#endif
ZENO_SNOW_FN float smooth(float x) {
    x=fminf(1.f,fmaxf(0.f,x));
    return x*x*(3.f-2.f*x);
}

ZENO_SNOW_FN float value(unsigned h) {
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return float(h>>8)*(2.f/16777216.f)-1.f;
}

ZENO_SNOW_FN float noise(float x,float z,unsigned seed) {
    const float i=floorf(x),j=floorf(z);
    constexpr unsigned a=0x85ebca6bu,b=0xc2b2ae35u;
    const unsigned h=unsigned(int(i))*a+unsigned(int(j))*b+seed;
    const float u=smooth(x-i),v=smooth(z-j);
    return (1.f-v)*((1.f-u)*value(h)+u*value(h+a))+
                v *((1.f-u)*value(h+b)+u*value(h+a+b));
}

// Domain distortion is independent in the two directions. Stretch the
// broad deposits along the wind and leave the fine breakup isotropic.
ZENO_SNOW_FN float drift(float x,float z,float windX,float windZ,unsigned seed) {
    const float along=.68f*(windX*x+windZ*z);
    const float u=x-windX*along,v=z-windZ*along;
    const float a=u+.37f*noise(.84f*u-.62f*v,.62f*u+.84f*v,seed+13u);
    const float b=v+.41f*noise(1.15f*v+.29f*u,.29f*v-1.15f*u,seed+31u);
    const float bank=noise(.83f*a+.51f*b,.83f*b-.51f*a,seed+47u);
    const float fold=noise(2.29f*a-1.31f*b,1.31f*a+2.29f*b,seed+71u);
    const float grain=noise(5.63f*x+3.31f*z+fold,5.63f*z-3.31f*x-bank,seed+101u);
    return .25f*bank+.13f*fold+.056f*grain;
}

// Filter visibility rather than height across a discontinuity. A high roof
// shelters the ground, but cannot become part of its slope or curvature.
struct Terrain {float exposure, hollow;};
ZENO_SNOW_FN Terrain terrain(const WeatherMap& map,float x,float y,float z,
                           float wx,float wz,float nx,float ny,float nz,
                           float windX,float windZ) {
    constexpr float scale=WeatherMap::scale;
    // Keep the two-cell sampling lattice stable when the camera slides by
    // a single texel. Look upwind for snow blowing in under an overhang.
    const float shiftX=.19f*windX,shiftZ=.19f*windZ;
    const float gx=(wx-shiftX)*(.5f*scale),gz=(wz-shiftZ)*(.5f*scale);
    const float fx=2.f*(floorf(gx+.5f)-gx),fz=2.f*(floorf(gz+.5f)-gz);
    const int ix=int(floorf((x-shiftX-map.left)*scale+fx+.5f));
    const int iz=int(floorf((z-shiftZ-map.back)*scale+fz+.5f));
    if(ix<4 || iz<4 || ix>=WeatherMap::side-4 || iz>=WeatherMap::side-4)return {1.f,0.f};
    float sky=0.f,total=0.f,curve=0.f;
    const float invY=1.f/fmaxf(.55f,ny);
    for(int j=-2;j<=2;++j) {
        const float dz=fz+2.f*j;
        const auto* row=map.heights+ix+(iz+2*j)*WeatherMap::side;
        for(int i=-2;i<=2;++i) {
            const float dx=fx+2.f*i;
            const float w=fmaxf(0.f,1.f-.04f*(dx*dx+dz*dz));
            const float delta=row[2*i]-y+invY*(nx*(dx/scale-shiftX)+nz*(dz/scale-shiftZ));
            const float visible=1.f-smooth((delta-.095f)*6.f);
            const float weight=w*w;
            sky+=weight*visible;
            total+=weight;
            curve+=weight*visible*fminf(.06f,fmaxf(-.06f,delta));
        }
    }
    return {sky/total,curve/total};
}

ZENO_SNOW_FN float depth(const MeshWeather& field,float x,float y,float z,float wx,float wz,
                         float nx,float ny,float nz,float local,float visibility) {
    const float inv=1.f/sqrtf(.32f+field.windX*field.windX+field.windZ*field.windZ);
    const float windX=field.windX*inv,windZ=field.windZ*inv;
    Terrain t={visibility,0.f};
    if(local>0.f && field.map.heights) {
        t=terrain(field.map,x,y,z,wx,wz,nx,ny,nz,windX,windZ);
        t.exposure=visibility+(t.exposure-visibility)*local;
        t.hollow*=local;
    }
    if(t.exposure<=0.f || ny<=.22f)return 0.f;
    const float lee=nx*windX+nz*windZ;
    const float supply=field.snowCover-.39f+drift(wx,wz,windX,windZ,field.snowSeed)
                      +.23f*lee+3.6f*t.hollow;
    return .064f*fmaxf(0.f,supply)*smooth((ny-.22f)*1.9f)*
           smooth(6.f*field.snowCover)*smooth((t.exposure-.06f)*1.18f);
}
#undef ZENO_SNOW_FN
} // namespace zeno_water_device::accumulation
