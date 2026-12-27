#pragma once

namespace zeno_water_device {
// Camera-relative heights on a world-aligned lattice. The outer two metres
// leave room for a flake to drift beyond the visible precipitation radius.
struct WeatherMap {
    static constexpr int side=576;
    static constexpr float scale=16.f, empty=-1.e20f;
    float* heights;
    float left,back;
};

#if defined(__CUDACC__)
// Interpolate locally planar surfaces. Never build an imaginary ramp from
// a roof edge to the ground, or interpolate a miss into a valid height.
__device__ inline bool weatherSurface(const WeatherMap& m,float x,float z,float& height,float2& slope) {
    if(!m.heights)return false;
    const float u=(x-m.left)*WeatherMap::scale,v=(z-m.back)*WeatherMap::scale;
    if(!(u>=0.f && v>=0.f && u<WeatherMap::side-1 && v<WeatherMap::side-1))return false;
    const int i=int(u),j=int(v);
    const float s=u-i,t=v-j;
    const auto* h=m.heights+i+j*WeatherMap::side;
    const float a=h[0],b=h[1],c=h[WeatherMap::side],d=h[WeatherMap::side+1];
    height=t<.5f?(s<.5f?a:b):(s<.5f?c:d);
    if(height==WeatherMap::empty)return false;
    const float span=fmaxf(fmaxf(a,b),fmaxf(c,d))-fminf(fminf(a,b),fminf(c,d));
    if(span>2.5f/WeatherMap::scale) {
        slope={};
        return true;
    }
    const float lo=a+s*(b-a),hi=c+s*(d-c);
    height=lo+t*(hi-lo);
    slope={WeatherMap::scale*((b-a)+t*((d-c)-(b-a))),WeatherMap::scale*(hi-lo)};
    return true;
}
#endif

// Local surface coordinates in metres. A drop's entire disturbance
// fits inside one cell radius, so only a 3 x 3 neighbourhood contributes.
struct Rain {
    static constexpr float cell=.20f, lifetime=.80f;
    float density, diameter, phase, slopeVariance, waveNumber2;
    unsigned seed, epoch, nextEpoch, followingEpoch;
    float cycleSeconds;
    float x[3],z[3]; // XZ affine rows from the water rest plane to the field
};

struct SnowQueue;
struct MeshWeather {
    WeatherMap map;
    float wetness,snowCover;
    float windX,windZ;
    unsigned snowSeed;
    SnowQueue* shadows;
    Rain filmRain;
};

#if defined(__CUDACC__) && !defined(ZENO_WATER_NO_RAIN)
namespace rain {
__device__ __forceinline__ unsigned hash(unsigned v) {
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
__device__ __forceinline__ float fade(float x) {
    const float a=__saturatef(x);
    return a*a*(3.f-2.f*a);
}
// A cell has one recent impact and one approaching drop per lane. Both
// consumers use the same staggered clock, even across an animation loop.
struct Event { float x,z,diameter,weight,age; };
template<bool Upcoming>
__device__ __forceinline__ bool event(const Rain& r,unsigned ix,unsigned iz,unsigned lane,Event& e) {
    const unsigned cell=hash(r.seed+lane*0x9e3779b9u+ix*0x85ebca6bu+iz*0xc2b2ae35u);
    const float phase=r.phase+(cell>>8)*(1.f/16777216.f);
    const bool next=phase>=1.f;
    const unsigned epoch=Upcoming?(next?r.followingEpoch:r.nextEpoch):(next?r.nextEpoch:r.epoch);
    const unsigned id=hash(cell+epoch*0x27d4eb2du);
    const float threshold=((id>>16)+.5f)*(1.f/65536.f);
    const float margin=fminf(.04f,fminf(threshold,1.f-threshold));
    const float probability=r.density-lane;
    if(probability<=threshold-margin)return false;
    const unsigned pos=hash(id^0x68bc21ebu);
    e.x=((pos&65535u)+.5f)*(1.f/65536.f);
    e.z=((pos>>16)+.5f)*(1.f/65536.f);
    e.diameter=r.diameter*(.65f+.70f*(id&65535u)*(1.f/65536.f));
    e.weight=probability>=threshold+margin?1.f:fade(.5f+.5f*(probability-threshold)/margin);
    e.age=phase-float(next)-float(Upcoming);
    return true;
}
// Return height and its two analytic derivatives. The short-lived crater
// and rebound have zero integrated volume. The outward packet travels at
// group speed, with faster crests passing through the spreading envelope.
template<bool HeightOnly>
__device__ __forceinline__ float3 impact(float x,float z,float t,float diameter) {
    const float r2=x*x+z*z;
    const float scale=diameter/3.f;
    const float radius=.009f+.160f*t;
    const float width=.019f+.054f*t;
    if(r2>=(radius+width)*(radius+width))return {};
    float h=0.f,gradient=0.f;
    if(t<.14f) {
        const float u=t/.14f;
        const float core=(.012f+.022f*u)*(.55f+.45f*scale);
        const float inv=1.f/(core*core);
        const float q=r2*inv;
        if(q<1.f) {
            const float c=1.f-q;
            const float gain=.0028f*scale*fade(9.f*u)*fade(2.f-2.f*u)*
                             (2.f*fade(4.f*u-1.f)-1.f);
            h=gain*c*c*c*(1.f-5.f*q);
            gradient=gain*8.f*inv*c*c*(5.f*q-2.f);
        }
    }
    const float r=sqrtf(r2+9.e-6f);
    const float a=(r-radius)/width;
    if(fabsf(a)<1.f) {
        const float b=1.f-a*a;
        const float gain=.00080f*scale*scale*fade(21.f*t)*fade(4.f*(Rain::lifetime-t))/(1.f+5.f*t);
        const float k=200.f/(.78f+.22f*scale);
        const float phase=k*(r-.244f*t-.009f)+1.6f*a*a;
        float sn,cs;
        __sincosf(phase,&sn,&cs);
        h+=gain*b*b*cs;
        if constexpr(!HeightOnly)
            gradient-=gain*b*(4.f*a*cs/width+b*sn*(k+3.2f*a/width))/r;
    }
    return make_float3(h,gradient*x,gradient*z);
}
template<bool HeightOnly>
__device__ __forceinline__ float3 sample(const Rain& rain,float x,float z) {
    const float gx=x/Rain::cell,gz=z/Rain::cell;
    const int ix=__float2int_rd(gx),iz=__float2int_rd(gz);
    const float fx=gx-ix,fz=gz-iz;
    float3 sum{};
    // Stagger each cell's clock. Hash the event as well as the cell so
    // centres change every cycle without history buffers or a warm-up.
    #pragma unroll 1
    for(int lane=0;lane<rain.density;++lane) {
        #pragma unroll 1
        for(int i=0;i<9;++i) {
            const int j=i%3-1,l=i/3-1;
            Event e;
            if(!event<false>(rain,unsigned(ix)+j,unsigned(iz)+l,lane,e))continue;
            const auto a=impact<HeightOnly>(Rain::cell*(fx-j-e.x),Rain::cell*(fz-l-e.z),
                                           e.age*Rain::lifetime,e.diameter);
            sum.x+=e.weight*a.x;sum.y+=e.weight*a.y;sum.z+=e.weight*a.z;
        }
    }
    return sum;
}
} // namespace rain
#endif
} // namespace zeno_water_device
