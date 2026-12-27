#pragma once
#include "WaterSpectrum.h"

// Graph and renderer own separate contexts. Share the numerical code,
// never device pointers or FFT plans across the process boundary.
namespace zeno::water {
inline void validateField(const Settings& s) {
    if(!(s.planetRadius>=0.f && std::isfinite(s.planetRadius*2.f)) ||
       (s.planetRadius>0.f && (!s.infinite || s.planetRadius<=8.f*s.extentScale())))
        throw std::runtime_error("A spherical ocean needs a finite radius larger than its wave envelope");
    for(float v:s.center)if(!std::isfinite(v))throw std::runtime_error("Water center must be finite");
    for(float v:s.size)if(!std::isfinite(v)||v<=0)throw std::runtime_error("Water dimensions must be positive");
    for(float v:s.wind)if(!std::isfinite(v))throw std::runtime_error("Water wind direction must be finite");
    if(!std::isfinite(s.time)||!std::isfinite(s.loopDuration)||s.loopDuration<0||!std::isfinite(s.amplitude)||s.amplitude<0||s.amplitude>100||
       !(s.rainRate>=0.f && s.rainRate<=100.f && s.rainDropSize>=1.f && s.rainDropSize<=5.f)||
       !std::isfinite(s.choppiness)||s.choppiness<0.f||s.choppiness>2.f||
       !std::isfinite(s.foamThreshold)||s.foamThreshold<0.f||s.foamThreshold>1.f||
       !std::isfinite(s.foamLifetime)||s.foamLifetime<0.f||
       !std::isfinite(s.period)||s.period<=0||!std::isfinite(s.depth)||s.depth<=0||
       !std::isfinite(s.windSpeed)||s.windSpeed<0||s.windSpeed>100||
       !std::isfinite(s.edgePixels)||s.edgePixels<=0||!std::isfinite(s.boundaryWidth)||s.boundaryWidth<0)
        throw std::runtime_error("Invalid water spectrum or tessellation parameter");
    if(s.resolution<32||s.resolution>2048||(s.resolution&(s.resolution-1))||!s.maxClusters||s.maxClusters>65536||s.ellipse>1)
        throw std::runtime_error("Water requires a power-of-two FFT from 32 to 2048, 1..65536 clusters, and a rectangle/ellipse footprint");
    if(!s.cascades || s.cascades>zeno_water_device::MaxCascades)
        throw std::runtime_error("Invalid water FFT cascade count");
    spectrum::validateSea(s);
    if(s.wakes.size()>zeno_water_device::MaxWakes)
        throw std::runtime_error("Too many WaterWake sources on one surface");
    for(const auto& w:s.wakes) {
        if(!(w.width>=.01f && w.length>=w.width && w.wavelength>=.01f &&
          w.amplitude>=0.f && w.amplitude<=100.f && w.foam>=0.f && w.foam<=1.f && w.speed>=0.f) ||
          !(w.impulseDuration>=0.f && w.impulseDuration<=60.f && w.groupSpeed>=0.f && std::isfinite(w.groupSpeed)) ||
          !(w.entryAspect==0.f || (w.entryAspect>=1.f && w.entryAspect<=8.f && w.impulseDuration>0.f)) ||
          w.hullLength<0.f || !std::isfinite(w.x+w.z+w.speed+w.length+w.wavelength+w.phase+w.phaseRate+w.hullLength) ||
          !(std::abs(w.fx*w.fx+w.fz*w.fz-1.f)<1.e-4f))
            throw std::runtime_error("Invalid local water source");
    }
}

namespace fft {
using zeno_water_device::CascadeRatio;
// Keep the RMS horizontal strain below 1/6. This limits the risk of
// overturned triangles without changing wave height or clipping crests.
inline float strength(const spectrum::Moments& variance,float requested) {
    float slope2=0.f;
    for(const auto& band:variance)slope2+=band.y;
    return slope2>0.f?std::min(requested,1.f/(6.f*std::sqrt(slope2))):0.f;
}
static __device__ float2 multiply(float2 a,float2 b){return make_float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
template<bool Velocity=false>
static __global__ void evolve(const float2* initial,float2* output,uint32_t n,float period,float depth,float time,float loopDuration,bool horizontal,float foamLifetime=0.f) {
    const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x,count=n*n;if(i>=count)return;
    // Layout is [height, dx, dz], each containing all grids contiguously.
    // Hermitian pairing must stay within one grid.
    initial+=blockIdx.y*count;
    output+=blockIdx.y*count;
    for(unsigned b=0;b<blockIdx.y;++b)period/=CascadeRatio;
    const uint32_t x=i%n,y=i/n;
    const float kx=6.28318530717958647692f*float(x<=n/2?int(x):int(x)-int(n))/period;
    const float kz=6.28318530717958647692f*float(y<=n/2?int(y):int(y)-int(n))/period;
    const float k=hypotf(kx,kz);float omega=sqrtf(9.81f*k*tanhf(k*depth));
    // Integer multiples of the loop frequency preserve the dispersion relation
    // approximately while making both heights and velocities loop continuously.
    if(loopDuration>0.f) {
        const float fundamental=6.28318530717958647692f/loopDuration;
        omega=roundf(omega/fundamental)*fundamental;
    }
    float sine,cosine;sincosf(omega*time,&sine,&cosine);
    const auto a=multiply(initial[i],make_float2(cosine,sine));
    const auto mirror=initial[((n-y)&(n-1))*n+((n-x)&(n-1))];
    const auto b=multiply(make_float2(mirror.x,-mirror.y),make_float2(cosine,-sine));
    const float2 h=make_float2(a.x+b.x,a.y+b.y);output[i]=h;
    const float dx=x==n/2?0.f:kx,dz=y==n/2?0.f:kz;
    const unsigned stride=count*gridDim.y;
    const float2 ih=make_float2(-h.y,h.x);
    output[stride+i]=make_float2(ih.x*dx,ih.y*dx);
    output[2*stride+i]=make_float2(ih.x*dz,ih.y*dz);
    if constexpr (Velocity) {
        // Differentiate at fixed material coordinates. Pack both horizontal
        // rates into one complex plane using the same Hermitian pairing.
        const float2 rate=make_float2(omega*(b.y-a.y),omega*(a.x-b.x));
        const unsigned extra=horizontal?4:3;
        output[extra*stride+i]=rate;
        if(horizontal) {
            const float inv=k>0.f?1.f/k:0.f;
            output[(extra+1)*stride+i]=make_float2((-dx*rate.y-dz*rate.x)*inv,
                                                   (dx*rate.x-dz*rate.y)*inv);
        }
    }
    if(horizontal) {
        // With CUFFT_INVERSE, +i k/|k| H pulls samples toward crests.
        // Pack two Hermitian spectra per C2C transform as A+iB. Height
        // and slopes keep their real lanes. Zero DC and Nyquist axes.
        const float inv=k>0.f?1.f/k:0.f;
        const float xx=-dx*dx*inv,xz=-dx*dz*inv,zz=-dz*dz*inv;
        output[i]=make_float2(h.x+ih.x*xx,h.y+ih.y*xx);
        output[stride+i]=make_float2(ih.x*dx-h.x*dx*inv,ih.y*dx-h.y*dx*inv);
        output[2*stride+i]=make_float2(ih.x*dz-h.x*dz*inv,ih.y*dz-h.y*dz*inv);
        output[3*stride+i]=make_float2(h.x*xz+ih.x*zz,h.y*xz+ih.y*zz);
        if(!Velocity && foamLifetime>0.f) {
            // Reconstruct four consecutive time averages of -div(D), the
            // linear part of area compression at this material point. The
            // sinc integrates each frequency over its time bin, avoiding
            // strobing from short waves. No dependence on playback order.
            const float angle=omega*(foamLifetime*.125f);
            float sn,cs;sincosf(angle,&sn,&cs);
            const float weight=-(xx+zz)*(angle>1.e-5f?sn/angle:1.f);
            const float2 delta=make_float2(cs*cs-sn*sn,-2.f*sn*cs);
            auto first=multiply(a,make_float2(cs,-sn));
            auto second=multiply(b,make_float2(cs,sn));
            #pragma unroll
            for(int pair=0;pair<2;++pair) {
                const float2 one=make_float2(first.x+second.x,first.y+second.y);
                first=multiply(first,delta);second=multiply(second,make_float2(delta.x,-delta.y));
                const float2 two=make_float2(first.x+second.x,first.y+second.y);
                output[(4+pair)*stride+i]=make_float2((one.x-two.y)*weight,(one.y+two.x)*weight);
                first=multiply(first,delta);second=multiply(second,make_float2(delta.x,-delta.y));
            }
        }
    }
}
static __global__ void packField(const float2* transformed,float4* field,uint32_t count,uint32_t stride,bool horizontal,bool history=false) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=stride)return;
    const auto h=transformed[i],dx=transformed[stride+i],dz=transformed[2*stride+i];
    const float2 mixed=horizontal?transformed[3*stride+i]:make_float2(0.f,0.f);
    // Group all three position channels so tessellation and motion can
    // fetch a single float4 per tap even with horizontal displacement.
    if(horizontal) {
        field[i]=make_float4(h.x/count,dx.y/count,dz.y/count,mixed.x/count);
        field[stride+i]=make_float4(dx.x/count,dz.x/count,h.y/count,mixed.y/count);
        if(history) {
            const auto a=transformed[4*stride+i],b=transformed[5*stride+i];
            field[2*stride+i]=make_float4(a.x/count,a.y/count,b.x/count,b.y/count);
        }
    } else field[i]=make_float4(h.x/count,dx.x/count,dz.x/count,0.f);
}
} // namespace fft
} // namespace zeno::water
