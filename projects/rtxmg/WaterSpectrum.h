#pragma once
#include "WaterSurface.h"
#include <algorithm>
#include <stdexcept>

namespace zeno::water::spectrum {
using zeno_water_device::CascadeRatio;
using zeno_water_device::MaxCascades;
constexpr double tau=6.28318530717958647692;
constexpr double gravity=9.81;

inline double windPeriod(const Settings& s) {
    return s.sea.peakPeriod>0.f?s.sea.peakPeriod:.8*s.windSpeed;
}
inline void validateSea(const Settings& s) {
    const auto& a=s.sea;
    const auto in=[](float v,float lo,float hi){return v>=lo && v<=hi;};
    if((a.swellEnhancement!=0.f && !in(a.swellEnhancement,1,7)) || !in(a.peakPeriod,0,100)||!in(a.peakEnhancement,1,7)||
       (a.windSpread!=0.f&&!in(a.windSpread,1,90))||!in(a.swellHeight,0,400)||
       !in(a.swellPeriod,.1f,100)||!in(a.swellSpread,1,90)||!in(s.rmsHeight(),0,100))
        throw std::runtime_error("Invalid wind spectrum or swell parameters");
    auto checkDirection=[](const std::array<float,2>& direction) {
        if(!std::isfinite(direction[0])||!std::isfinite(direction[1])||(!direction[0]&&!direction[1]))
            throw std::runtime_error("Directional waves require a finite nonzero direction");
    };
    auto checkPeak=[&](double period) {
        auto omega=[&](double k){return std::sqrt(gravity*k*std::tanh(k*s.depth));};
        const double kMin=tau/s.period;
        double kMax=kMin*s.resolution*.25;
        for(unsigned band=1;band<s.cascades;++band)kMax*=CascadeRatio;
        if(tau/period<omega(kMin))
            throw std::runtime_error("Water peak wavelength exceeds FFT tile length. Increase period in metres.");
        if(tau/period>omega(kMax))
            throw std::runtime_error("Water peak is too short for the FFT grid. Increase resolution or cascades.");
    };
    if(s.amplitude>0.f && (a.jonswap || a.windSpread>0.f))checkDirection(s.wind);
    if(a.jonswap && s.amplitude>0.f)checkPeak(windPeriod(s));
    if(a.swellHeight>0.f) {
        checkDirection(a.swellDirection);
        checkPeak(a.swellPeriod);
    }
}
inline uint32_t hash(uint32_t v){v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);}
inline double uniform(uint32_t v){return (double(hash(v))+.5)/4294967296.;}
// The upper transition of one band is the complement of the lower
// transition of the next, expressed in cycles per local FFT domain.
inline double bandWeight(double cycles,unsigned n,unsigned band,unsigned bands) {
    if(bands==1)return 1.;
    auto highPass=[](double ratio) {
        const double t=std::clamp((ratio-.75)*2.,0.,1.);
        return t*t*(3.-2.*t);
    };
    const double crossover=n*.25; // four samples per wavelength
    const double low=band?highPass(cycles*CascadeRatio/crossover):1.;
    return low*(1.-highPass(cycles/crossover));
}

// Convert frequency density per radian of direction to a 2D wave-number
// density. Both the finite-depth group velocity and polar Jacobian matter.
inline double density2D(double k,double depth,double peak,double gamma,bool swell) {
    const double kd=k*depth,t=std::tanh(kd),omega=std::sqrt(gravity*k*t);
    const double x=omega/peak;
    const double sigma=(swell || x>1.) ? .09 : .07;
    const double z=(x-1.)/sigma;
    const double bell=std::exp(-.5*z*z);
    double density=bell; // Independent narrow Gaussian swell in frequency.
    if(!swell) {
        const double r=1./x,r2=r*r,r4=r2*r2;
        density=r4*r*std::exp(-1.25*r4)*std::pow(gamma,bell);
    }
    const double groupVelocity=gravity*(t+kd*(1.-t*t))/(2.*omega);
    return density*groupVelocity/k;
}

using Moments=std::array<float3,MaxCascades>;
// Together with the trace in Moments.y these two components encode the
// entire symmetric slope covariance. Accumulate wind and swell separately.
using DirectionalMoments=std::array<float2,MaxCascades>;
inline void addLayer(const Settings& s,bool swell,float2* coefficients,Moments& variance,DirectionalMoments* tensor) {
    const auto& a=s.sea;
    const double rms=swell ? .25*a.swellHeight : s.amplitude;
    if(rms==0. || (!swell && !a.jonswap && s.windSpeed==0.f))return;
    const bool spectral=swell || a.jonswap;
    const double peak=spectral ? tau/(swell ? a.swellPeriod : windPeriod(s)) : 0.;
    const auto& direction=swell?a.swellDirection:s.wind;
    const double length=std::hypot(direction[0],direction[1]);
    const double wx=length>0?direction[0]/length:1.,wz=length>0?direction[1]/length:0.;
    const double L=double(s.windSpeed)*s.windSpeed/gravity;
    const double spread=swell ? a.swellSpread : (a.jonswap && !a.windSpread ? 35. : a.windSpread);
    const double exponent=spread>0. ? std::log(.5)/std::log(.5*(1.+std::cos(spread*tau/360.))) : 0.;
    const unsigned n=s.resolution,count=n*n,total=count*s.cascades;
    std::vector<double> power(total);
    double energy=0;
    std::array<double3,MaxCascades> moments{};
    std::array<double2,MaxCascades> axes{};
    for(unsigned band=0,scale=1;band<s.cascades;++band,scale*=CascadeRatio) {
        const double period=double(s.period)/scale;
        auto& m=moments[band];
        for(unsigned y=0;y<n;++y)for(unsigned x=0;x<n;++x) {
            const double fx=x<=n/2?int(x):int(x)-int(n),fz=y<=n/2?int(y):int(y)-int(n);
            const double weight=bandWeight(std::sqrt(fx*fx+fz*fz),n,band,s.cascades);
            if(!weight || (!x&&!y))continue;
            const double kx=tau*fx/period,kz=tau*fz/period;
            const double k2=kx*kx+kz*kz,k=std::sqrt(k2);
            // The inverse FFT and positive temporal phase travel toward -k.
            // Zero spread on Phillips preserves its original symmetric cos^2.
            const double c=(kx*wx+kz*wz)/k;
            const double directional=spread>0. ? std::pow(std::clamp(.5*(1.-c),0.,1.),exponent) : c*c;
            const double gamma=swell?a.swellEnhancement:a.peakEnhancement;
            const double density=spectral?density2D(k,s.depth,peak,gamma,swell && gamma==0.)*directional:
                std::exp(-1./(k2*L*L))*directional*std::exp(-k2*.0004)/(k2*k2);
            // Integrate once across all cascades using relative cell area.
            const double p=density*weight*scale*scale;
            power[band*count+y*n+x]=p;
            m.x+=p;m.y+=p*k2;m.z+=p*k2*k2;
            if(tensor) {
                axes[band].x+=p*(kx*kx-kz*kz);
                axes[band].y+=p*(2.*kx*kz);
            }
        }
        energy+=m.x;
    }
    if(!(energy>0.) || !std::isfinite(energy)) {
        if(spectral)throw std::runtime_error("FFT grid cannot resolve the selected water spectrum");
        return;
    }
    const double gain=rms*rms/energy;
    for(unsigned band=0;band<s.cascades;++band) {
        const auto m=moments[band];
        auto& v=variance[band];
        v.x+=float(gain*m.x);v.y+=float(gain*m.y);v.z+=float(gain*m.z);
        if(tensor) {
            (*tensor)[band].x+=float(gain*axes[band].x);
            (*tensor)[band].y+=float(gain*axes[band].y);
        }
    }
    const double normalization=rms*count/std::sqrt(2.*energy);
    const unsigned seed=swell ? (s.seed^0x9e3779b9u) : s.seed;
    for(unsigned i=0;i<total;++i) {
        if(!power[i])continue;
        const double radius=std::sqrt(-2.*std::log(uniform(i*2+seed)));
        const double angle=tau*uniform(i*2+seed+1);
        const double scale=normalization*std::sqrt(power[i]*.5);
        coefficients[i].x+=float(radius*std::cos(angle)*scale);
        coefficients[i].y+=float(radius*std::sin(angle)*scale);
    }
}

// Independent random phases and RMS normalization keep the wind realization
// fixed when adding swell. Both layers share dispersion and the same FFT.
inline void generate(const Settings& s,float2* coefficients,Moments& variance,DirectionalMoments* tensor=nullptr) {
    std::fill_n(coefficients,size_t(s.resolution)*s.resolution*s.cascades,float2{});
    variance={};
    if(tensor)*tensor={};
    addLayer(s,false,coefficients,variance,tensor);
    if(s.sea.swellHeight>0.f)addLayer(s,true,coefficients,variance,tensor);
}
} // namespace zeno::water::spectrum
