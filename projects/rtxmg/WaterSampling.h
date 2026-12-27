#pragma once
#include "WaterDevice.h"

namespace zeno_water_device {
// Geometry generation and mixed scenes use the actual surface descriptor.
// Only the hit program for a scene of open oceans gets the constant answers.
__device__ __forceinline__ bool isOcean(const Surface& s) {
#ifdef ZENO_WATER_OPEN_OCEAN
    return true;
#else
    return s.ocean.width>0.f;
#endif
}
__device__ __forceinline__ bool hasShore(const Surface& s) {
#ifdef ZENO_WATER_OPEN_OCEAN
    return false;
#else
    return s.shore.cells!=nullptr;
#endif
}

// The same signed bathymetry gates probes, precipitation and caustics.
__device__ __forceinline__ bool lakeContains(const ShoreField& g,float x,float z) {
    const float u=(x-g.x)*g.scale,v=(z-g.z)*g.scale;
    if(!(u>=0.f && v>=0.f && u<g.size-1 && v<g.size-1))return false;
    const unsigned i=unsigned(u),j=unsigned(v);
    const auto* h=g.lakeDepth+j*g.size+i;
    const float a=u-i,b=v-j;
    return (1.f-b)*((1.f-a)*h[0]+a*h[1])+b*((1.f-a)*h[g.size]+a*h[g.size+1])>0.f;
}

__device__ __forceinline__ float3 transformPoint(const float* m,float3 p) {
    return make_float3(m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3],m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7],m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11]);
}
__device__ __forceinline__ float3 transformVector(const float* m,float3 p) {
    return make_float3(m[0]*p.x+m[1]*p.y+m[2]*p.z,m[4]*p.x+m[5]*p.y+m[6]*p.z,m[8]*p.x+m[9]*p.y+m[10]*p.z);
}
__device__ __forceinline__ float3 transformNormal(const float* inverse,float3 n) {
    return make_float3(inverse[0]*n.x+inverse[4]*n.y+inverse[8]*n.z,
        inverse[1]*n.x+inverse[5]*n.y+inverse[9]*n.z,inverse[2]*n.x+inverse[6]*n.y+inverse[10]*n.z);
}
struct Sample { float height, dx, dz; };
// Filter the small impact waves before they become subpixel. Transfer the
// lost slope power to roughness even when the cell search is skipped.
template<bool HeightOnly=false>
__device__ __forceinline__ Sample sampleRain(const Surface& s,float x,float z,float variance=0.f,
                                             float* unresolved=nullptr) {
#ifndef ZENO_WATER_NO_RAIN
    if(s.rain.density>0.f) {
        const auto& field=s.rain;
        const float u=field.x[0]*x+field.x[1]*z+field.x[2];
        z=field.z[0]*x+field.z[1]*z+field.z[2];
        x=u;
        const float spacing=fmaxf(fabsf(x),fabsf(z))*1.192092896e-7f;
        const float area=fmaxf(variance,spacing*spacing);
        const float gain=__expf(-.5f*s.rain.waveNumber2*area);
        if(unresolved)*unresolved+=s.rain.slopeVariance*(1.f-gain*gain);
        if(gain>.001f) {
            const auto r=rain::sample<HeightOnly>(s.rain,x,z);
            return {gain*r.x,gain*(field.x[0]*r.y+field.z[0]*r.z),
                           gain*(field.x[1]*r.y+field.z[1]*r.z)};
        }
    }
#endif
    return {};
}
// Lateral displacement and its Jacobian with respect to the rest plane.
// The mixed derivatives agree until the shoreline envelope is applied.
struct Horizontal {
    float x,z,xx,xz,zx,zz;
    __device__ __forceinline__ void add(const Horizontal& d,float w) {
        x+=w*d.x;z+=w*d.z;xx+=w*d.xx;xz+=w*d.xz;zx+=w*d.zx;zz+=w*d.zz;
    }
    __device__ __forceinline__ void slopes(float& dx,float& dz) const {
        const float a=1.f+xx,b=1.f+zz;
        const float det=fmaxf(.001f,a*b-xz*zx);
        const float sx=(b*dx-zx*dz)/det;
        dz=(a*dz-xz*dx)/det;dx=sx;
    }
};
__device__ __forceinline__ void cubicWeights(float t,float* w) {
    const float t2=t*t,t3=t2*t;
    w[0]=-.5f*t+t2-.5f*t3;w[1]=1.f-2.5f*t2+1.5f*t3;
    w[2]=.5f*t+2.f*t2-1.5f*t3;w[3]=-.5f*t2+.5f*t3;
}
template<bool PositionOnly=false>
__device__ __forceinline__ Sample sampleGrid(const float4* field,unsigned resolution,float u,float v,
                                               unsigned stride=0,Horizontal* lateral=nullptr) {
    u*=resolution;v*=resolution;
    const int ix=int(floorf(u)),iy=int(floorf(v)),mask=int(resolution)-1;
    float wx[4],wy[4];cubicWeights(u-floorf(u),wx);cubicWeights(v-floorf(v),wy);
    Sample out{};
    // Limit live tap data in the water hit programs. Keep all 16 cubic
    // weights and the same accumulation order for every frequency band.
#if defined(ZENO_WATER_ONLY)
    #pragma unroll 2
#endif
    for(int j=0;j<4;++j) {
#if defined(ZENO_WATER_ONLY)
        #pragma unroll
#endif
        for(int i=0;i<4;++i) {
            const unsigned index=((iy+j-1)&mask)*resolution+((ix+i-1)&mask);
            const auto f=field[index];
            const float w=wx[i]*wy[j];
            out.height+=w*f.x;
            if(lateral) {
                lateral->x+=w*f.y;lateral->z+=w*f.z;
                if(!PositionOnly) {
                    const auto a=field[index+stride];
                    lateral->xx+=w*a.z;lateral->zz+=w*a.w;lateral->xz+=w*f.w;
                    out.dx+=w*a.x;out.dz+=w*a.y;
                }
            } else {
                out.dx+=w*f.y;out.dz+=w*f.z;
            }
        }
    }
    if(lateral)lateral->zx=lateral->xz;
    return out;
}
// Average Gaussian pixel power over an exponential distribution of k^2
// with the band's slope-weighted mean. This retains the longer waves in
// a wide band. Transfer the missing power (1-w^2) to the specular lobe.
// Geometry and foam still use the full displacement and compression fields.
struct SlopeFilter {
    float pixelVariance,dx,dz,variance,crest;
    float rippleLoss;
    float2 direction;
    float2 foamSlope; // Shading only. Never perturb the liquid interface used for ray origins.
    Horizontal horizontal;
    // Apply the same response to resolved slopes and its square to
    // unresolved energy. Half strength at 32 rad/m (about 20 cm).
    __device__ __forceinline__ float rippleResponse(float k2) const {
#ifdef ZENO_WATER_NO_WAKE
        return 1.f;
#else
        return 1.f-rippleLoss*(k2/(k2+32.f*32.f));
#endif
    }
    __device__ __forceinline__ void add(Sample a,float4 moments,Horizontal* d,float gain) {
        const float response=rippleResponse(moments.y);
        const float w=rsqrtf(1.f+pixelVariance*moments.y);
        if(d)horizontal.add(*d,response*w*gain);
        const float missing=response*response*fmaxf(0.f,1.f-w*w);
        dx+=response*w*a.dx;dz+=response*w*a.dz;variance+=missing*moments.x;
        direction.x+=missing*moments.z;direction.y+=missing*moments.w;
    }
};
template<bool PositionOnly=false>
__device__ __forceinline__ Sample sampleWaves(const Surface& s,float u,float v,SlopeFilter* guide=nullptr,
                                                Horizontal* lateral=nullptr) {
    if(!s.field || s.amplitude==0.f)return {0,0,0};
    if(isOcean(s) || s.cascades>1){u-=floorf(u);v-=floorf(v);}
    const unsigned count=s.resolution*s.resolution;
    // Keep the decision outside the cubic tap loop. In particular the
    // original height-only path has no horizontal field reads or branches.
    if(!lateral) {
        Sample out=sampleGrid(s.field,s.resolution,u,v);
        if(guide)guide->add(out,s.slopeMoments[0],nullptr,0.f);
        for(unsigned band=1;band<s.cascades;++band) {
            u=(u-floorf(u))*CascadeRatio;v=(v-floorf(v))*CascadeRatio;
            const auto a=sampleGrid(s.field+band*count,s.resolution,u,v);
            if(guide)guide->add(a,s.slopeMoments[band],nullptr,0.f);
            out.height+=a.height;out.dx+=a.dx;out.dz+=a.dz;
        }
        return out;
    }
    Sample out{};
    // Integer domain ratios preserve phase through wrapping. Derivatives
    // already use each band's physical wave numbers.
    for(unsigned band=0;band<s.cascades;++band) {
        Horizontal d{};
        const auto a=sampleGrid<PositionOnly>(s.field+band*count,s.resolution,u,v,count*s.cascades,&d);
        if(guide)guide->add(a,s.slopeMoments[band],&d,s.choppiness);
        lateral->add(d,s.choppiness);
        out.height+=a.height;out.dx+=a.dx;out.dz+=a.dz;
        u=(u-floorf(u))*CascadeRatio;v=(v-floorf(v))*CascadeRatio;
    }
    return out;
}
// Reduce each term before summing. At the horizon even one float ULP of
// ray travel can exceed the period of the finest waves.
__device__ __forceinline__ float wavePhase(float origin,float direction,float t,float center,float period) {
    const float travel=__fmul_rn(direction,t);
    const float residual=__fmaf_rn(direction,t,-travel);
    const float inv=1.f/period;
    const float offset=__fmaf_rn(-rintf(origin*inv),period,origin)
                      -__fmaf_rn(-rintf(center*inv),period,center);
    const float wrapped=__fmaf_rn(-rintf(travel*inv),period,travel);
    return (offset+(wrapped+residual))*inv;
}
__device__ __forceinline__ void applyBoundary(const Surface& s,float x,float z,Sample& out,
                                               Horizontal* lateral,float* shore=nullptr) {
    if(!isOcean(s) && (s.boundaryWidth>0.f || lateral)) {
        const float px=(x-s.center[0])/(s.size[0]*.5f),pz=(z-s.center[2])/(s.size[1]*.5f);
        float distance,dx=0,dz=0;
        if(s.ellipse) {
            const float r=sqrtf(px*px+pz*pz),scale=fminf(s.size[0],s.size[1])*.5f;
            distance=(1.f-r)*scale;
            if(r>1.e-8f){dx=-scale*px/(r*s.size[0]*.5f);dz=-scale*pz/(r*s.size[1]*.5f);}
        } else {
            const float a=(1.f-fabsf(px))*s.size[0]*.5f,b=(1.f-fabsf(pz))*s.size[1]*.5f;
            distance=fminf(a,b);
            if(a<b)dx=px>=0?-1.f:1.f;else dz=pz>=0?-1.f:1.f;
        }
        if(s.boundaryWidth>0.f) {
            const float t=fminf(1.f,fmaxf(0.f,distance/s.boundaryWidth));
            const float fade=t*t*(3.f-2.f*t),derivative=6.f*t*(1.f-t)/s.boundaryWidth;
            out.dx=out.dx*fade+out.height*derivative*dx;out.dz=out.dz*fade+out.height*derivative*dz;out.height*=fade;
        }
        // Keep even a hard-edged basin fixed. Allow room to decelerate
        // toward the wall and include the derivative of the fade.
        if(lateral) {
            const float width=fmaxf(s.boundaryWidth,fmaxf(1.e-6f,8.f*s.amplitude*s.choppiness));
            const float t=fminf(1.f,fmaxf(0.f,distance/width));
            const float f=t*t*(3.f-2.f*t),g=6.f*t*(1.f-t)/width;
            if(shore)*shore=f;
            auto& d=*lateral;
            d.xx=f*d.xx+g*d.x*dx;d.xz=f*d.xz+g*d.x*dz;
            d.zx=f*d.zx+g*d.z*dx;d.zz=f*d.zz+g*d.z*dz;
            d.x*=f;d.z*=f;
        }
    }
}
template<bool PositionOnly=false>
__device__ __forceinline__ Sample sample(const Surface& s,float x,float z,Horizontal* lateral=nullptr,float* shore=nullptr,
                                        float variance=0.f,float* unresolved=nullptr) {
    Sample out=sampleWaves<PositionOnly>(s,(x-s.center[0])/s.period,(z-s.center[2])/s.period,nullptr,lateral);
    const auto r=sampleRain<PositionOnly>(s,x,z,variance,unresolved);
    out.height+=r.height;out.dx+=r.dx;out.dz+=r.dz;
    applyBoundary(s,x,z,out,lateral,shore);
    return out;
}
// The four trail ages share one bilinear lookup per cascade. Add bands
// before applying the threshold so several small waves can break together.
__device__ __forceinline__ float4 foamHistory(const Surface& s,float2 phase) {
    const unsigned n=s.resolution,count=n*n,mask=n-1;
    const float4* field=s.field+2*count*s.cascades;
    float4 total{};
    for(unsigned band=0;band<s.cascades;++band,field+=count) {
        phase.x-=floorf(phase.x);phase.y-=floorf(phase.y);
        const float u=phase.x*n,v=phase.y*n;
        const unsigned x=unsigned(u),y=unsigned(v);
        #pragma unroll
        for(unsigned j=0;j<2;++j)for(unsigned i=0;i<2;++i) {
            const auto q=field[((y+j)&mask)*n+((x+i)&mask)];
            const float w=(i?u-x:1.f-(u-x))*(j?v-y:1.f-(v-y));
            total.x+=w*q.x;total.y+=w*q.y;total.z+=w*q.z;total.w+=w*q.w;
        }
        phase.x*=CascadeRatio;phase.y*=CascadeRatio;
    }
    return total;
}
__device__ __forceinline__ float breaking(float compression,float threshold) {
    const float a=fminf(1.f,fmaxf(0.f,(compression-threshold)*10.f));
    return a*a*(3.f-2.f*a);
}
// A dimensionless proxy for dissipated wave energy. For a travelling
// sinusoid, compression and slope are in quadrature. Only the compressive
// part above the artist's threshold can break. Scale its squared excess
// by the remaining steepness and soften saturation on the strongest caps.
__device__ __forceinline__ float excessEnergy(float c,float threshold,float invKnee) {
    return fmaxf(0.f,c-threshold)*(fmaxf(c,0.f)+threshold)*invKnee;
}
__device__ __forceinline__ float whiteFraction(float energy) {
    return energy*energy/(1.f+energy*energy);
}
__device__ __forceinline__ float foamMask(const Surface& s,const Horizontal& d,float2 phase,float shore,
                                          const Sample& wave,SlopeFilter* guide=nullptr) {
    if(s.foamThreshold>=1.f)return 0.f;
    const float compression=1.f-((1.f+d.xx)*(1.f+d.zz)-d.xz*d.zx);
    const bool ocean=isOcean(s);
    const float t=s.foamThreshold;
    const float4 history=s.foamLifetime>0.f?foamHistory(s,phase):float4{};
    const float recent=s.choppiness*history.x;
    float crest,trail;
    if(ocean) {
        // Half coverage at a strain excess near 0.06. Use the same energy
        // response for every bin, including a recently released breaker.
        const float inv=1.f/(.056f*(2.f*t+.056f));
        const float slope2=(wave.dx*wave.dx+wave.dz*wave.dz)*s.choppiness*s.choppiness;
        const float steep=slope2/(.06f+slope2);
        // Compare like quantities: history contains linear strain averaged
        // over a quarter lifetime, not the instantaneous Jacobian.
        const float change=-(d.xx+d.zz)-recent;
        const float growth=s.foamLifetime>0.f?change/(.09f+fabsf(change)):0.f;
        const float energy=excessEnergy(compression,t,inv)*(.89f+.32f*steep+.2f*growth);
        crest=whiteFraction(energy);
        trail=.40f*whiteFraction(excessEnergy(recent,t,inv))
             +.24f*whiteFraction(excessEnergy(s.choppiness*history.y,t,inv))
             +.14f*whiteFraction(excessEnergy(s.choppiness*history.z,t,inv))
             +.08f*whiteFraction(excessEnergy(s.choppiness*history.w,t,inv));
        // Once compression starts relaxing, leave webs in the water
        // instead of carrying the turbulent cap down the whole back face.
        if(guide)guide->crest=crest*(.76f+.24f*growth);
    } else {
        crest=breaking(.80f*(compression-t),0.f);
        trail=.40f*breaking(recent,t)+.24f*breaking(s.choppiness*history.y,t)
             +.14f*breaking(s.choppiness*history.z,t)+.08f*breaking(s.choppiness*history.w,t);
        if(guide)guide->crest=crest;
    }
    return shore*(crest+(1.f-crest)*trail);
}
__device__ __forceinline__ unsigned foamHash(unsigned i,unsigned j) {
    unsigned h=i*0x7feb352du+j*0x846ca68bu;
    h^=h>>16;h*=0x9e3779b1u;
    return h^(h>>16);
}
// Value noise with optional analytic derivatives for propeller turbulence.
__device__ __forceinline__ float foamNoise(float x,float z,float2* gradient=nullptr) {
    const int i=int(floorf(x)),j=int(floorf(z));
    const float a=x-floorf(x),b=z-floorf(z);
    const float u=a*a*(3.f-2.f*a),v=b*b*(3.f-2.f*b);
    float sum=0.f,dx=0.f,dz=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        const unsigned h=foamHash(unsigned(i)+(k&1),unsigned(j)+(k>>1));
        const float n=float(h>>8)*(1.f/16777216.f),wx=(k&1)?u:1.f-u,wz=(k&2)?v:1.f-v;
        sum+=n*wx*wz;
        if(gradient) {
            dx+=((k&1)?n:-n)*wz;
            dz+=((k&2)?n:-n)*wx;
        }
    }
    if(gradient)*gradient=make_float2(dx*6.f*a*(1.f-a),dz*6.f*b*(1.f-b));
    return sum;
}

// A loose packing of round air pockets with a film around each rim.
// Centres are offset at most .29 of a cell, range at most .70. Only
// the four corners can contribute, including across a cell boundary.
__device__ __forceinline__ float airPockets(float x,float z) {
    const float x0=floorf(x),z0=floorf(z);
    const float u=x-x0,v=z-z0;
    float d=1.f;
    #pragma unroll
    for(int j=0;j<2;++j)for(int i=0;i<2;++i) {
        const unsigned h=foamHash(unsigned(int(x0))+i,unsigned(int(z0))+j);
        const float dx=u-i-.58f*(float(h&1023u)*(1.f/1024.f)-.5f);
        const float dz=v-j-.58f*(float((h>>10)&1023u)*(1.f/1024.f)-.5f);
        const float r=float(h>>20)*(1.f/4096.f);
        const float dist=(dx*dx+dz*dz)/(0.03f+.46f*r*r);
        d=fminf(d,dist);
    }
    // Negative in a transparent pocket, positive in the surrounding wall.
    return (1.f-d)*(3.5f*d-1.f);
}
// Around a travelling crest, the time derivative of the horizontal FFT
// displacement points along propagation. Use a bounded fraction of that
// excursion for slip over the water parcel. This follows crossing waves
// and loops without a frame-to-frame flow accumulator.
__device__ __forceinline__ float2 crestSlip(const Surface& s,const Horizontal& d) {
    const float scale=.42f*rsqrtf(1.f+2.25f*s.amplitude*s.amplitude);
    return make_float2(scale*d.x,scale*d.z);
}
// Decouple the age of the froth from the motion of individual bubbles.
// Shoreline caps have finer pores and less contrast than river rapids.
template<bool River>
__device__ __forceinline__ float shoreDetail(const Surface& s,float amount,float x,float z,float variance,
                                            float fresh,float turbulence,float2 drift,float2* slope) {
    if(!(amount>0.f) || !s.foamTexture || variance>=.012f)return amount;
    const auto film=s.shore.film;
    const float phase=film.phase,other=phase-floorf(phase+.5f);
    const float w=fabsf(2.f*phase-1.f),weight=w*w*(3.f-2.f*w);
    const float x0=x+film.a.x-drift.x*(phase-.5f),z0=z+film.a.y-drift.y*(phase-.5f);
    const float x1=x+film.b.x-drift.x*other,z1=z+film.b.y-drift.y*other;
    constexpr float scale=River?.66f:.766f,cs=River?.508f:.57f,sn=River?.459f:.513f;
    const float u=scale*x0,v=scale*z0;
    const float U=cs*x1+sn*z1,V=cs*z1-sn*x1;
    // Integrate the finest moving features over a short exposure. Keep
    // centimetre-scale bubbles visible when the camera approaches a rapid.
    const float blur=fminf(.000014f,.0000045f*(drift.x*drift.x+drift.y*drift.y));
    const float lod=.5f*log2f(fmaxf(1.f,(12.f*variance+blur)*800.f*800.f));
    const auto a=tex2DLod<float4>(s.foamTexture,u,v,lod);
    const auto b=tex2DLod<float4>(s.foamTexture,U,V,lod);
    const float fade=fminf(1.f,1.5f-125.f*variance);
    // Fresh aerated crests use the dense cap. Only older film opens
    // into connected cells, then thin residual foam breaks into flecks.
    const float contrast=rsqrtf(1.f-2.f*weight*(1.f-weight));
    const float net=contrast*((1.f-weight)*a.x+weight*b.x-.49f);
    const float grains=contrast*((1.f-weight)*a.y+weight*b.y-.65f);
    const float cap=fminf(1.f,fresh+.14f*turbulence);
    const float lace=(1.f-cap)*fminf(1.f,5.f*amount);
    const float detail=River ? (.39f+.74f*lace)*net+(1.06f-.17f*cap)*grains :
        ((.38f+.69f*lace)*net+(.76f-.23f*cap)*grains)*(1.f-.35f*(amount*cap));
    const float signal=amount+fminf(2.6f*amount,1.43f-.68f*amount)*
                       (detail+(River?.24f:.35f)*cap*(1.f-amount));
    if(slope) {
        const float k=(.37f+.29f*turbulence)*fade;
        const float dx=b.z-.5f,dz=b.w-.5f;
        *slope=make_float2(k*((1.f-weight)*(a.z-.5f)+weight*(.742f*dx-.67f*dz)),
                           k*((1.f-weight)*(a.w-.5f)+weight*(.742f*dz+.67f*dx)));
    }
    return amount+fade*(fminf(1.f,fmaxf(0.f,signal))-amount);
}

// Keep bubble sizes in metres, irrespective of wave period.
__device__ __forceinline__ float foamDetail(const Surface& s,float amount,float x,float z,float variance,
                                             float fresh,float2* slope=nullptr,const Horizontal* orbit=nullptr) {
    if(!(amount>0.f) || !s.foamTexture || variance>=.012f)return amount;
    const float X=3.2f*x+1.7f*z,Z=3.2f*z-1.7f*x;
    const float swirl=foamNoise(X,Z)-.5f;
    const float curl=foamNoise(Z*.65f-X*.79f,X*.65f+Z*.79f)-.5f;
    const float u=x+.083f*swirl+.051f*curl,v=z+.075f*curl-.043f*swirl;
    // History separates the active crest from trailing foam. In shallow
    // water the contact velocity and entrained air give the equivalent mask.
    const float pop=fresh*(.002f+.0018f*swirl);
    const float pixels=12.f*variance;
    const float lod=.5f*log2f(fmaxf(1.f,pixels*800.f*800.f));
    const auto a=tex2DLod<float4>(s.foamTexture,.78125f*u,.78125f*v,lod);
    // The moving cap and deposited film each use a single filtered sample.
    // Do not move the film coordinates or change its filter as a wave passes.
    float U=u+pop*s.foamPulse.x,V=v+pop*s.foamPulse.y,capLod=lod;
    if(orbit) {
        const auto slip=crestSlip(s,*orbit);
        U-=slip.x;V-=slip.y;
        const float motion=fminf(.005f,.008f*s.amplitude*s.choppiness);
        capLod=.5f*log2f(fmaxf(1.f,(pixels+motion*motion)*800.f*800.f));
    }
    const auto b=tex2DLod<float4>(s.foamTexture,.714f*U+.646f*V+.37f,
                                  .714f*V-.646f*U+.19f,capLod+.30f);
    const float distanceFade=fminf(1.f,1.5f-125.f*variance);
    const float clump=(.62f*swirl+.42f*curl)*rsqrtf(1.f+variance*480.f);
    const float net=orbit?1.06f*(a.x-.491f):(a.x-.491f)+.37f*(b.x-.491f);
    const float beads=orbit?.72f*(b.y-.65f)+.80f*(a.y-.65f):(b.y-.65f)+.35f*(a.y-.65f);
    const float patch=clump+.84f*net;
    const float cap=.51f*clump+.83f*beads+.32f*net+(orbit?.24f*(b.x-.491f):0.f);
    float detail=patch+fresh*(cap-patch);
    if(s.bubbleTexture && pixels<.000625f) {
        // Follow the displaced parcel. Local phase variation hides the repeat
        // without changing the cycle length when scrubbing or looping.
        const float2 change=tex3DLod<float2>(s.bubbleTexture,2.25f*u,2.25f*v,
            s.bubblePhase+.35f*curl+.16f*swirl,lod-.47f);
        const float visible=fminf(1.f,2.f-pixels*3200.f);
        detail+=visible*(.34f*change.x+fresh*(.23f*change.y-.20f*change.x));
    }
    const float gain=fminf(2.75f*amount,1.5f-.8f*amount);
    // Keep newly aerated crests dense while the gaps open up behind them.
    const float signal=amount+gain*(detail*(1.29f-.39f*fresh)+.43f*fresh*(1.f-amount));
    // Fine relief affects the foam only. Filter the gradients together with
    // coverage to prevent a moving high-frequency normal from sparkling.
    if(slope) {
        const float k=.46f*distanceFade;
        const float t=orbit?.78f*fresh:.22f+.56f*fresh;
        const float dx=b.z-.5f,dz=b.w-.5f;
        *slope=make_float2(k*((1.f-t)*(a.z-.5f)+t*(.742f*dx-.67f*dz)),
                           k*((1.f-t)*(a.w-.5f)+t*(.742f*dz+.67f*dx)));
    }
    return amount+distanceFade*(fminf(1.f,fmaxf(0.f,signal))-amount);
}


// Catmull-Rom value, first and second derivatives in grid coordinates.
// Differentiate the same polynomial used for displacement and buoyancy.
__device__ __forceinline__ float3 wakeCubic(float p,float q,float r,float s,float t) {
    const float a=.5f*(r-p),b=p-2.5f*q+2.f*r-.5f*s,c=.5f*(s-p)+1.5f*(q-r);
    // Interpolate the central second differences for continuous curvature.
    return make_float3(q+t*(a+t*(b+t*c)),a+t*(2.f*b+3.f*c*t),p-2.f*q+r+2.f*c*t);
}
__device__ __forceinline__ float4 shipWave(const WakeGrid& g,float a,float b) {
    const float x=fminf(WakeCols-4.f,(a+g.ahead)*g.alongScale);
    const float y=fminf(WakeRows-4.f,fabsf(b)*g.acrossScale);
    const int u=int(x),v=int(y);
    float3 rows[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        const float* p=g.heights+(v+j)*WakeCols+u;
        rows[j]=wakeCubic(p[0],p[1],p[2],p[3],x-u);
    }
    const auto h=wakeCubic(rows[0].x,rows[1].x,rows[2].x,rows[3].x,y-v);
    const float da=wakeCubic(rows[0].y,rows[1].y,rows[2].y,rows[3].y,y-v).x*g.alongScale;
    const float daa=wakeCubic(rows[0].z,rows[1].z,rows[2].z,rows[3].z,y-v).x*g.alongScale*g.alongScale;
    return make_float4(h.x,da,h.y*copysignf(g.acrossScale,b),daa+h.z*g.acrossScale*g.acrossScale);
}

__device__ __forceinline__ float wakeRamp(float t) {
    t=fminf(1.f,fmaxf(0.f,t));
    return t*t*(3.f-2.f*t);
}
// The propeller jet travels aft in the water while its envelope follows
// the hull. Differentiate both so queries report the correct vertical speed.
__device__ __forceinline__ void propeller(const Wake& w,float a,float b,float4& h,float& rate) {
    const float inv=1.f/w.width;
    const float hull=w.hullLength>0.f?w.hullLength:2.7f*w.width;
    const float t=(a-.39f*hull)*inv,r=b*inv;
    if(t<=0.f || fabsf(r)>1.1f+.34f*t)return;
    const float x=fminf(1.f,1.95f*t),y=1.f-a/w.length;
    const float env=x*x*(3.f-2.f*x)*y*y;
    const float de=11.7f*inv*x*(1.f-x)*y*y-2.f*x*x*(3.f-2.f*x)*y/w.length;
    const float spread=.345f+.105f*t,q=r/spread;
    const float jet=1.48f*w.amplitude*wakeRamp(w.speed*rsqrtf(9.81f*w.width)*2.f)*expf(-q*q);
    const float u=(1.12f*(w.x*w.fx+w.z*w.fz)-a)*inv;
    // Large boils carry shorter, oblique capillary ripples. Rotate the
    // octaves to avoid axial alignment and retain their exact derivatives.
    float2 g,f,m;
    const float chop=foamNoise(4.f*u+2.f*r,6.f*r-1.5f*u,&g)-.5f+
                     .45f*(foamNoise(11.f*u-6.f*r,6.f*u+11.f*r,&f)-.5f)+
                     .15f*(foamNoise(21.f*u+14.f*r,25.f*r-12.f*u,&m)-.5f);
    const float du=(4.f*g.x-1.5f*g.y+.45f*(11.f*f.x+6.f*f.y)+.15f*(21.f*m.x-12.f*m.y))*inv;
    const float dr=(2.f*g.x+6.f*g.y+.45f*(11.f*f.y-6.f*f.x)+.15f*(14.f*m.x+25.f*m.y))*inv;
    const float da=jet*(de+.21f*env*q*q*inv/spread)*chop;
    h.x+=jet*env*chop;
    h.y+=da-jet*env*du;
    h.z+=jet*env*(dr-2.f*q*inv*chop/spread);
    rate+=w.speed*(da+.12f*jet*env*du);
}

// Air entrained below the surface scatters light after the bright surface
// froth has dispersed. Keep both masks independent for material graphs.
__device__ __forceinline__ float2 shipFoam(const WakeGrid& grid,const Wake& w,float a,float b,
                                            float4 wave,const Horizontal* d,float area) {
    if(!grid.whitewater)return {};
    const float inv=1.f/w.width;
    const float hull=w.hullLength>0.f?w.hullLength:2.7f*w.width;
    const float stern=a-.42f*hull;
    // Let old foam follow the FFT's orbital motion. At the source it
    // must stay on the hull, whose coordinates already include the chop.
    const float carried=wakeRamp(stern*inv*.45f);
    const float u=(a+grid.ahead+(d?carried*(d->x*w.fx+d->z*w.fz):0.f))*
                  ((FoamCols-1.f)/(w.length+grid.ahead));
    const float v=(b-(d?carried*(d->x*w.fz-d->z*w.fx):0.f))*grid.foamScale+.5f*(FoamRows-1);
    float film=0.f,air=0.f;
    if(u>=0.f && u<FoamCols-1 && v>=0.f && v<FoamRows-1) {
        const int i=int(u),j=int(v);
        const float x=u-i,y=v-j;
        #pragma unroll
        for(int k=0;k<4;++k) {
            const unsigned p=grid.whitewater[(j+(k>>1))*FoamCols+i+(k&1)];
            const float weight=((k&1)?x:1.f-x)*((k&2)?y:1.f-y)/65535.f;
            film+=weight*(p&65535u);
            air+=weight*(p>>16);
        }
    }
    const float compression=d?1.f-(1.f+d->xx)*(1.f+d->zz)+d->xz*d->zx:0.f;
    // Curvature by itself marks long, unbroken stripes along the Kelvin
    // crests. Require overturning tendency and local transport as well.
    const float crest=wakeRamp((-wave.w*w.width-1.4f)*.5f)*wakeRamp(wave.x*inv*40.f);
    const float breaking=grid.breakerFoam*crest*wakeRamp(3.f*compression+.8f*air);
    if(film>0.f || breaking>0.f) {
        const float x=(w.x*w.fx+w.z*w.fz-a-(d?d->x*w.fx+d->z*w.fz:0.f))*inv;
        const float y=(b-(d?d->x*w.fz-d->z*w.fx:0.f))*inv;
        const float patch=foamNoise(15.f*x-7.f*y,13.f*y+9.f*x);
        const float pores=foamNoise(88.f*x+34.f*y,97.f*y-47.f*x);
        film+=.17f*breaking*wakeRamp(3.4f*patch-1.5f)*wakeRamp((w.length-a)*inv);
        const float voids=airPockets(18.f*x-7.f*y+patch,26.f*y+9.f*x);
        film*=.29f+1.24f*wakeRamp(1.8f*pores+.8f*patch-.78f+.54f*voids/(1.f+area*inv*inv*23000.f));
    }
    const float strength=wakeRamp(w.speed*rsqrtf(9.81f*w.width)*2.f)*wakeRamp(25.f*w.amplitude*inv);
    return make_float2(strength*fminf(1.f,film),strength*air);
}


// Separate the short-lived sheet at entry from the much longer lived
// gravity wave. A little trapped air stays near the collapsing cavity.
__device__ __forceinline__ void impactCrown(const Wake& w,float x,float z,float radius,float2 grad,
                float age,float ramp,float end,float& height,float& gx,float& gz,float& froth) {
    const float inv=1.f/w.width;
    const float travel=age*w.groupSpeed*inv;
    const float r=radius*inv;
    const float weight=ramp*end*end;
    froth=0.f;
    if(w.entryAspect>0.f && r<2.f) {
        // Short-lived air dragged back up by the collapsing cavity.
        // Keep it near the entry point instead of moving it with the ring.
        const float t=(travel-.69f)*2.85f;
        const float patch=foamNoise(4.7f*x*inv,4.7f*z*inv);
        froth=.40f*weight*expf(-t*t-2.9f*r*r)*wakeRamp(3.f*patch-.92f);
    }

    const float front=(w.entryAspect>0.f?.86f:.24f)+1.64f*travel;
    const float offset=r-front;
    const float width=.14f+.042f*travel;
    if(fabsf(offset)>4.f*width+.26f)return;
    const float f=inv/(1.f+.49f*travel);
    float2 a,b;
    const float swirl=foamNoise(1.53f*f*x-.77f*f*z+.3f,1.53f*f*z+.77f*f*x+.6f,&a)-.5f;
    const float lace=foamNoise(5.6f*f*x+2.4f*f*z,5.6f*f*z-2.4f*f*x,&b)-.5f;
    const float ax=f*(1.53f*a.x+.77f*a.y),az=f*(1.53f*a.y-.77f*a.x);
    const float bx=f*(5.6f*b.x-2.4f*b.y),bz=f*(5.6f*b.y+2.4f*b.x);
    const float q=(offset+.23f*swirl+.062f*lace)/width;
    const float lip=expf(-q*q);
    const float rim=.88f+.68f*swirl+.86f*lace;
    const float fringe=rim*rim;
    const float gain=w.foam*fminf(w.amplitude,.48f*w.width)*weight*1.36f*expf(-1.5f*travel-1.92f*travel*travel);
    const float slope=-2.f*q*fringe/width;
    height+=gain*lip*fringe;
    gx+=gain*lip*(slope*(inv*grad.x+.23f*ax+.062f*bx)+2.f*rim*(.68f*ax+.86f*bx));
    gz+=gain*lip*(slope*(inv*grad.y+.23f*az+.062f*bz)+2.f*rim*(.68f*az+.86f*bz));

    // Aeration drains and fragments rather than widening with the packet.
    // The broader, almost clear lip catches the environment by reflection.
    const float strip=q+.56f*lace;
    const float laceMask=wakeRamp(.82f+1.38f*swirl+1.9f*lace-.56f*travel);
    const float bubbles=expf(-3.45f*strip*strip)*(.13f+.67f*laceMask);
    froth+=weight*expf(-1.48f*travel)*bubbles;
}

// Standalone stationary sources emit circular ripples. The analytical
// solution also covers a cold seek or a hull outside the interaction grid.
__device__ __forceinline__ void addWake(const Surface& s,const WakeSource& source,float x,float z,
                    Sample& wave,const Horizontal* d,float* foam,SlopeFilter* guide,float3* velocity,float* bubbles,
                    float blend) {
    const auto& w=source.wake;
    const auto& grid=source.grid;
    const float restX=x,restZ=z;
    x+=d?d->x:0.f;z+=d?d->z:0.f;
    const float X=x-w.x,Z=z-w.z;
    const float k=6.28318530718f/w.wavelength;
    float height,gx,gz,rate,froth,air=0.f;
    if(w.speed>0.f) {
        const float a=-X*w.fx-Z*w.fz,b=X*w.fz-Z*w.fx;
        if(!grid.heights || a<=-grid.ahead || a>=w.length ||
           fabsf(b)*grid.acrossScale>=WakeRows-4.f)return;
        // Include two interpolation taps on either side of the fan.
        if(fabsf(b)>1.55f*w.width+grid.spread*(a+grid.ahead+2.f/grid.alongScale)
                    +2.f/grid.acrossScale)return;
        auto h=shipWave(grid,a,b);
        rate=w.speed*h.y;
        if(w.propeller && blend<1.f) {
            auto jet=h;
            float dr=rate;
            propeller(w,a,b,jet,dr);
            h.x+=(1.f-blend)*(jet.x-h.x);h.y+=(1.f-blend)*(jet.y-h.y);
            h.z+=(1.f-blend)*(jet.z-h.z);rate+=(1.f-blend)*(dr-rate);
        }
        // Keep the dispersive near field. The moving solver owns the far
        // disturbance, so turning cannot sweep the entire fan sideways.
        const float aft=.5f*(w.hullLength>0.f?w.hullLength:2.7f*w.width);
        const float span=w.propeller?5.f*w.width:w.length;
        const float q=fminf(1.f,fmaxf(0.f,(a-aft)/span));
        const float fade=1.f-blend*q*q*(3.f-2.f*q);
        const float df=-6.f*blend*q*(1.f-q)/span;
        rate=rate*fade+w.speed*h.x*df;
        h.y=fade*h.y+h.x*df;
        h.x*=fade;h.z*=fade;
        height=h.x;
        gx=-w.fx*h.y+w.fz*h.z;gz=-w.fz*h.y-w.fx*h.z;
        const auto white=foam && w.foam>0.f?shipFoam(grid,w,a,b,h,d,guide?guide->pixelVariance:0.f):float2{};
        froth=(1.f-blend)*white.x;air=(1.f-blend)*white.y;
    } else {
        const float core=.01f*w.width*w.width;
        float radius=sqrtf(X*X+Z*Z+core);
        float2 grad=make_float2(X/radius,Z/radius);
        if(w.entryAspect>1.f) {
            // Match the projected contact ellipse at entry. Farther out
            // wave propagation becomes isotropic. Differentiate the blend
            // too, so the shading normal and probe velocity stay consistent.
            const float u=(X*w.fx+Z*w.fz)/w.entryAspect;
            const float v=(Z*w.fx-X*w.fz)*w.entryAspect;
            const float ex=u*w.fx-v*w.fz,ez=u*w.fz+v*w.fx;
            const float e=sqrtf(X*ex+Z*ez+core);
            const float r2=radius*radius;
            const float blend=16.f*w.width*w.width/(16.f*w.width*w.width+r2);
            const float dr=(1.f-blend)*(1.f-2.f*blend*(e-radius)/radius);
            grad=make_float2(dr*grad.x+blend*ex/e,dr*grad.y+blend*ez/e);
            radius+=blend*(e-radius);
        }
        if(radius>=w.length)return;
        const float t=1.f-radius/w.length;
        if(w.impulseDuration>0.f) {
            // A transient packet with independent group and phase speed.
            // The emitter precomputes both for the selected depth.
            const float age=w.phase;
            if(!(age>0.f && age<w.impulseDuration))return;
            const float speed=w.groupSpeed;
            const float scale=.86f*w.width+.18f*age*speed;
            const float q=(radius-age*speed)/scale;
            // Six standard deviations put the discarded displacement below
            // float precision on the main wave, including for a steep hit.
            if(fabsf(q)>6.f)return;
            const float end=1.f-age/w.impulseDuration;
            const float onset=w.entryAspect>0.f?fmaxf(12.f,10.f/w.impulseDuration):10.f/w.impulseDuration;
            const float a=fminf(1.f,age*onset);
            const float ramp=a*a*(3.f-2.f*a);
            const float e=expf(-.5f*q*q)*rsqrtf(1.f+radius/w.width);
            const float gain=w.amplitude*t*t*end*end*e;
            float sn,cs;sincosf(k*radius-age*w.phaseRate,&sn,&cs);
            height=gain*ramp*cs;
            const float dr=-gain*ramp*(k*sn+cs*(q/scale+.5f/(w.width+radius)))
                          -2.f*gain*ramp*cs/(w.length-radius);
            gx=dr*grad.x;gz=dr*grad.y;
            const float dramp=6.f*a*(1.f-a)*onset;
            rate=gain*(ramp*w.phaseRate*sn+cs*dramp)+height*
                (q*(1.f+.18f*q)*speed/scale-2.f/(w.impulseDuration-age));
            froth=0.f;
            if(w.entryAspect>0.f && radius<2.f*w.width) {
                // Cavity collapse and the rebound jet belong to the liquid,
                // even with foam disabled. Differentiate in time for probes.
                const float inv=1.f/w.width,r=radius*inv,t=age*speed*inv;
                const float tau=t-.61f;
                const float dip=-1.24f*expf(-4.8f*r*r-8.f*t*t);
                const float jet=3.08f*expf(-17.f*r*r-35.f*tau*tau);
                const float pulse=w.amplitude*end*end;
                const float h=pulse*ramp*(dip+jet);
                const float dh=-pulse*ramp*r*inv*(9.6f*dip+34.f*jet);
                height+=h;
                gx+=dh*grad.x;gz+=dh*grad.y;
                rate+=pulse*(dramp*(dip+jet)-ramp*speed*inv*(16.f*t*dip+70.f*tau*jet))
                     -2.f*h/(w.impulseDuration-age);
            }
            // Buoyancy probes follow liquid. Geometry, motion and shading
            // all follow the same displaced top surface of the froth.
            if(!velocity && w.foam>0.f)
                impactCrown(w,X,Z,radius,grad,age,ramp,end,height,gx,gz,froth);
        } else {
            const float falloff=rsqrtf(1.f+radius/w.width);
            const float gain=w.amplitude*falloff*t*t;
            float sn,cs;sincosf(k*radius-w.phase,&sn,&cs);
            height=gain*cs;
            const float dr=-gain*k*sn-height*.5f/(w.width+radius)-2.f*w.amplitude*falloff*t*cs/w.length;
            gx=dr*X/radius;gz=dr*Z/radius;
            rate=gain*sn*w.phaseRate;
            froth=t*t*falloff*fmaxf(0.f,cs);
        }
    }
    if(!isOcean(s) && s.boundaryWidth>0.f) {
        const float px=(x-s.center[0])/(.5f*s.size[0]),pz=(z-s.center[2])/(.5f*s.size[1]);
        const float radius=sqrtf(px*px+pz*pz),scale=.5f*fminf(s.size[0],s.size[1]);
        const float ax=(1.f-fabsf(px))*.5f*s.size[0],az=(1.f-fabsf(pz))*.5f*s.size[1];
        const float distance=s.ellipse?(1.f-radius)*scale:fminf(ax,az);
        const float t=fminf(1.f,fmaxf(0.f,distance/s.boundaryWidth)),fade=t*t*(3.f-2.f*t);
        const float df=height*6.f*t*(1.f-t)/s.boundaryWidth;
        gx=gx*fade-df*(s.ellipse?2.f*scale*px/(s.size[0]*fmaxf(1.e-8f,radius)):(ax<az?copysignf(1.f,px):0.f));
        gz=gz*fade-df*(s.ellipse?2.f*scale*pz/(s.size[1]*fmaxf(1.e-8f,radius)):(ax<az?0.f:copysignf(1.f,pz)));
        height*=fade;rate*=fade;froth*=fade;air*=fade;
    }
    // The emitter stays in displaced XZ. Pull the gradient back to rest
    // coordinates before the common inverse-Jacobian shading correction.
    wave.height+=height;
    wave.dx+=d?gx*(1.f+d->xx)+gz*d->zx:gx;
    wave.dz+=d?gz*(1.f+d->zz)+gx*d->xz:gz;
    if(guide) {
        const auto& h=guide->horizontal;
        const float f=rsqrtf(1.f+guide->pixelVariance*k*k);
        guide->dx+=f*(gx*(1.f+h.xx)+gz*h.zx);
        guide->dz+=f*(gz*(1.f+h.zz)+gx*h.xz);
        guide->variance+=(1.f-f*f)*(gx*gx+gz*gz);
    }
    if(velocity)velocity->y+=rate+gx*velocity->x+gz*velocity->z;
    if(foam && froth>0.f && w.impulseDuration>0.f) {
        float2 slope{};
        const float area=guide?guide->pixelVariance:0.f;
        const float fresh=fminf(1.f,.72f*froth);
        froth=foamDetail(s,froth,restX,restZ,area,fresh,guide?&slope:nullptr);
        if(guide) {
            guide->foamSlope.x+=w.foam*froth*slope.x;
            guide->foamSlope.y+=w.foam*froth*slope.y;
        }
    } else if(foam && froth>0.f && w.speed==0.f) {
        const float scale=2.f/w.width;
        const float x0=restX*scale,z0=restZ*scale;
        const float patch=foamNoise(3.f*x0,3.f*z0);
        const float grain=foamNoise(19.f*x0+7.f*z0,19.f*z0-7.f*x0);
        froth*=fminf(1.f,fmaxf(0.f,2.5f*(.42f*patch+.58f*grain-.28f)));
    }
    if(foam)*foam+=(1.f-*foam)*w.foam*froth;
    if(bubbles)*bubbles+=(1.f-*bubbles)*w.foam*air;
}
// The liquid solver is unchanged. Lift the top of the aerated layer
// using the same coverage and rest coordinates for tessellation, motion
// and shading. Neither the contact texture nor camera LOD enters height.
__device__ __forceinline__ void foamCap(Sample& wave,SlopeFilter* guide,float x,float z,
                                        float lift,float wash,float du,float dv) {
    const float volume=wash*wash*(3.f-2.f*wash);
    const float derivative=6.f*wash*(1.f-wash);
    float2 g,h;
    const float a=foamNoise(fmaf(3.7f,x,2.1f*z),fmaf(3.7f,z,-2.1f*x),&g);
    const float b=foamNoise(fmaf(7.8f,x,-4.6f*z),fmaf(7.8f,z,4.6f*x),&h);
    const float thick=lift*(.22f+.88f*a+.56f*b);
    wave.height+=volume*thick;
    const float dx=derivative*du*thick+lift*volume*(.88f*(3.7f*g.x-2.1f*g.y)+.56f*(7.8f*h.x+4.6f*h.y));
    const float dz=derivative*dv*thick+lift*volume*(.88f*(3.7f*g.y+2.1f*g.x)+.56f*(7.8f*h.y-4.6f*h.x));
    wave.dx+=dx;wave.dz+=dz;
    if(guide) {
        const float w=rsqrtf(1.f+guide->pixelVariance*1200.f);
        guide->dx+=w*dx;guide->dz+=w*dz;
        guide->variance+=(1.f-w*w)*(dx*dx+dz*dz);
    }
}
__device__ __forceinline__ void addShore(const ShoreField& grid,float x,float z,Sample& wave,
                                         float* foam,SlopeFilter* guide,float3* velocity,Horizontal* lateral=nullptr,float* air=nullptr,const Surface* surface=nullptr) {
    const float u=(x-grid.x)*grid.scale,v=(z-grid.z)*grid.scale;
    if(!(u>=0.f && v>=0.f && u<grid.size-1 && v<grid.size-1))return;
    const unsigned i=unsigned(u),j=unsigned(v);
    const float a=u-i,b=v-j;
    const auto* p=grid.cells+j*grid.size+i;
    const auto l=p[0],r=p[1],s=p[grid.size],t=p[grid.size+1];
    const float h=wave.height;
    const float gain=(1-b)*((1-a)*l.y+a*r.y)+b*((1-a)*s.y+a*t.y);
    // Pin the contact line to the bottom. A fading height alone still lets
    // horizontal FFT motion carry a thin sheet through the sloping beach.
    const float gx=grid.scale*((1-b)*(r.y-l.y)+b*(t.y-s.y));
    const float gz=grid.scale*((1-a)*(s.y-l.y)+a*(t.y-r.y));
    auto damp=[&](Horizontal& d) {
        d.xx=gain*d.xx+d.x*gx;d.xz=gain*d.xz+d.x*gz;
        d.zz=gain*d.zz+d.z*gz;d.zx=gain*d.zx+d.z*gx;
        d.x*=gain;d.z*=gain;
    };
    if(lateral)damp(*lateral);
    if(guide)damp(guide->horizontal);
    if(velocity){velocity->x*=gain;velocity->z*=gain;}
    const float h0=l.x+h*l.y,h1=r.x+h*r.y,h2=s.x+h*s.y,h3=t.x+h*t.y;
    wave.height=(1-b)*((1-a)*h0+a*h1)+b*((1-a)*h2+a*h3);
    // A derivative of the bilinear height jumps at every texel boundary.
    // Interpolate central differences instead. Position-only calls discard
    // the slopes, so building geometry needs only the four samples above.
    float dx=grid.scale*((h1-h0)*(1-b)+(h3-h2)*b);
    float dz=grid.scale*((h2-h0)*(1-a)+(h3-h1)*a);
    if(gain<1.f && i && j && i+2<grid.size && j+2<grid.size) {
        const int row=int(grid.size);
        const auto at=[&](int k){return p[k].x+h*p[k].y;};
        dx=.5f*grid.scale*((1-b)*((1-a)*(h1-at(-1))+a*(at(2)-h0))+
                                b*((1-a)*(h3-at(row-1))+a*(at(row+2)-h2)));
        dz=.5f*grid.scale*((1-a)*((1-b)*(h2-at(-row))+b*(at(2*row)-h0))+
                                a*((1-b)*(h3-at(1-row))+b*(at(2*row+1)-h1)));
    }
    wave.dx=gain*wave.dx+dx;
    wave.dz=gain*wave.dz+dz;
    if(guide) {
        guide->dx=gain*guide->dx+dx;
        guide->dz=gain*guide->dz+dz;
        guide->variance*=gain*gain;
        guide->direction.x*=gain*gain;guide->direction.y*=gain*gain;
    }
    const float aux=(1-b)*((1-a)*l.w+a*r.w)+b*((1-a)*s.w+a*t.w);
    if(foam || grid.foamLift>0.f) {
        // Bound coverage to the four supporting cells so a dry edge
        // cannot grow a halo. Derivatives are dead in position-only calls.
        float wash=(1-b)*((1-a)*l.z+a*r.z)+b*((1-a)*s.z+a*t.z);
        if(wash>0.f) {
            float du=(1-b)*(r.z-l.z)+b*(t.z-s.z),dv=(1-a)*(s.z-l.z)+a*(t.z-r.z);
            if(i && j && i+2<grid.size && j+2<grid.size) {
                const int row=int(grid.size);
                const auto along=[&](int k) {
                    return wakeCubic(p[k-1].z,p[k].z,p[k+1].z,p[k+2].z,a);
                };
                const auto m=along(-row),n=along(0),o=along(row),q=along(2*row);
                const auto field=wakeCubic(m.x,n.x,o.x,q.x,b);
                du=wakeCubic(m.y,n.y,o.y,q.y,b).x;
                dv=field.y;
                const float lo=fminf(fminf(l.z,r.z),fminf(s.z,t.z));
                const float hi=fmaxf(fmaxf(l.z,r.z),fmaxf(s.z,t.z));
                wash=fminf(hi,fmaxf(lo,field.x));
            }
            // Only floating foam has depth. A thin film on exposed sand
            // has coverage but no suspended air to support a raised layer.
            if(grid.foamLift>0.f && aux>0.f) {
                const float t=fminf(1.f,6.f*aux);
                const float lift=grid.foamLift*t*t*(3.f-2.f*t);
                foamCap(wave,guide,x-grid.x,z-grid.z,lift,wash,du*grid.scale,dv*grid.scale);
            }
        }
        // Band-limit each octave by its spatial footprint and by how far
        // the pattern travels between samples. Leave the simulated foam
        // envelope intact, including when a wave deposits foam on sand.
        if(foam && grid.river.banks && grid.contact && surface) {
            const auto* cell=grid.contact+j*grid.size+i;
            const unsigned offset=grid.bankRate?cell->y:0;
            float2 drift{};
            float fresh=0.f,turbulence=0.f;
            if(grid.bankRate)wash=0.f;
            if(offset || (!grid.bankRate && wash>0.f)) {
                const unsigned rate=grid.bankRate,row=rate+1;
                const float x0=rate?a*rate:a,y0=rate?b*rate:b;
                const unsigned ix=unsigned(x0),iy=unsigned(y0);
                const float f=x0-ix,g=y0-iy;
                const auto* q=rate?grid.contact+offset+iy*row+ix:cell;
                const unsigned pitch=rate?row:grid.size;
                const auto gather=[&](uint2 sample,float w) {
                    if(rate) {
                        wash+=w*float(sample.x&65535u)*(1.f/65535.f);
                        turbulence+=w*float((sample.x>>16)&255u)*(1.f/255.f);
                    }
                    fresh+=w*float(sample.x>>24)*(1.f/255.f);
                    drift.x+=w*float(short(sample.y&65535u))*(1.f/4096.f);
                    drift.y+=w*float(short(sample.y>>16))*(1.f/4096.f);
                };
                gather(q[0],(1-f)*(1-g));gather(q[1],f*(1-g));
                gather(q[pitch],(1-f)*g);gather(q[pitch+1],f*g);
                if(wash>0.f) {
                    const float area=guide?guide->pixelVariance:0.f;
                    float2 relief{};
                    wash=shoreDetail<true>(*surface,wash,x-grid.x,z-grid.z,area,fresh,turbulence,
                                     drift,guide?&relief:nullptr);
                    if(guide) {
                        guide->foamSlope.x=wash*relief.x+(1.f-wash)*gain*guide->foamSlope.x;
                        guide->foamSlope.y=wash*relief.y+(1.f-wash)*gain*guide->foamSlope.y;
                    }
                }
            }
        } else if(foam && wash>0.f && surface) {
            float X=x-grid.x,Z=z-grid.z,speed=0.f;
            if(grid.contact) {
                const auto* q=grid.contact+j*grid.size+i;
                const auto flow=[&](uint2 texel,float weight) {
                    speed+=weight*float(texel.x>>24)*(1.f/64.f);
                    X-=weight*float(short(texel.y&65535u))*(1.f/4096.f);
                    Z-=weight*float(short(texel.y>>16))*(1.f/4096.f);
                };
                flow(q[0],(1-b)*(1-a));flow(q[1],(1-b)*a);
                flow(q[grid.size],b*(1-a));flow(q[grid.size+1],b*a);
            }
            // A fixed reference interval keeps seeks, stills and playback
            // identical even when the renderer skips timeline frames.
            const float travel=speed*(1.f/24.f);
            const float area=guide?guide->pixelVariance:0.f;
            float2 relief{};
            // Cumulative offsets can reverse as the run-up drains, so don't
            // multiply them by a second, sawtooth time coordinate.
            const float fresh=__saturatef(.62f*speed+.76f*aux+.17f*wash);
            const float turbulence=__saturatef(.54f*speed+.67f*aux);
            constexpr float drift=.19f;
            const float U=x-grid.x+drift*(X-x+grid.x),V=z-grid.z+drift*(Z-z+grid.z);
            const float blur=travel*drift*.30f;
            const float filteredArea=area+fminf(5.25f*area,1.e-6f)+fminf(blur*blur,.000015f);
            wash=shoreDetail<false>(*surface,wash,U,V,filteredArea,fresh,turbulence,
                             float2{},guide?&relief:nullptr);
            if(guide) {
                guide->foamSlope.x=wash*relief.x+(1.f-wash)*gain*guide->foamSlope.x;
                guide->foamSlope.y=wash*relief.y+(1.f-wash)*gain*guide->foamSlope.y;
            }
        }
        if(foam)*foam=wash+(1.f-wash)*gain*(*foam);
    }
    // Queries publish the vertical rate. Render banks reuse that channel
    // for entrained air and mask it once after combining the surface foam.
    if(grid.contact) {
        if(air)*air=aux;
    } else if(velocity)velocity->y=velocity->y*gain+aux;
}
#ifndef ZENO_WATER_NO_WAKE
// Sample the smooth, advected layer at the hit before filtering the
// spectrum. Fine foam pores must not switch wind waves on and off.
__device__ __forceinline__ float wakeRippleLoss(const FlowField& grid,float x,float z) {
    const float u=(x-grid.x)*grid.scale,v=(z-grid.z)*grid.scale;
    if(!(u>=0.f && v>=0.f && u<FlowSize-1 && v<FlowSize-1))return 0.f;
    const auto* p=grid.cells+int(v)*FlowSize+int(u);
    auto load=[](float w) {
        const unsigned q=__float_as_uint(w);
        return float(q&65535)+3.f*float(q>>16);
    };
    const float a=u-int(u),b=v-int(v);
    const float mass=((1.f-b)*((1.f-a)*load(p[0].w)+a*load(p[1].w))+
                       b*((1.f-a)*load(p[FlowSize].w)+a*load(p[FlowSize+1].w)))/65535.f;
    return .86f*mass/(mass+.08f);
}
__device__ __forceinline__ void addFlow(const Surface& s,float x,float z,Sample& wave,const Horizontal* d,
                                        float* foam,SlopeFilter* guide,float* air,float3* velocity) {
    const auto& grid=s.flow;
    const float X=x+(d?d->x:0.f),Z=z+(d?d->z:0.f);
    const float u=(X-grid.x)*grid.scale,v=(Z-grid.z)*grid.scale;
    if(!(u>=0.f && v>=0.f && u<FlowSize-1 && v<FlowSize-1))return;
    const int i=int(u),j=int(v);
    const float a=u-i,b=v-j;
    const auto* p=grid.cells+j*FlowSize+i;
    const auto l=p[0],r=p[1],m=p[FlowSize],n=p[FlowSize+1];
    auto bilerp=[&](float A,float B,float C,float D){return (1-b)*((1-a)*A+a*B)+b*((1-a)*C+a*D);};
    float gain=1.f;
    if(!isOcean(s) && s.boundaryWidth>0.f) {
        const float px=2.f*(X-s.center[0])/s.size[0],pz=2.f*(Z-s.center[2])/s.size[1];
        const float dist=s.ellipse?(1.f-sqrtf(px*px+pz*pz))*fminf(s.size[0],s.size[1]):
                          fminf((1.f-fabsf(px))*s.size[0],(1.f-fabsf(pz))*s.size[1]);
        gain=wakeRamp(.5f*dist/s.boundaryWidth);
    }
    wave.height+=gain*bilerp(l.x,r.x,m.x,n.x);
    const float gx=gain*bilerp(l.y,r.y,m.y,n.y),gz=gain*bilerp(l.z,r.z,m.z,n.z);
    wave.dx+=d?gx*(1.f+d->xx)+gz*d->zx:gx;
    wave.dz+=d?gz*(1.f+d->zz)+gx*d->xz:gz;
    const float area=guide?guide->pixelVariance:0.f;
    if(guide) {
        const auto& h=guide->horizontal;
        const float w=rsqrtf(1.f+area*grid.scale*grid.scale*1.5f);
        guide->dx+=w*(gx*(1.f+h.xx)+gz*h.zx);
        guide->dz+=w*(gz*(1.f+h.zz)+gx*h.xz);
        guide->variance+=(1.f-w*w)*(gx*gx+gz*gz);
    }
    if(velocity) {
        velocity->y+=gain*bilerp(l.w,r.w,m.w,n.w)+gx*velocity->x+gz*velocity->z;
        return;
    }
    const unsigned c0=__float_as_uint(l.w),c1=__float_as_uint(r.w),c2=__float_as_uint(m.w),c3=__float_as_uint(n.w);
    float film=gain*bilerp(c0&65535,c1&65535,c2&65535,c3&65535)/65535.f;
    // Raise only the dense, freshly churned part of a wake. All three
    // callers (geometry, shading and motion) see exactly the same height.
    if(film>.012f) {
        constexpr float ramp=1.85f;
        // Break up the layer on the scale of a propeller eddy. Weight
        // both the optical density and the actual crest by the local
        // concentration so holes cut through the aerated layer.
        float2 eddy;
        const float field=foamNoise(1.65f*x+.87f*z,1.65f*z-.87f*x,&eddy);
        const float t=fminf(1.f,fmaxf(0.f,(field-.16f)*1.48f));
        const float mix=t*t*(3.f-2.f*t);
        const float cap=fminf(1.f,(film-.012f)*ramp);
        const float depth=cap*(.36f+.64f*mix);
        const float dc=cap*.64f*6.f*t*(1.f-t)*1.48f;
        const float slope=cap<1.f?gain*grid.scale*ramp*(.36f+.64f*mix)/65535.f:0.f;
        const float d0=float(c0&65535),d1=float(c1&65535),d2=float(c2&65535),d3=float(c3&65535);
        const float du=slope*((1-b)*(d1-d0)+b*(d3-d2));
        const float dv=slope*((1-a)*(d2-d0)+a*(d3-d1));
        // The flow grid is Eulerian. Pull its gradient back to the
        // rest plane before combining it with the moving foam detail.
        const float sx=d?du*(1.f+d->xx)+dv*d->zx:du;
        const float sz=d?dv*(1.f+d->zz)+du*d->xz:dv;
        foamCap(wave,guide,x,z,.065f,depth,sx+dc*(1.65f*eddy.x-.87f*eddy.y),
                sz+dc*(1.65f*eddy.y+.87f*eddy.x));
        if(foam && grid.film) {
            // Filter fine, moving surface parcels back to the coarse
            // solution as the projected footprint exceeds a film texel.
            const float scale=grid.scale*FilmScale;
            const float weight=1.f-wakeRamp((12.f*area*scale*scale-.42f)*.38f);
            if(weight>0.f) {
                const float U=u*FilmScale,V=v*FilmScale;
                const int I=int(U),J=int(V);
                const float A=U-I,B=V-J;
                const auto* q=grid.film+J*FilmSize+I;
                const float high=((1.f-B)*((1.f-A)*q[0]+A*q[1])+
                                   B*((1.f-A)*q[FilmSize]+A*q[FilmSize+1]))/255.f;
                // Keep some coarse coverage for breaking waves and
                // entrained air that have no surface particle yet.
                film+=weight*.66f*(gain*high-film);
            }
        }
        film=.012f+(film-.012f)*(.39f+.61f*mix);
    }
    if(!foam)return;
    const float entrained=gain*bilerp(c0>>16,c1>>16,c2>>16,c3>>16)/65535.f;
    if(air)*air+=(1.f-*air)*entrained;
    if(film>.001f && area<.012f) {
        float2 slope{};
        const float weight=fminf(1.f,1.5f-125.f*area);
        // Thin draining patches open into a network while newly
        // entrained air keeps the breaking crest densely stippled.
        const float fresh=wakeRamp(2.3f*film+2.6f*entrained);
        film=foamDetail(s,film,x,z,area,fresh,guide?&slope:nullptr);
        if(guide) {
            guide->foamSlope.x+=weight*film*slope.x;
            guide->foamSlope.y+=weight*film*slope.y;
        }
    }
    *foam+=(1.f-*foam)*film;
}
#endif
} // namespace zeno_water_device
#include "WaterFreezing.h"
namespace zeno_water_device {
__device__ __forceinline__ float addInteraction(const Surface& s,float x,float z,Sample& wave,
                    Horizontal* d,float* foam=nullptr,SlopeFilter* guide=nullptr,float3* velocity=nullptr,
                    float* bubbles=nullptr,IceSample* ice=nullptr) {
    if(foam && *foam>0.f) {
        // At the horizon the spacing between representable positions
        // can exceed a foam patch even for rays with no pixel footprint.
        const float spacing=fmaxf(fabsf(x),fabsf(z))*1.192092896e-7f;
        const float area=fmaxf(guide?guide->pixelVariance:0.f,spacing*spacing);
        if(area<.012f) {
            const float fade=fminf(1.f,1.5f-125.f*area);
            float2 relief{};
            const float fresh=guide?guide->crest:*foam;
            if(!hasShore(s) || s.shore.river.banks)
                *foam=foamDetail(s,*foam,x,z,area,fresh,guide?&relief:nullptr,isOcean(s)?d:nullptr);
            else {
                // Surface coordinates already follow the FFT displacement. Use a small
                // additional orbital slip without changing the geometry.
                const float2 slip=d?crestSlip(s,*d):float2{};
                const float age=__saturatef(fresh/fmaxf(.2f,*foam));
                const float turbulence=d?__saturatef(-d->xx-d->zz):fresh;
                const float blur=fminf(.000025f,.000015f*age*age*s.choppiness*s.choppiness);
                *foam=shoreDetail<false>(s,*foam,x-.36f*slip.x,z-.36f*slip.y,area+blur,age,turbulence,
                                  float2{},guide?&relief:nullptr);
            }
            if(guide)guide->foamSlope=make_float2(fade*(*foam)*relief.x,fade*(*foam)*relief.y);
        }
    }
    float air=0.f;
    if(hasShore(s))addShore(s.shore,x,z,wave,foam,guide,velocity,d,bubbles?&air:nullptr,&s);
#ifndef ZENO_WATER_NO_WAKE
    // Combine coverage before masking submerged bubbles with all surface foam.
    #pragma unroll 1
    for(unsigned i=0;i<s.wakeCount;++i) {
        if((s.flow.hulls&(1u<<i)) && s.wakes[i].wake.speed==0.f)continue;
        addWake(s,s.wakes[i],x,z,wave,d,foam,guide,velocity,bubbles?&air:nullptr,s.flow.blend[i]);
    }
    if(s.flow.cells)addFlow(s,x,z,wave,d,foam,guide,bubbles?&air:nullptr,velocity);
#endif
    if(s.fall.impact) {
        const float h=plunge(s.fall,x,z,foam,&air);
        wave.height+=h;
        if(foam && h!=0.f) {
            const float e=.078f*s.fall.scale;
            wave.dx+=(plunge(s.fall,x+e,z)-h)/e;
            wave.dz+=(plunge(s.fall,x,z+e)-h)/e;
        }
    }
    if(bubbles)*bubbles=(foam?1.f-*foam:1.f)*air;
#if !defined(__CUDACC_RTC__) || defined(ZENO_WATER_ICE)
    const float gain=freezeWater(s,x,z,wave,d,foam,guide,bubbles,ice);
    if(velocity) {velocity->x*=gain;velocity->y*=gain;velocity->z*=gain;}
    return gain;
#else
    return 1.f;
#endif
}
// Rotate the tangent plane onto the sphere without changing azimuth at
// the authored origin. Use a stable equivalent on the lower hemisphere
// to avoid cancellation near the antipode.
__device__ __forceinline__ float3 planetFrame(float3 n,float3 v) {
    const float dot=n.x*v.x+n.z*v.z;
    const float h2=n.x*n.x+n.z*n.z;
    if(n.y<0.f && h2==0.f)return make_float3(v.x,-v.y,-v.z);
    const float r=v.y-(n.y<0.f?dot*(1.f-n.y)/h2:dot/(1.f+n.y));
    return make_float3(v.x+n.x*r,n.y*v.y-dot,v.z+n.z*r);
}
// Vertical probes and weather use the upper intersection in the authored
// XZ plane. Rendering supplies the full radial direction from the patch.
__device__ __forceinline__ float3 planetUpAt(const Surface& s,float x,float z) {
    const float u=(x-s.center[0])/s.ocean.radius,v=(z-s.center[2])/s.ocean.radius;
    return make_float3(u,sqrtf(fmaxf(0.f,1.f-u*u-v*v)),v);
}
__device__ __forceinline__ bool planetContains(const Surface& s,float x,float z) {
    const float u=x-s.center[0],v=z-s.center[2];
    return u*u+v*v<=s.ocean.radius*s.ocean.radius;
}
__device__ __forceinline__ float3 radial(const Surface& s,float3 local) {
    const float x=local.x-s.center[0],y=local.y-s.center[1]+s.ocean.radius,z=local.z-s.center[2];
    const float inv=rsqrtf(x*x+y*y+z*z);
    return make_float3(x*inv,y*inv,z*inv);
}
__device__ __forceinline__ float3 displaced(const Surface& s,float x,float z) {
    float fade=1.f;
    if(isOcean(s)) {
        // Both sides of a stitched edge use the same rest coordinates.
        const float distance=fmaxf(fabsf(x-s.ocean.x),fabsf(z-s.ocean.z));
        if(distance>=s.ocean.fadeEnd)return make_float3(x,s.center[1],z);
        const float t=fminf(1.f,2.f*(1.f-distance/s.ocean.fadeEnd));
        fade=t*t*(3.f-2.f*t);
    }
    Horizontal d{};
    auto wave=sample<true>(s,x,z,s.choppiness>0.f?&d:nullptr);
    addInteraction(s,x,z,wave,&d);
    return make_float3(x+d.x*fade,s.center[1]+wave.height*fade,z+d.z*fade);
}
__device__ __forceinline__ float3 surfacePoint(const Surface& s,float2 uv,float3 up) {
    auto point=displaced(s,uv.x,uv.y);
    if(s.ocean.radius>0.f) {
        const auto delta=planetFrame(up,make_float3(point.x-uv.x,point.y-s.center[1],point.z-uv.y));
        point=make_float3(uv.x+delta.x,s.center[1]+planetRise(s.ocean.radius,up)+delta.y,uv.y+delta.z);
    }
    return point;
}
__device__ __forceinline__ float2 domain(const Patch& p,unsigned int i,unsigned int j,bool ocean=false) {
    // A balanced neighbor is at most twice as coarse. Collapsing alternate
    // boundary samples gives both sides the exact same positions and heights.
    if((j==0 && (p.coarseEdges&1u)) || (j==GridSegments && (p.coarseEdges&4u)))i=((i+1)/2)*2;
    if((i==GridSegments && (p.coarseEdges&2u)) || (i==0 && (p.coarseEdges&8u)))j=((j+1)/2)*2;
    const float scale=ldexpf(1.f,-int(p.depth))/GridSegments;
    if(ocean) {
        const int midpoint=(GridSegments/2)<<p.depth;
        return make_float2(float(int(p.x*GridSegments+i)-midpoint)*scale,
                           float(midpoint-int(p.y*GridSegments+j))*scale);
    }
    return make_float2(float(p.x*GridSegments+i)*scale,float(p.y*GridSegments+j)*scale);
}
__device__ __forceinline__ float2 restPosition(const Surface& s,const Patch& p,unsigned int i,unsigned int j,float3* up=nullptr) {
    if(s.flipWinding){const auto swap=i;i=j;j=swap;}
    const auto uv=domain(p,i,j,isOcean(s));
    float x,z;
    if(s.shore.river.banks) {
        const auto point=riverPosition(s.shore.river,uv.x*s.shore.river.blocks,uv.y);
        x=point.x;z=point.z;
    } else if(s.ocean.radius>0.f) {
        const float3 n=planetDirection(2.f*uv.x,2.f*uv.y);
        if(up)*up=n;
        x=s.center[0]+n.x*s.ocean.radius;z=s.center[2]+n.z*s.ocean.radius;
    } else if(isOcean(s)) {
        x=s.ocean.x+uv.x*s.ocean.width;z=s.ocean.z+uv.y*s.ocean.width;
    } else {
        x=2.f*uv.x-1.f;z=1.f-2.f*uv.y;
        if(s.ellipse){const float a=x;x*=sqrtf(fmaxf(0.f,1.f-z*z*.5f));z*=sqrtf(fmaxf(0.f,1.f-a*a*.5f));}
        x=s.center[0]+x*s.size[0]*.5f;z=s.center[2]+z*s.size[1]*.5f;
    }
    return make_float2(x,z);
}
__device__ inline float3 platePoint(const Surface& s,const Patch& patch,unsigned v) {
    const auto& w=s.wakes[patch.x].wake;
    const auto& p=s.ice.breaks[patch.x].plates[patch.y];
    float x=0.f,z=0.f,y=0.f;
    if(p.radius>0.f) {
        if(v>=4*PlateSides)y=v==4*PlateSides?0.f:-p.draft;
        else {
            const unsigned ring=v/PlateSides;
            const unsigned i=s.flipWinding?PlateSides-1-v%PlateSides:v%PlateSides;
            const unsigned h=foamHash(p.seed,i);
            const auto point=p.outline[i];
            const float r=p.radius*hypotf(point.x,point.z);
            const float cut=float(h>>16)/65535.f;
            const float bevel=fminf(.21f*r,p.draft*(.06f+.24f*cut));
            const float inset=ring==0?bevel:ring==1?0.f:ring==2?.16f*bevel:1.28f*bevel;
            const float span=p.radius*(1.f-inset/fmaxf(1.e-8f,r));
            const float localX=point.x*span,localZ=point.z*span;
            x=p.c*localX-p.s*localZ;z=p.s*localX+p.c*localZ;
            y=ring==0?0.f:ring==1?-bevel*.68f:ring==2?-p.draft+.42f*bevel:-p.draft;
        }
    }
    const auto point=make_float3(w.x+p.x+x,s.center[1]+p.top+y+p.dx*x+p.dz*z,w.z+p.z+z);
    return s.transformed?transformPoint(s.objectToGeometry,point):point;
}
__device__ __forceinline__ float3 position(const Surface& s,const Patch& p,unsigned int i,unsigned int j) {
    if(s.fall.stations && !s.fall.impact) {
        if(s.flipWinding){const auto swap=i;i=j;j=swap;}
        const auto uv=domain(p,i,j);
        const auto point=fallTrailUV(uv.x)?fallTrailPoint(s.fall,uv.x,uv.y):fallPoint(s.fall,uv.x,uv.y);
        return s.transformed?transformPoint(s.objectToGeometry,point):point;
    }
    float3 up{};
    const auto uv=restPosition(s,p,i,j,&up);
    const auto point=surfacePoint(s,uv,up);
    return s.transformed?transformPoint(s.objectToGeometry,point):point;
}
}
