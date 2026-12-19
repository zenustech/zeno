#pragma once
#include "WaterDevice.h"

namespace zeno_water_device {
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
    for(int j=0;j<4;++j)for(int i=0;i<4;++i) {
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
    if(lateral)lateral->zx=lateral->xz;
    return out;
}
// Average Gaussian pixel power over an exponential distribution of k^2
// with the band's slope-weighted mean. This retains the longer waves in
// a wide band. Transfer the missing power (1-w^2) to the specular lobe.
// Geometry and foam still use the full displacement and compression fields.
struct SlopeFilter {
    float pixelVariance,dx,dz,variance;
    Horizontal horizontal;
    __device__ __forceinline__ void add(Sample a,float2 moments,Horizontal* d,float gain) {
        const float w=rsqrtf(1.f+pixelVariance*moments.y);
        if(d)horizontal.add(*d,w*gain);
        dx+=w*a.dx;dz+=w*a.dz;variance+=fmaxf(0.f,1.f-w*w)*moments.x;
    }
};
template<bool PositionOnly=false>
__device__ __forceinline__ Sample sampleWaves(const Surface& s,float u,float v,SlopeFilter* guide=nullptr,
                                                Horizontal* lateral=nullptr) {
    if(!s.field || s.amplitude==0.f)return {0,0,0};
    if(s.ocean.width>0.f || s.cascades>1){u-=floorf(u);v-=floorf(v);}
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
template<bool PositionOnly=false>
__device__ __forceinline__ Sample sample(const Surface& s,float x,float z,Horizontal* lateral=nullptr,float* shore=nullptr) {
    Sample out=sampleWaves<PositionOnly>(s,(x-s.center[0])/s.period,(z-s.center[2])/s.period,nullptr,lateral);
    if(s.ocean.width==0.f && (s.boundaryWidth>0.f || lateral)) {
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
__device__ __forceinline__ float foamMask(const Surface& s,const Horizontal& d,float2 phase,float shore) {
    const float J=(1.f+d.xx)*(1.f+d.zz)-d.xz*d.zx;
    const float crest=breaking(1.f-J,s.foamThreshold);
    if(s.foamLifetime<=0.f || crest>=1.f)return shore*crest;
    // Sample in rest space so foam follows the same displaced water as the
    // material UVs. Exponentially fading weights leave the current crest sharp.
    const auto h=foamHistory(s,phase);
    const float trail=.40f*breaking(s.choppiness*h.x,s.foamThreshold)
                     +.24f*breaking(s.choppiness*h.y,s.foamThreshold)
                     +.14f*breaking(s.choppiness*h.z,s.foamThreshold)
                     +.08f*breaking(s.choppiness*h.w,s.foamThreshold);
    return shore*(crest+(1.f-crest)*trail);
}
// Value noise with optional analytic derivatives for propeller turbulence.
__device__ __forceinline__ float foamNoise(float x,float z,float2* gradient=nullptr) {
    const int i=int(floorf(x)),j=int(floorf(z));
    const float a=x-floorf(x),b=z-floorf(z);
    const float u=a*a*(3.f-2.f*a),v=b*b*(3.f-2.f*b);
    float sum=0.f,dx=0.f,dz=0.f;
    #pragma unroll
    for(int k=0;k<4;++k) {
        unsigned h=(unsigned(i)+(k&1))*0x7feb352du+(unsigned(j)+(k>>1))*0x846ca68bu;
        h^=h>>16;h*=0x9e3779b1u;h^=h>>16;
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
                                            float4 wave,const Horizontal* d) {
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
    const float breaking=crest*wakeRamp(3.f*compression+.8f*air);
    if(film>0.f || breaking>0.f) {
        const float x=(w.x*w.fx+w.z*w.fz-a-(d?d->x*w.fx+d->z*w.fz:0.f))*inv;
        const float y=(b-(d?d->x*w.fz-d->z*w.fx:0.f))*inv;
        const float patch=foamNoise(15.f*x-7.f*y,13.f*y+9.f*x);
        const float pores=foamNoise(88.f*x+34.f*y,97.f*y-47.f*x);
        film+=.17f*breaking*wakeRamp(3.4f*patch-1.5f)*wakeRamp((w.length-a)*inv);
        film*=.29f+1.24f*wakeRamp(1.8f*pores+.8f*patch-.78f);
    }
    const float strength=wakeRamp(w.speed*rsqrtf(9.81f*w.width)*2.f)*wakeRamp(25.f*w.amplitude*inv);
    return make_float2(strength*fminf(1.f,film),strength*air);
}


// A stationary source emits circular ripples. Both wave models support
// random access and reverse playback.
__device__ __forceinline__ void addWake(const Surface& s,const WakeSource& source,float x,float z,
                    Sample& wave,const Horizontal* d,float* foam,SlopeFilter* guide,float3* velocity,float* bubbles) {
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
        if(w.propeller)propeller(w,a,b,h,rate);
        height=h.x;
        gx=-w.fx*h.y+w.fz*h.z;gz=-w.fz*h.y-w.fx*h.z;
        const auto white=foam && w.foam>0.f?shipFoam(grid,w,a,b,h,d):float2{};
        froth=white.x;air=white.y;
    } else {
        const float radius=sqrtf(X*X+Z*Z+.01f*w.width*w.width);
        if(radius>=w.length)return;
        const float t=1.f-radius/w.length;
        const float falloff=rsqrtf(1.f+radius/w.width);
        const float gain=w.amplitude*falloff*t*t;
        float sn,cs;sincosf(k*radius-w.phase,&sn,&cs);
        height=gain*cs;
        const float dr=-gain*k*sn-height*.5f/(w.width+radius)-2.f*w.amplitude*falloff*t*cs/w.length;
        gx=dr*X/radius;gz=dr*Z/radius;
        rate=gain*sn*w.phaseRate;
        froth=t*t*falloff*fmaxf(0.f,cs);
    }
    if(!s.ocean.width && s.boundaryWidth>0.f) {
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
    if(foam && froth>0.f && w.speed==0.f) {
        const float scale=2.f/w.width;
        const float x0=restX*scale,z0=restZ*scale;
        const float patch=foamNoise(3.f*x0,3.f*z0);
        const float grain=foamNoise(19.f*x0+7.f*z0,19.f*z0-7.f*x0);
        froth*=fminf(1.f,fmaxf(0.f,2.5f*(.42f*patch+.58f*grain-.28f)));
    }
    if(foam)*foam+=(1.f-*foam)*w.foam*froth;
    if(bubbles)*bubbles+=(1.f-*bubbles)*w.foam*air;
}
__device__ __forceinline__ void addShore(const ShoreField& grid,float x,float z,Sample& wave,
                                         float* foam,SlopeFilter* guide,float3* velocity,Horizontal* lateral=nullptr) {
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
    }
    if(foam) {
        float wash=(1-b)*((1-a)*l.z+a*r.z)+b*((1-a)*s.z+a*t.z);
        // Band-limit each octave by its spatial footprint and by how far
        // the pattern travels between samples. Leave the simulated foam
        // envelope intact, including when a wave deposits foam on sand.
        if(wash>0.f) {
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
            const float variance=(guide?guide->pixelVariance:0.f)+travel*travel;
            const float curl=foamNoise(4.5f*X-1.7f*Z,4.5f*Z+1.7f*X)-.5f;
            const float filaments=foamNoise(14.f*X+4.f*Z+1.05f*curl,14.f*Z-4.f*X-1.57f*curl)-.5f;
            const float pores=foamNoise(49.f*X-24.f*Z,49.f*Z+24.f*X)-.5f;
            const float detail=.66f*curl*rsqrtf(1.f+variance*278.f)
                              +.81f*filaments*rsqrtf(1.f+variance*3200.f)
                              +.67f*pores*rsqrtf(1.f+variance*35000.f);
            // Break up only the exposed fraction of each patch. Hard clipping
            // additive noise to zero used to punch clear-water holes straight
            // through fading foam. Bound the modulation below one and let the
            // simulated concentration determine when the last bubbles vanish.
            const float contrast=detail*rsqrtf(.0625f+1.25f*detail*detail);
            wash+=wash*(1.f-wash)*contrast;
        }
        *foam=wash+(1.f-wash)*gain*(*foam);
    }
    if(velocity)velocity->y=velocity->y*gain+(1-b)*((1-a)*l.w+a*r.w)+b*((1-a)*s.w+a*t.w);
}
__device__ __forceinline__ void addInteraction(const Surface& s,float x,float z,Sample& wave,
                    Horizontal* d,float* foam=nullptr,SlopeFilter* guide=nullptr,float3* velocity=nullptr,
                    float* bubbles=nullptr) {
    if(s.shore.cells)addShore(s.shore,x,z,wave,foam,guide,velocity,d);
#ifndef ZENO_WATER_NO_WAKE
    // Combine coverage before masking submerged bubbles with all surface foam.
    float air=0.f;
    #pragma unroll 1
    for(unsigned i=0;i<s.wakeCount;++i)
        addWake(s,s.wakes[i],x,z,wave,d,foam,guide,velocity,bubbles?&air:nullptr);
    if(bubbles)*bubbles=(foam?1.f-*foam:1.f)*air;
#endif
}
__device__ __forceinline__ float3 displaced(const Surface& s,float x,float z) {
    float fade=1.f;
    if(s.ocean.width>0.f) {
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
__device__ __forceinline__ float2 restPosition(const Surface& s,const Patch& p,unsigned int i,unsigned int j) {
    if(s.flipWinding){const auto swap=i;i=j;j=swap;}
    const auto uv=domain(p,i,j,s.ocean.width>0.f);
    float x,z;
    if(s.ocean.width>0.f) {
        x=s.ocean.x+uv.x*s.ocean.width;z=s.ocean.z+uv.y*s.ocean.width;
    } else {
        x=2.f*uv.x-1.f;z=1.f-2.f*uv.y;
        if(s.ellipse){const float a=x;x*=sqrtf(fmaxf(0.f,1.f-z*z*.5f));z*=sqrtf(fmaxf(0.f,1.f-a*a*.5f));}
        x=s.center[0]+x*s.size[0]*.5f;z=s.center[2]+z*s.size[1]*.5f;
    }
    return make_float2(x,z);
}
__device__ __forceinline__ float3 position(const Surface& s,const Patch& p,unsigned int i,unsigned int j) {
    const auto uv=restPosition(s,p,i,j);
    const auto point=displaced(s,uv.x,uv.y);
    return s.transformed?transformPoint(s.objectToGeometry,point):point;
}
}
