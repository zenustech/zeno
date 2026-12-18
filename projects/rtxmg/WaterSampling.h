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
    const auto wave=sample<true>(s,x,z,s.choppiness>0.f?&d:nullptr);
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
