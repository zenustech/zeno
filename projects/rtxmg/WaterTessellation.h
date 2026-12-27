#pragma once
#include "WaterDevice.h"
#include <cooperative_groups.h>
#include <cfloat>

namespace zeno::water {
struct TessellationInput {
    float center[3],size[2],eye[3],projection,amplitude,edgePixels;
    float right[3],up[3],front[3],tanX,tanY;
    float oceanFadeEnd, choppiness, planetRadius;
    struct WakeRegion { float4 bounds; float3 variance; };
    unsigned wakeCount;
    WakeRegion wakes[zeno_water_device::MaxWakes+3]; // Rain, surf and persistent wake regions.
    float3 variance[zeno_water_device::MaxCascades]; // height, slope, curvature
    unsigned int ellipse,capacity,offset,hashOffset,hashSize;
    unsigned plates;
    float objectToWorld[12];
    unsigned int transformed;
    const float* instanceTransforms;
    unsigned int instanceCount;
    const zeno_water_device::Patch* lakeRoots;
    unsigned lakeCount;
    zeno_water_device::RiverGuide river;
    zeno_water_device::FallField fall;
    float riverAcross,riverAlong;
};
struct TessellationStats {
    unsigned int clusters,minDepth,maxDepth,limited;
    float effectivePixels;
    unsigned int cutChanged;
};
namespace tessellation {
using zeno_water_device::Patch;
using zeno_water_device::MaxDepth;
using zeno_water_device::OceanMaxDepth;
using Key=unsigned long long;
__device__ Key key(unsigned int x,unsigned int y,unsigned int depth) {
    return (Key(depth)<<56 | Key(x)<<28 | y)+1;
}
__device__ unsigned int hash(Key k,unsigned int mask) {
    k^=k>>33;k*=0xff51afd7ed558ccdULL;k^=k>>33;
    return unsigned(k)&mask;
}
__device__ unsigned int neighbor(Patch p,int direction,const Key* keys,const unsigned int* values,unsigned int mask,int minGap,bool planet,bool sheet) {
    constexpr int bits=zeno_water_device::PlanetMaxDepth;
    const int lattice=1<<bits,span=lattice>>p.depth,x=int(p.x)*span,y=int(p.y)*span;
    int qx=x+span/2,qy=y+span/2;
    if(direction==0)qy=y-1;else if(direction==1)qx=x+span;
    else if(direction==2)qy=y+span;else qx=x-1;
    const bool seam=qx<0 || qy<0 || qx>=lattice || qy>=lattice;
    if(seam) {
        // The folded waterfall joins the two U edges to themselves in
        // reverse V order. Balance both halves together to avoid T-junctions.
        if(!planet && !(sheet && (direction&1)))return ~0u;
        if(direction&1) {qx=direction==1?lattice-1:0;qy=lattice-1-qy;}
        else {qy=direction==2?lattice-1:0;qx=lattice-1-qx;}
    }
    // A coarser neighbor must have this edge on its own grid. An odd
    // boundary, for example, cannot meet a coarser patch at any level.
    const unsigned boundary=(direction&1)?p.x+(direction==1):p.y+(direction==2);
    const int last=seam?0:int(p.depth)-(__ffs(int(boundary))-1);
    for(int depth=int(p.depth)-minGap;depth>=last;--depth) {
        const auto k=key(unsigned(qx)>>(bits-depth),unsigned(qy)>>(bits-depth),unsigned(depth));
        auto slot=hash(k,mask);
        while(keys[slot] && keys[slot]!=k)slot=(slot+1)&mask;
        if(keys[slot]==k)return values[slot];
    }
    return ~0u;
}
__device__ float2 ellipseBounds(float lo,float hi,float a,float b) {
    const float closest=a<=0 && b>=0?0.f:fminf(fabsf(a),fabsf(b)),farthest=fmaxf(fabsf(a),fabsf(b));
    const float narrow=sqrtf(fmaxf(0.f,1.f-farthest*farthest*.5f)),large=sqrtf(fmaxf(0.f,1.f-closest*closest*.5f));
    return make_float2(lo*(lo<0?large:narrow),hi*(hi>0?large:narrow));
}
// Limit ocean refinement by the projected interpolation error as well as
// projected edge length. Spectral moments are independent of wave phase, so
// animation alone never changes the cut. For a square of side h, the maximum
// barycentric second moment is h^2/2. Taylor's remainder contributes another
// factor of 1/2. Limit each band's error by its own slope and height before
// summing variances. Tiny ripples must not force swell-sized displacements.
__host__ __device__ inline float oceanRate(const TessellationInput& s,float step,float distance,bool visible,
                           float horizontalScale=1.f,float verticalScale=1.f,
                           float4 patch={-FLT_MAX,-FLT_MAX,FLT_MAX,FLT_MAX}) {
    float error2=0;
    const float h2=step*step;
    #pragma unroll
    for(unsigned band=0;band<zeno_water_device::MaxCascades;++band) {
        const auto v=s.variance[band];
        error2+=fminf(4.f*v.x,h2*fminf(.5f*v.y,.0625f*h2*v.z));
    }
    // The host capacity estimate includes every source. During subdivision
    // each patch only pays for frequencies from wakes passing through it.
    for(unsigned i=0;i<s.wakeCount;++i) {
        const auto b=s.wakes[i].bounds;
        if(patch.x>b.z || patch.z<b.x || patch.y>b.w || patch.w<b.y)continue;
        const auto v=s.wakes[i].variance;
        error2+=fminf(4.f*v.x,h2*fminf(.5f*v.y,.0625f*h2*v.z));
    }
    const float magnification=1.f+s.tanX*s.tanX+s.tanY*s.tanY;
    // Horizontal displacement has the same total power as height.
    const float lateral=s.choppiness*horizontalScale;
    const float scale=lateral>0.f?sqrtf(verticalScale*verticalScale+lateral*lateral):verticalScale;
    const float rate=fminf(step*horizontalScale,8.f*sqrtf(error2)*scale);
    // Even subpixel waves need accurate hit distances for their normals.
    // A triangle spanning the horizon can dwarf the ray that hits it and
    // quantize the sampled phase into rings. Keep the grid step within the
    // distance to the patch, relaxing this bound on a cluster budget retry.
    const float precision=s.amplitude>0.f?s.edgePixels*step*horizontalScale:0.f;
    return fmaxf(rate*s.projection*magnification/(visible?1.f:8.f),precision)/fmaxf(.01f,distance);
}
// Bound allocation only when even the closest visible patch of width
// fadeEnd cannot split. oceanRate is monotone in step and inverse distance.
// For wider patches, projected() rejects all but the four touching the
// domain center. Splitting all four at each depth already satisfies 2:1
// balance, so stitching any subset cannot exceed this complete tree.
inline unsigned clusterCapacity(const TessellationInput& s) {
    if(s.planetRadius>0.f || !(s.oceanFadeEnd>0.f))return s.capacity;
    if(s.amplitude==0.f)return 1;
    if(s.transformed || s.instanceCount)return s.capacity;
    const float gap=fabsf(s.eye[1]-s.center[1])-8.f*s.amplitude;
    // Leave a margin for host/device rounding near the split threshold.
    if(gap>.01f && oceanRate(s,s.oceanFadeEnd/zeno_water_device::GridSegments,gap,true)<.99f*s.edgePixels) {
        constexpr unsigned limit=4+12*(zeno_water_device::OceanMaxDepth-1);
        return s.capacity<limit?s.capacity:limit;
    }
    return s.capacity;
}
__device__ float projectedIdentity(const TessellationInput& s,Patch p) {
    const float span=ldexpf(1.f,-int(p.depth));
    float2 x=make_float2(2.f*p.x*span-1.f,2.f*(p.x+1)*span-1.f);
    float2 z=make_float2(1.f-2.f*(p.y+1)*span,1.f-2.f*p.y*span);
    if(s.ellipse){const auto a=ellipseBounds(x.x,x.y,z.x,z.y);z=ellipseBounds(z.x,z.y,x.x,x.y);x=a;}
    x=make_float2(s.center[0]+x.x*s.size[0]*.5f,s.center[0]+x.y*s.size[0]*.5f);
    z=make_float2(s.center[2]+z.x*s.size[1]*.5f,s.center[2]+z.y*s.size[1]*.5f);
    // Expand visibility only. Padding camera distance would treat every
    // patch inside the displacement radius as touching the eye.
    const float pad=6.f*s.amplitude*s.choppiness;
    const float dx=fmaxf(0.f,fmaxf(x.x-s.eye[0],s.eye[0]-x.y));
    const float dz=fmaxf(0.f,fmaxf(z.x-s.eye[2],s.eye[2]-z.y));
    const float dy=fmaxf(0.f,fabsf(s.eye[1]-s.center[1])-8.f*s.amplitude);
    const float distance=fmaxf(.01f,sqrtf(dx*dx+dy*dy+dz*dz));
    bool visible=true;
    if(s.tanX>0 && s.tanY>0) {
        const float3 center=make_float3((x.x+x.y)*.5f-s.eye[0],s.center[1]-s.eye[1],(z.x+z.y)*.5f-s.eye[2]);
        const float3 extent=make_float3((x.y-x.x)*.5f+pad,8.f*s.amplitude,(z.y-z.x)*.5f+pad);
        for(unsigned int plane=0;plane<5;++plane) {
            float n[3];
            for(unsigned int axis=0;axis<3;++axis) {
                n[axis]=s.front[axis];
                if(plane<2)n[axis]=n[axis]*s.tanX+s.right[axis]*(plane==0?1.f:-1.f);
                else if(plane<4)n[axis]=n[axis]*s.tanY+s.up[axis]*(plane==2?1.f:-1.f);
            }
            const float upper=n[0]*center.x+n[1]*center.y+n[2]*center.z+
                fabsf(n[0])*extent.x+fabsf(n[1])*extent.y+fabsf(n[2])*extent.z;
            if(upper<0){visible=false;break;}
        }
    }
    if(s.oceanFadeEnd>0.f)
        return oceanRate(s,s.size[0]*span/zeno_water_device::GridSegments,distance,visible,1.f,1.f,make_float4(x.x,z.x,x.y,z.y));
    if(visible && s.tanX>0 && s.tanY>0) {
        const float stepX=(x.y-x.x)/zeno_water_device::GridSegments,stepZ=(z.y-z.x)/zeno_water_device::GridSegments;
        float rate=0;
        for(unsigned int corner=0;corner<8;++corner) {
            const float p[3]{(corner&1?x.y:x.x)-s.eye[0],s.center[1]+(corner&4?8.f:-8.f)*s.amplitude-s.eye[1],(corner&2?z.y:z.x)-s.eye[2]};
            float depth=0,right=0,up=0;
            for(unsigned int axis=0;axis<3;++axis){depth+=p[axis]*s.front[axis];right+=p[axis]*s.right[axis];up+=p[axis]*s.up[axis];}
            depth=fmaxf(depth,.01f);
            for(unsigned int axis=0;axis<3;axis+=2) {
                const float dr=s.right[axis]*depth-right*s.front[axis],du=s.up[axis]*depth-up*s.front[axis];
                rate=fmaxf(rate,s.projection*(axis==0?stepX:stepZ)*sqrtf(dr*dr+du*du)/(depth*depth));
            }
        }
        return 1.25f*rate;
    }
    // Complete coverage also retains water for reflection and refraction rays.
    return 1.5f*fmaxf(s.size[0],s.size[1])*span*s.projection/(distance*zeno_water_device::GridSegments*(visible?1.f:16.f));
}
__device__ float projectedWorld(const TessellationInput& s,Patch p,const float* objectToWorld) {
    const float span=ldexpf(1.f,-int(p.depth));
    float2 x=make_float2(2.f*p.x*span-1.f,2.f*(p.x+1)*span-1.f);
    float2 z=make_float2(1.f-2.f*(p.y+1)*span,1.f-2.f*p.y*span);
    if(s.ellipse){const auto a=ellipseBounds(x.x,x.y,z.x,z.y);z=ellipseBounds(z.x,z.y,x.x,x.y);x=a;}
    x=make_float2(s.center[0]+x.x*s.size[0]*.5f,s.center[0]+x.y*s.size[0]*.5f);
    z=make_float2(s.center[2]+z.x*s.size[1]*.5f,s.center[2]+z.y*s.size[1]*.5f);
    // Expand visibility only. Padding camera distance would treat every
    // patch inside the displacement radius as touching the eye.
    const float pad=6.f*s.amplitude*s.choppiness;
    const float localCenter[3]{(x.x+x.y)*.5f,s.center[1],(z.x+z.y)*.5f};
    const float localExtent[3]{(x.y-x.x)*.5f,8.f*s.amplitude,(z.y-z.x)*.5f};
    float center[3],extent[3],distance2=0;
    for(unsigned r=0;r<3;++r) {
        center[r]=objectToWorld[r*4+3]-s.eye[r];extent[r]=0;
        for(unsigned c=0;c<3;++c){center[r]+=objectToWorld[r*4+c]*localCenter[c];extent[r]+=fabsf(objectToWorld[r*4+c])*localExtent[c];}
        const float d=fmaxf(0.f,fabsf(center[r])-extent[r]);distance2+=d*d;
        extent[r]+=pad*(fabsf(objectToWorld[4*r])+fabsf(objectToWorld[4*r+2]));
    }
    bool visible=true;
    if(s.tanX>0 && s.tanY>0)for(unsigned plane=0;plane<5;++plane) {
        float upper=0;
        for(unsigned a=0;a<3;++a) {
            float n=s.front[a];
            if(plane<2)n=n*s.tanX+s.right[a]*(plane==0?1.f:-1.f);
            else if(plane<4)n=n*s.tanY+s.up[a]*(plane==2?1.f:-1.f);
            upper+=n*center[a]+fabsf(n)*extent[a];
        }
        if(upper<0){visible=false;break;}
    }
    if(s.oceanFadeEnd>0.f) {
        float lengths[3]{};
        for(int axis=0;axis<3;++axis)for(int row=0;row<3;++row) {
            const float a=objectToWorld[row*4+axis];lengths[axis]+=a*a;
        }
        return oceanRate(s,s.size[0]*span/zeno_water_device::GridSegments,sqrtf(distance2),visible,
                         sqrtf(fmaxf(lengths[0],lengths[2])),sqrtf(lengths[1]),make_float4(x.x,z.x,x.y,z.y));
    }
    const float step[2]{(x.y-x.x)/zeno_water_device::GridSegments,(z.y-z.x)/zeno_water_device::GridSegments};
    if(visible && s.tanX>0 && s.tanY>0) {
        float rate=0;
        for(unsigned corner=0;corner<8;++corner) {
            const float local[3]{corner&1?x.y:x.x,s.center[1]+(corner&4?8.f:-8.f)*s.amplitude,corner&2?z.y:z.x};
            float q[3],depth=0,right=0,up=0;
            for(unsigned r=0;r<3;++r) {
                q[r]=objectToWorld[r*4+3]-s.eye[r];for(unsigned c=0;c<3;++c)q[r]+=objectToWorld[r*4+c]*local[c];
                depth+=q[r]*s.front[r];right+=q[r]*s.right[r];up+=q[r]*s.up[r];
            }
            depth=fmaxf(depth,.01f);
            for(unsigned axis=0;axis<2;++axis) {
                float df=0,dr=0,du=0;
                for(unsigned r=0;r<3;++r) {
                    const auto d=objectToWorld[r*4+axis*2]*step[axis];
                    df+=d*s.front[r];dr+=d*s.right[r];du+=d*s.up[r];
                }
                dr=dr*depth-right*df;du=du*depth-up*df;
                rate=fmaxf(rate,s.projection*sqrtf(dr*dr+du*du)/(depth*depth));
            }
        }
        return 1.25f*rate;
    }
    float longest=0;
    for(unsigned axis=0;axis<2;++axis) {
        float length2=0;for(unsigned r=0;r<3;++r){const auto d=objectToWorld[r*4+axis*2]*s.size[axis];length2+=d*d;}
        longest=fmaxf(longest,sqrtf(length2));
    }
    return 1.5f*longest*span*s.projection/(fmaxf(.01f,sqrtf(distance2))*zeno_water_device::GridSegments*(visible?1.f:16.f));
}
// Water patches on a fixed sphere share the regular selector and stitching.
// Stop refining the hidden hemisphere, but keep its coarse shell closed for
// secondary rays. Local FFT detail and the planetary silhouette have separate
// error bounds, so even perfectly still water has a round horizon.
__device__ float planetRate(const TessellationInput& s,Patch p,const float* world) {
    // Even a single grid covers all eight faces. Avoid retrying a mandatory
    // split that cannot fit in a deliberately tiny cluster budget.
    if(p.depth<2)return s.capacity>=(4u<<(2*p.depth))?FLT_MAX:0.f;
    const float span=ldexpf(2.f,-int(p.depth));
    const int mid=1<<(p.depth-1);
    const float u=(float(int(p.x)-mid)+.5f)*span,v=(float(mid-int(p.y))-.5f)*span;
    float stretch;
    const auto n=zeno_water_device::planetDirection(u,v,&stretch);
    const float R=s.planetRadius;
    const float position[3]={s.center[0]+R*n.x,s.center[1]+zeno_water_device::planetRise(R,n),s.center[2]+R*n.z};
    // The octahedral face has maximum singular value sqrt(3). The full
    // diagonal bounds the chord even at a fold after normalization.
    const float width=R*span*stretch;
    const float support=fminf(2.f*R,1.25f*width);
    float eye[3],scale=1.f;
    if(world) {
        float sum=0.f;
        for(int i=0;i<3;++i) {
            eye[i]=s.eye[i]-world[4*i+3];
            for(int j=0;j<3;++j) {
                const float a=world[4*i+j];
                eye[i]-=a*position[j];sum+=a*a;
            }
        }
        scale=sqrtf(sum);
    } else {
        for(int i=0;i<3;++i)eye[i]=s.eye[i]-position[i];
    }
    const float range=sqrtf(eye[0]*eye[0]+eye[1]*eye[1]+eye[2]*eye[2]);
    const float pad=8.f*s.amplitude*(1.f+s.choppiness);
    const float bound=(support+pad)*scale;
    float distance=fmaxf(.01f,range-support*scale);
    if(!world) {
        const float facing=n.x*eye[0]+n.y*eye[1]+n.z*eye[2];
        const float margin=(range+.5f*support)*support/R+pad;
        // Rationalize |eye - sphere center| - R near sea level. The
        // nearest point on the sphere bounds distance even when the eye
        // falls inside a coarse tile's bounding sphere.
        const float x=s.eye[0]-s.center[0],y=s.eye[1]-s.center[1],z=s.eye[2]-s.center[2];
        const float d2=x*x+y*(2.f*R+y)+z*z;
        if(facing < -margin && d2>0.f)return 0.f;
        distance=fmaxf(distance,fabsf(d2)/(R+sqrtf(fmaxf(0.f,R*R+d2))));
    }
    bool visible=true;
    if(s.tanX>0.f && s.tanY>0.f) {
        const auto axis=[&](const float* a){return -(a[0]*eye[0]+a[1]*eye[1]+a[2]*eye[2]);};
        const float depth=axis(s.front);
        visible=depth>=-bound &&
            fabsf(axis(s.right))<=s.tanX*depth+bound*sqrtf(1.f+s.tanX*s.tanX) &&
            fabsf(axis(s.up))<=s.tanY*depth+bound*sqrtf(1.f+s.tanY*s.tanY);
    }
    const float step=width/zeno_water_device::GridSegments;
    const float curvature=step*step/R*scale*s.projection*(1.f+s.tanX*s.tanX+s.tanY*s.tanY)/
                          (distance*(visible?1.f:8.f));
    const float4 box=make_float4(position[0]-support,position[2]-support,position[0]+support,position[2]+support);
    return fmaxf(curvature,oceanRate(s,step,distance,visible,scale,scale,box));
}
// Each root spans the channel width and one reach downstream. Bound a
// curved patch by the maximum cross-section and bank derivatives.
__device__ float riverRate(const TessellationInput& s,Patch p,const float* world) {
    const float span=ldexpf(1.f,-int(p.depth));
    const float u=(float(p.x)+.5f)*span,v=(float(p.y)+.5f)*span;
    auto q=s.fall.stations?zeno_water_device::fallPoint(s.fall,u,v,false)
                          :zeno_water_device::riverPosition(s.river,u*s.river.blocks,v);
    if(!s.fall.stations)q.y+=s.center[1];
    float scale=1.f;
    if(world) {
        auto axis=[&](int i){return world[i]*q.x+world[i+1]*q.y+world[i+2]*q.z+world[i+3];};
        q=make_float3(axis(0),axis(4),axis(8));
        float norm=0.f;
        for(int i=0;i<12;i+=4)norm+=world[i]*world[i]+world[i+1]*world[i+1]+world[i+2]*world[i+2];
        scale=sqrtf(norm);
    }
    const float x=q.x-s.eye[0],y=q.y-s.eye[1],z=q.z-s.eye[2];
    float along=s.riverAlong,across=s.riverAcross;
    if(s.fall.stations) {
        // Use the fastest point in this patch. Shallow approach water needs
        // far fewer rows than the accelerating lower half of the curtain.
        const auto& f=s.fall;
        const float h=fabsf(v-.5f);
        const float age=zeno_water_device::fallAge(f,.5f-fmaxf(0.f,h-.5f*span));
        const float vy=9.81f*fmaxf(0.f,age);
        along=fminf(along,2.f*f.travel*sqrtf(f.speed*f.speed+vy*vy));
        const float reach=zeno_water_device::fallReach(f);
        if(f.approach>reach) {
            const float end=fmaxf(0.f,.5f-h-.5f*span);
            const float t=fmaxf(0.f,1.f-2.f*f.travel*end*f.speed/(64.f*f.scale));
            along=fmaxf(along,2.f*f.travel*f.speed*(1.f+2.f*(f.approach-reach)*t/(64.f*f.scale)));
            across+=fabsf(f.inletTurn)*fmaxf(0.f,-zeno_water_device::fallAge(f,end)*f.speed);
        }
    }
    const float support=.5f*(across+along)*span*scale;
    const float pad=8.f*s.amplitude*(1.f+s.choppiness)*scale;
    const float distance=fmaxf(.01f,sqrtf(x*x+y*y+z*z)-support);
    auto dot=[&](const float* v){return x*v[0]+y*v[1]+z*v[2];};
    const float d=dot(s.front),r=support+pad;
    const bool visible=s.tanX<=0.f || s.tanY<=0.f || (d>=-r &&
        fabsf(dot(s.right))<=s.tanX*d+r*sqrtf(1.f+s.tanX*s.tanX) &&
        fabsf(dot(s.up))<=s.tanY*d+r*sqrtf(1.f+s.tanY*s.tanY));
    const float edge=fmaxf(across,along)*span*scale/zeno_water_device::GridSegments;
    return edge*s.projection/(distance*(visible?1.f:16.f));
}
__device__ float projected(const TessellationInput& s,Patch p) {
    if(s.river.banks || s.fall.stations) {
        if(!s.instanceCount)return riverRate(s,p,s.transformed?s.objectToWorld:nullptr);
        float rate=0.f;
        for(unsigned i=0;i<s.instanceCount;++i)
            rate=fmaxf(rate,riverRate(s,p,s.instanceTransforms+i*12));
        return rate;
    }
    if(s.planetRadius>0.f) {
        if(!s.instanceCount)return planetRate(s,p,s.transformed?s.objectToWorld:nullptr);
        float error=0.f;
        for(unsigned i=0;i<s.instanceCount;++i)
            error=fmaxf(error,planetRate(s,p,s.instanceTransforms+i*12));
        return error;
    }
    if(s.oceanFadeEnd>0.f) {
        const int half=1<<p.depth;
        const float width=ldexpf(s.size[0],-int(p.depth));
        const int ix=abs(int(2*p.x+1)-half)-1,iz=abs(int(2*p.y+1)-half)-1;
        const float distance=.5f*width*max(ix,iz);
        // Flat horizon tiles need only enough splits to meet the adjoining
        // displaced grid. The same 2:1 balancing pass stitches both regions.
        if(distance>=s.oceanFadeEnd)return 0.f;
    }
    if(!s.instanceCount)return s.transformed?projectedWorld(s,p,s.objectToWorld):projectedIdentity(s,p);
    float error=0;
    for(unsigned i=0;i<s.instanceCount;++i)
        error=fmaxf(error,projectedWorld(s,p,s.instanceTransforms+i*12));
    return error;
}

// One queue per surface. Small cuts fit in one block; a large ocean can
// distribute exactly the same refinement and balancing passes over an
// entire cooperative grid. Only the queue end and depth range are shared.
struct Counters {
    unsigned end, minDepth, maxDepth;
};

__device__ inline void subdivide(Patch* patches,unsigned i,Patch p,unsigned capacity,Counters& state) {
    // Replace the parent in place. New siblings are beyond the current pass's
    // read range, even when several warps append at the same time.
    const unsigned lanes=__activemask(),leader=__ffs(lanes)-1;
    const unsigned lane=threadIdx.x&31;
    unsigned first=0;
    if(lane==leader)first=atomicAdd(&state.end,3u*__popc(lanes));
    first=__shfl_sync(lanes,first,leader)+3u*__popc(lanes&((1u<<lane)-1));
    if(first+3>capacity)return;
    patches[i]={2*p.x,2*p.y,p.depth+1,0,p.surface};
    for(unsigned k=1;k<4;++k)patches[first+k-1]={2*p.x+(k&1),2*p.y+(k>>1),p.depth+1,0,p.surface};
}

template<class Group>
__device__ void selectSurface(Group group,unsigned surface,const TessellationInput& s,Patch* cut,
                              Key* hashKeys,unsigned* hashValues,unsigned* split,
                              TessellationStats* statistics,Counters& state) {
    const unsigned rank=group.thread_rank(),stride=group.size();
    auto* a=cut+s.offset;
    auto* keys=hashKeys+s.hashOffset;
    auto* values=hashValues+s.hashOffset;
    split+=s.offset;
    const auto mask=s.hashSize-1;
    float pixels=s.edgePixels;
    const bool planet=s.planetRadius>0.f;
    const unsigned trails=zeno_water_device::fallTrailCount(s.fall,s.capacity)*zeno_water_device::FallTrailPatches;
    const unsigned budget=s.capacity-trails-s.plates;
    const unsigned depthLimit=planet?zeno_water_device::PlanetMaxDepth:s.oceanFadeEnd>0.f?OceanMaxDepth:MaxDepth;
    for(unsigned retry=0;retry<64;++retry,pixels*=1.5f) {
        if(retry)group.sync();
        unsigned count=s.lakeCount?s.lakeCount:1;
        if(!rank)state={count,depthLimit,0};
        for(unsigned i=rank;i<count;i+=stride) {
            auto root=s.lakeCount?s.lakeRoots[i]:Patch{};
            root.surface=surface;a[i]=root;
        }
        for(unsigned level=0;level<depthLimit;++level) {
            group.sync();
            for(unsigned i=rank;i<count;i+=stride) {
                const auto p=a[i];
                // Accepted leaves are final until balancing or a budget retry.
                if(p.coarseEdges)continue;
                if(p.depth<depthLimit && !(s.lakeCount && retry==63) && projected(s,p)>pixels)
                    subdivide(a,i,p,budget,state);
                else a[i].coarseEdges=1;
            }
            group.sync();
            const unsigned next=state.end;
            if(next==count)break;
            count=next;
            if(count>budget)break;
        }
        if(count>budget)continue;
        bool balanced=false;
        for(unsigned pass=0;pass<=depthLimit;++pass) {
            for(unsigned i=rank;i<s.hashSize;i+=stride)keys[i]=0;
            for(unsigned i=rank;i<count;i+=stride)split[i]=0;
            group.sync();
            for(unsigned i=rank;i<count;i+=stride) {
                const auto p=a[i];const auto k=key(p.x,p.y,p.depth);auto slot=hash(k,mask);
                while(atomicCAS(keys+slot,Key(0),k)!=0)slot=(slot+1)&mask;
                values[slot]=i;
            }
            group.sync();
            for(unsigned i=rank;i<count;i+=stride)for(int edge=0;edge<4;++edge) {
                const auto n=neighbor(a[i],edge,keys,values,mask,2,planet,s.fall.stations!=nullptr);
                if(n!=~0u)atomicExch(split+n,1u);
            }
            group.sync();
            for(unsigned i=rank;i<count;i+=stride)
                if(split[i])subdivide(a,i,a[i],budget,state);
            group.sync();
            const unsigned next=state.end;
            if(next==count){balanced=true;break;}
            count=next;
            if(count>budget)break;
        }
        if(!balanced)continue;
        unsigned lo=depthLimit,hi=0;
        for(unsigned i=rank;i<count;i+=stride) {
            auto p=a[i];unsigned edges=0;
            for(int edge=0;edge<4;++edge)
                if(neighbor(p,edge,keys,values,mask,1,planet,s.fall.stations!=nullptr)!=~0u)edges|=1u<<edge;
            a[i].coarseEdges=edges;
            lo=min(lo,p.depth);hi=max(hi,p.depth);
        }
        if(rank<count){atomicMin(&state.minDepth,lo);atomicMax(&state.maxDepth,hi);}
        group.sync();
        // Deterministic extra patches share the same CLAS allocation and
        // material. They are disconnected from the balanced surface grid.
        for(unsigned i=rank;i<trails;i+=stride) {
            constexpr unsigned tube=zeno_water_device::FallTubePatches;
            constexpr unsigned per=zeno_water_device::FallTrailPatches;
            const unsigned row=i%per;
            a[count+i]={2+2*(i/per),row<tube?row:tube+1+2*(row-tube),0,0,surface};
        }
        for(unsigned i=rank;i<s.plates;i+=stride) {
            constexpr unsigned per=2*zeno_water_device::IceRows;
            a[count+trails+i]={i/per,i%per,0,zeno_water_device::PlatePatch,surface};
        }
        if(!rank)statistics[surface]={count+trails+s.plates,state.minDepth,state.maxDepth,retry!=0,pixels};
        return;
    }
    // A lake always fits the final retry using its pre-balanced starting cut.
    if(!rank){a[0]={0,0,0,0,surface};statistics[surface]={1,0,0,1,pixels};}
}
__global__ void select(const TessellationInput* inputs,Patch* cut,Key* hashKeys,unsigned* hashValues,
                       unsigned* split,TessellationStats* statistics) {
    __shared__ Counters state;
    selectSurface(cooperative_groups::this_thread_block(),blockIdx.x,inputs[blockIdx.x],
                  cut,hashKeys,hashValues,split,statistics,state);
}
__global__ void selectOcean(const TessellationInput* inputs,Patch* cut,Key* hashKeys,unsigned* hashValues,
                            unsigned* split,TessellationStats* statistics,Counters* state) {
    selectSurface(cooperative_groups::this_grid(),0,inputs[0],cut,hashKeys,hashValues,split,statistics,*state);
}
// The selector's hash table indexes the final cut before compaction. Compare
// exact keys and stitched-edge masks without depending on atomic emission order.
__global__ void compare(const TessellationInput* inputs,const TessellationStats* stats,
                        const Patch* cut,const Key* hashKeys,const unsigned int* hashValues,
                        const Patch* previous,unsigned int previousCount,TessellationStats* total) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(previousCount!=total->clusters){if(!i)total->cutChanged=1;return;}
    if(i>=previousCount)return;
    const auto p=previous[i];const auto& s=inputs[p.surface];
    // Equal settings guarantee the same trailing grids. Only the main
    // adaptive patches are present in the selector's hash table.
    if(s.fall.stations && !p.depth && p.x>=2)return;
    if(p.coarseEdges==zeno_water_device::PlatePatch)return;
    const auto* keys=hashKeys+s.hashOffset;const auto* values=hashValues+s.hashOffset;
    const auto k=key(p.x,p.y,p.depth);const auto mask=s.hashSize-1;
    // The extreme-budget fallback can emit a root without a hash table.
    const Patch* current=nullptr;
    if(stats[p.surface].clusters==1)current=cut+s.offset;
    else {
        auto slot=hash(k,mask);
        while(keys[slot] && keys[slot]!=k)slot=(slot+1)&mask;
        if(keys[slot]==k)current=cut+s.offset+values[slot];
    }
    if(!current || current->x!=p.x || current->y!=p.y || current->depth!=p.depth ||
       current->surface!=p.surface || current->coarseEdges!=p.coarseEdges)
        atomicExch(&total->cutChanged,1u);
}
__global__ void compact(const TessellationInput* inputs,unsigned int surfaces,const TessellationStats* stats,
                        const Patch* cut,Patch* output,TessellationStats* total) {
    const auto surface=blockIdx.x;unsigned int prefix=0;
    for(unsigned int i=0;i<surface;++i)prefix+=stats[i].clusters;
    for(unsigned int i=threadIdx.x;i<stats[surface].clusters;i+=blockDim.x)output[prefix+i]=cut[inputs[surface].offset+i];
    if(!surface && !threadIdx.x) {
        TessellationStats sum{0,zeno_water_device::PlanetMaxDepth,0,0,0};
        for(unsigned int i=0;i<surfaces;++i){const auto s=stats[i];sum.clusters+=s.clusters;sum.minDepth=min(sum.minDepth,s.minDepth);
            sum.maxDepth=max(sum.maxDepth,s.maxDepth);sum.limited|=s.limited;sum.effectivePixels=fmaxf(sum.effectivePixels,s.effectivePixels);}
        *total=sum;
    }
}
} // namespace tessellation
} // namespace zeno::water
