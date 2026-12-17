#pragma once
#include "WaterDevice.h"

namespace zeno::water {
struct TessellationInput {
    float center[3],size[2],eye[3],projection,amplitude,edgePixels;
    float right[3],up[3],front[3],tanX,tanY;
    float oceanFadeEnd, choppiness;
    float3 variance[zeno_water_device::MaxCascades]; // height, slope, curvature
    unsigned int ellipse,capacity,offset,hashOffset,hashSize;
    float objectToWorld[12];
    unsigned int transformed;
    const float* instanceTransforms;
    unsigned int instanceCount;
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
__device__ unsigned int neighbor(Patch p,int direction,const Key* keys,const unsigned int* values,unsigned int mask) {
    const int lattice=1<<OceanMaxDepth,span=lattice>>p.depth,x=int(p.x)*span,y=int(p.y)*span;
    int qx=x+span/2,qy=y+span/2;
    if(direction==0)qy=y-1;else if(direction==1)qx=x+span;
    else if(direction==2)qy=y+span;else qx=x-1;
    if(qx<0 || qy<0 || qx>=lattice || qy>=lattice)return ~0u;
    // A coarser neighbor must have this edge on its own grid. An odd
    // boundary, for example, cannot meet a coarser patch at any level.
    const unsigned boundary=(direction&1)?p.x+(direction==1):p.y+(direction==2);
    const int last=int(p.depth)-(__ffs(int(boundary))-1);
    for(int depth=int(p.depth);depth>=last;--depth) {
        const auto k=key(unsigned(qx)>>(OceanMaxDepth-depth),unsigned(qy)>>(OceanMaxDepth-depth),unsigned(depth));
        auto slot=hash(k,mask);
        while(keys[slot] && keys[slot]!=k)slot=(slot+1)&mask;
        if(keys[slot]==k)return values[slot];
    }
    return ~0u;
}
__device__ float2 ellipseBounds(float lo,float hi,float a,float b) {
    const float closest=a<=0 && b>=0?0.f:fminf(fabsf(a),fabsf(b)),farthest=fmaxf(fabsf(a),fabsf(b));
    const float small=sqrtf(fmaxf(0.f,1.f-farthest*farthest*.5f)),large=sqrtf(fmaxf(0.f,1.f-closest*closest*.5f));
    return make_float2(lo*(lo<0?large:small),hi*(hi>0?large:small));
}
// Limit ocean refinement by the projected interpolation error as well as
// projected edge length. Spectral moments are independent of wave phase, so
// animation alone never changes the cut. For a square of side h, the maximum
// barycentric second moment is h^2/2. Taylor's remainder contributes another
// factor of 1/2. Limit each band's error by its own slope and height before
// summing variances. Tiny ripples must not force swell-sized displacements.
__host__ __device__ inline float oceanRate(const TessellationInput& s,float step,float distance,bool visible,
                           float horizontalScale=1.f,float verticalScale=1.f) {
    float error2=0;
    const float h2=step*step;
    #pragma unroll
    for(unsigned band=0;band<zeno_water_device::MaxCascades;++band) {
        const auto v=s.variance[band];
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
    if(!(s.oceanFadeEnd>0.f))return s.capacity;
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
        return oceanRate(s,s.size[0]*span/zeno_water_device::GridSegments,distance,visible);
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
__device__ float projectedWorld(const TessellationInput& s,Patch p) {
    if(!s.transformed)return projectedIdentity(s,p);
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
        center[r]=s.objectToWorld[r*4+3]-s.eye[r];extent[r]=0;
        for(unsigned c=0;c<3;++c){center[r]+=s.objectToWorld[r*4+c]*localCenter[c];extent[r]+=fabsf(s.objectToWorld[r*4+c])*localExtent[c];}
        const float d=fmaxf(0.f,fabsf(center[r])-extent[r]);distance2+=d*d;
        extent[r]+=pad*(fabsf(s.objectToWorld[4*r])+fabsf(s.objectToWorld[4*r+2]));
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
            const float a=s.objectToWorld[row*4+axis];lengths[axis]+=a*a;
        }
        return oceanRate(s,s.size[0]*span/zeno_water_device::GridSegments,sqrtf(distance2),visible,
                         sqrtf(fmaxf(lengths[0],lengths[2])),sqrtf(lengths[1]));
    }
    const float step[2]{(x.y-x.x)/zeno_water_device::GridSegments,(z.y-z.x)/zeno_water_device::GridSegments};
    if(visible && s.tanX>0 && s.tanY>0) {
        float rate=0;
        for(unsigned corner=0;corner<8;++corner) {
            const float local[3]{corner&1?x.y:x.x,s.center[1]+(corner&4?8.f:-8.f)*s.amplitude,corner&2?z.y:z.x};
            float q[3],depth=0,right=0,up=0;
            for(unsigned r=0;r<3;++r) {
                q[r]=s.objectToWorld[r*4+3]-s.eye[r];for(unsigned c=0;c<3;++c)q[r]+=s.objectToWorld[r*4+c]*local[c];
                depth+=q[r]*s.front[r];right+=q[r]*s.right[r];up+=q[r]*s.up[r];
            }
            depth=fmaxf(depth,.01f);
            for(unsigned axis=0;axis<2;++axis) {
                float df=0,dr=0,du=0;
                for(unsigned r=0;r<3;++r) {
                    const auto d=s.objectToWorld[r*4+axis*2]*step[axis];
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
        float length2=0;for(unsigned r=0;r<3;++r){const auto d=s.objectToWorld[r*4+axis*2]*s.size[axis];length2+=d*d;}
        longest=fmaxf(longest,sqrtf(length2));
    }
    return 1.5f*longest*span*s.projection/(fmaxf(.01f,sqrtf(distance2))*zeno_water_device::GridSegments*(visible?1.f:16.f));
}
__device__ float projected(const TessellationInput& s,Patch p) {
    if(s.oceanFadeEnd>0.f) {
        const int half=1<<p.depth;
        const float width=ldexpf(s.size[0],-int(p.depth));
        const int ix=abs(int(2*p.x+1)-half)-1,iz=abs(int(2*p.y+1)-half)-1;
        const float distance=.5f*width*max(ix,iz);
        // Flat horizon tiles need only enough splits to meet the adjoining
        // displaced grid. The same 2:1 balancing pass stitches both regions.
        if(distance>=s.oceanFadeEnd)return 0.f;
    }
    if(!s.instanceCount)return projectedWorld(s,p);
    float error=0;
    auto instance=s;instance.transformed=1;
    for(unsigned i=0;i<s.instanceCount;++i) {
        for(unsigned c=0;c<12;++c)instance.objectToWorld[c]=s.instanceTransforms[i*12+c];
        error=fmaxf(error,projectedWorld(instance,p));
    }
    return error;
}

// One cooperative block owns each bounded surface queue. Selection and 2:1
// balancing stay on the GPU; indirect counts feed the subsequent OptiX build.
__global__ void select(const TessellationInput* inputs,Patch* workA,Patch* workB,Patch* cut,
                       Key* hashKeys,unsigned int* hashValues,unsigned int* split,TessellationStats* statistics) {
    const unsigned int surface=blockIdx.x;const auto s=inputs[surface];
    auto* a=workA+s.offset;auto* b=workB+s.offset;cut+=s.offset;split+=s.offset;
    auto* keys=hashKeys+s.hashOffset;auto* values=hashValues+s.hashOffset;const auto mask=s.hashSize-1;
    __shared__ unsigned int count,nextCount,overflow,changes,minDepth,maxDepth;
    float pixels=s.edgePixels;
    const unsigned depthLimit=s.oceanFadeEnd>0.f?OceanMaxDepth:MaxDepth;
    for(unsigned int retry=0;retry<64;++retry,pixels*=1.5f) {
        a=workA+s.offset;b=workB+s.offset;
        if(!threadIdx.x){a[0]={0,0,0,0,surface};count=1;overflow=0;}
        __syncthreads();
        for(unsigned int level=0;level<depthLimit;++level) {
            if(!threadIdx.x){nextCount=0;changes=0;}
            __syncthreads();
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x) {
                auto p=a[i];
                // A leaf accepted at this fixed threshold stays accepted at
                // later levels. coarseEdges is scratch until balancing ends;
                // avoid repeating its eight-corner projection at every level.
                constexpr unsigned int accepted=1u<<31;
                const bool refine=p.depth<depthLimit && !(p.coarseEdges&accepted) && projected(s,p)>pixels;
                const auto n=refine?4u:1u,j=atomicAdd(&nextCount,n);
                if(j+n>s.capacity){atomicExch(&overflow,1u);continue;}
                if(refine) {
                    atomicAdd(&changes,1u);
                    for(unsigned int k=0;k<4;++k)b[j+k]={p.x*2+(k&1),p.y*2+(k>>1),p.depth+1,0,surface};
                } else {p.coarseEdges=accepted;b[j]=p;}
            }
            __syncthreads();
            if(__syncthreads_or(overflow!=0))break;
            auto* swap=a;a=b;b=swap;
            if(!threadIdx.x)count=nextCount;
            __syncthreads();
            if(!__syncthreads_or(changes!=0))break;
        }
        if(__syncthreads_or(overflow!=0))continue;
        for(unsigned int pass=0;pass<=depthLimit;++pass) {
            for(unsigned int i=threadIdx.x;i<s.hashSize;i+=blockDim.x)keys[i]=0;
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x)split[i]=0;
            if(!threadIdx.x){changes=0;nextCount=0;}
            __syncthreads();
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x) {
                const auto p=a[i];const auto k=key(p.x,p.y,p.depth);auto slot=hash(k,mask);
                while(atomicCAS(keys+slot,Key(0),k)!=0)slot=(slot+1)&mask;
                values[slot]=i;
            }
            __syncthreads();
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x)for(int edge=0;edge<4;++edge) {
                const auto n=neighbor(a[i],edge,keys,values,mask);
                if(n!=~0u && a[n].depth+1<a[i].depth)atomicExch(split+n,1u);
            }
            __syncthreads();
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x)if(split[i])atomicAdd(&changes,1u);
            __syncthreads();
            if(!__syncthreads_or(changes!=0))break;
            if(pass==depthLimit){if(!threadIdx.x)overflow=1;__syncthreads();break;}
            for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x) {
                const auto p=a[i];const auto n=split[i]?4u:1u,j=atomicAdd(&nextCount,n);
                if(j+n>s.capacity){atomicExch(&overflow,1u);continue;}
                if(split[i])for(unsigned int k=0;k<4;++k)b[j+k]={p.x*2+(k&1),p.y*2+(k>>1),p.depth+1,0,surface};
                else b[j]=p;
            }
            __syncthreads();
            if(__syncthreads_or(overflow!=0))break;
            auto* swap=a;a=b;b=swap;
            if(!threadIdx.x)count=nextCount;
            __syncthreads();
        }
        if(__syncthreads_or(overflow!=0))continue;
        if(!threadIdx.x){minDepth=depthLimit;maxDepth=0;}
        __syncthreads();
        for(unsigned int i=threadIdx.x;i<count;i+=blockDim.x) {
            auto p=a[i];p.coarseEdges=0;
            for(int edge=0;edge<4;++edge) {
                const auto n=neighbor(p,edge,keys,values,mask);
                if(n!=~0u && a[n].depth<p.depth)p.coarseEdges|=1u<<edge;
            }
            atomicMin(&minDepth,p.depth);atomicMax(&maxDepth,p.depth);cut[i]=p;
        }
        __syncthreads();
        if(!threadIdx.x)statistics[surface]={count,minDepth,maxDepth,retry!=0,pixels};
        return;
    }
    // Even an extreme metric must leave a complete, bounded surface.
    if(!threadIdx.x){cut[0]={0,0,0,0,surface};statistics[surface]={1,0,0,1,pixels};}
}
// The selector's hash table indexes the final cut before compaction. Compare
// exact keys and stitched-edge masks without depending on atomic emission order.
__global__ void compare(const TessellationInput* inputs,const TessellationStats* stats,
                        const Patch* cut,const Key* hashKeys,const unsigned int* hashValues,
                        const Patch* previous,unsigned int previousCount,TessellationStats* total) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(previousCount!=total->clusters){if(!i)total->cutChanged=1;return;}
    if(i>=previousCount)return;
    const auto p=previous[i];const auto s=inputs[p.surface];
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
        TessellationStats sum{0,OceanMaxDepth,0,0,0};
        for(unsigned int i=0;i<surfaces;++i){const auto s=stats[i];sum.clusters+=s.clusters;sum.minDepth=min(sum.minDepth,s.minDepth);
            sum.maxDepth=max(sum.maxDepth,s.maxDepth);sum.limited|=s.limited;sum.effectivePixels=fmaxf(sum.effectivePixels,s.effectivePixels);}
        *total=sum;
    }
}
} // namespace tessellation
} // namespace zeno::water
