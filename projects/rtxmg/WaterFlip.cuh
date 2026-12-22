#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

// Bounded, moving free-surface FLIP tank for the offline wake mode. Velocities
// are in metres/second. Pressure is scaled by dt / (density * cell size), so
// projection and divergence use grid units. Only particle state needs saving.
namespace zeno::water::flow::flip {
constexpr int X=48,Z=48,Y=20,waterline=9,plane=X*Z,count=plane*Y;
constexpr int particles=plane*(waterline-1)*4;
struct Particle {float3 x,v;};
struct History {Particle points[particles];};
struct Scratch {
    int4 sums[count];
    float4 before[count],after[count];
    float pressure[2][count],divergence[count];
};
struct Tank {
    float x,z,h,dt,baseX,baseZ,invCell;
    float cx,cz,fx,fz,beam,length,speed,draft,foam;
    float driftX,driftZ;
};

__device__ inline float clamp1(float v,float m){return fminf(m,fmaxf(-m,v));}
__device__ inline bool outside(int i){
    return i%X==0 || i%X==X-1 || (i/X)%Z==0 || (i/X)%Z==Z-1 || i<plane || i>=count-plane;
}
template<class Fn> __device__ inline void stencil(float3 p,Tank b,Fn op) {
    const float x=(p.x-b.x)/b.h,z=(p.z-b.z)/b.h,y=waterline+p.y/b.h;
    if(!(x>=0.f && z>=0.f && y>=0.f && x<X-1 && z<Z-1 && y<Y-1))return;
    const int index=int(x)+int(z)*X+int(y)*plane;
    const float a=x-int(x),c=z-int(z),d=y-int(y);
    #pragma unroll
    for(int k=0;k<8;++k)
        op(index+(k&1)+((k>>1)&1)*X+(k>>2)*plane,(k&1?a:1-a)*(k&2?c:1-c)*(k&4?d:1-d));
}
__device__ inline float4 current(const float4* grid,Tank b,float x,float z) {
    const int i=int((x-b.baseX)*b.invCell+.5f),j=int((z-b.baseZ)*b.invCell+.5f);
    return i>=0 && j>=0 && i<FlowSize && j<FlowSize?grid[j*FlowSize+i]:float4{};
}

// Particle-to-grid mass and momentum. Quantized sums keep replay independent
// of warp order. Wrap outgoing particles into the upstream boundary layer.
static __global__ void scatter(History* history,Scratch* g,const float4* field,Tank b,bool initialize) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    auto p=initialize?Particle{}:history->points[id];
    const float ax=b.x+1.1f*b.h,az=b.z+1.1f*b.h,span=(X-3.2f)*b.h;
    if(initialize || p.x.y<-(waterline-1.f)*b.h || p.x.y>(Y-waterline-2.f)*b.h ||
        p.x.x<ax || p.x.z<az || p.x.x>=ax+span || p.x.z>=az+span) {
        const int k=id/4;
        float x=(k%X+.25f+.5f*(id&1))/X,z=((k/X)%Z+.25f+.5f*((id>>1)&1))/Z;
        if(!initialize){
            x=(p.x.x-ax)/span;z=(p.x.z-az)/span;
            x-=floorf(x);z-=floorf(z);
        }
        const float px=ax+span*x,pz=az+span*z;
        const auto q=current(field,b,px,pz);
        p.x={px,-(k/plane+.28f+.135f*(id%4))*b.h+clamp1(q.x,.21f*b.h),pz};
        p.v={q.y,0.f,q.z};
        history->points[id]=p;
    }
    stencil(p.x,b,[&](int i,float weight) {
        const int m=__float2int_rn(weight*2048.f);
        auto& a=g->sums[i];
        atomicAdd(&a.w,m);atomicAdd(&a.x,__float2int_rn(p.v.x*m));
        atomicAdd(&a.y,__float2int_rn(p.v.y*m));atomicAdd(&a.z,__float2int_rn(p.v.z*m));
    });
}

static __global__ void forces(Scratch* g,const float4* field,Tank b) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto a=g->sums[i];
    const int u=i%X,v=(i/X)%Z,j=i/plane;
    const float x=b.x+u*b.h,z=b.z+v*b.h,y=(j-waterline)*b.h;
    const auto q=current(field,b,x,z);
    const float inv=a.w>0?1.f/a.w:0.f;
    auto vel=make_float4(a.x*inv,a.y*inv,a.z*inv,a.w>80 && !outside(i)?1.f:0.f);
    g->before[i]=vel;
    const float edge=__saturatef((min(min(u,X-1-u),min(v,Z-1-v))-1)*.25f);
    const float retain=.995f*edge;
    vel.x=q.y+retain*(vel.x-q.y);
    vel.z=q.z+retain*(vel.z-q.z);
    // Solve for pressure relative to a hydrostatic column. Interior
    // gravity cancels exactly, including on the open sides of the tank.
    vel.y=retain*vel.y;
    // Project out the inward normal velocity relative to a tapered hull.
    const float dx=x-b.cx,dz=z-b.cz;
    const float a0=2.f*(dx*b.fx+dz*b.fz)/b.length;
    const float side=2.f*(dx*b.fz-dz*b.fx)/b.beam;
    const float vertical=fminf(y,0.f)/b.draft;
    const float r2=a0*a0+side*side+vertical*vertical;
    if(r2<1.2f && y<=b.h) {
        const float l=2.f*a0/b.length,s=2.f*side/b.beam;
        const float nx=b.fx*l+b.fz*s,nz=b.fz*l-b.fx*s,ny=vertical/b.draft;
        const float c=fminf(0.f,nx*(vel.x-b.speed*b.fx)+ny*vel.y+nz*(vel.z-b.speed*b.fz));
        const float w=__saturatef(5.f*(1.2f-r2))*c/fmaxf(.0001f,nx*nx+ny*ny+nz*nz);
        vel.x-=nx*w;vel.y-=ny*w;vel.z-=nz*w;
    }
    if(a.w<=80)vel=make_float4(0,0,0,0);
    g->after[i]=vel;
    // Zero atmospheric pressure on the free surface becomes a
    // height-dependent boundary condition after subtracting hydrostatics.
    const float head=clamp1(float(j-waterline-1),1.f);
    g->pressure[0][i]=!vel.w && !outside(i) && j>=waterline?9.81f*b.dt*head:0.f;
}

// Backward difference for divergence and forward difference for its paired
// gradient. Empty cells have zero gauge pressure. The bed is impermeable.
static __global__ void divergence(Scratch* g) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto* v=g->after+i;
    if(!v->w)return;
    g->divergence[i]=(v->x-v[-1].x)+(v->z-v[-X].z)+(v->y-v[-plane].y);
}
static __global__ void jacobi(Scratch* g,int bank) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto* p=g->pressure[bank]+i;
    float a=p[0];
    if(g->after[i].w)
        a=(p[-1]+p[1]+p[-X]+p[X]+p[plane]+p[-plane]-g->divergence[i])/(i<2*plane?5.f:6.f);
    g->pressure[1-bank][i]=a;
}
static __global__ void project(Scratch* g) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto v=g->after[i];
    if(!v.w)return;
    const auto* p=g->pressure[0]+i;
    v.x-=p[1]-p[0];v.z-=p[X]-p[0];v.y-=p[plane]-p[0];
    g->after[i]=v;
}

static __global__ void gather(History* history,const Scratch* g,Tank b) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    auto p=history->points[id];
    float3 pic{},change{};float weight=0;
    stencil(p.x,b,[&](int i,float w) {
        const auto a=g->before[i],c=g->after[i];
        w*=a.w;weight+=w;
        pic.x+=w*c.x;pic.y+=w*c.y;pic.z+=w*c.z;
        change.x+=w*(c.x-a.x);change.y+=w*(c.y-a.y);change.z+=w*(c.z-a.z);
    });
    const float inv=1.f/fmaxf(weight,.02f);
    const float limit=fminf(8.f,.85f*b.h/b.dt);
    auto transfer=[&](float v,float dv,float mean) {
        return clamp1(.93f*(v+dv*inv)+.07f*mean*inv,limit);
    };
    p.v={transfer(p.v.x,change.x,pic.x),transfer(p.v.y,change.y,pic.y),transfer(p.v.z,change.z,pic.z)};
    if(p.x.y>b.h)p.v.y-=9.81f*b.dt*__saturatef((p.x.y-b.h)/b.h);
    p.x.x+=b.dt*p.v.x;p.x.y+=b.dt*p.v.y;p.x.z+=b.dt*p.v.z;
    p.x.x+=b.driftX;p.x.z+=b.driftZ;
    const float bed=-(waterline-1.05f)*b.h;
    if(p.x.y<bed){p.x.y=bed;p.v.y=fmaxf(0.f,p.v.y);}
    history->points[id]=p;
}

// Return the near-interface horizontal flux and entrainment to the long
// wave grid before whitewater transport. Blend over the open boundary.
static __global__ void couple(const Scratch* g,float4* field,Tank b,int ox,int oz,int span) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int x=ox+i,z=oz+j;
    if(i>=span || j>=span || x<0 || x>=FlowSize || z<0 || z>=FlowSize)return;
    auto& q=field[z*FlowSize+x];
    const float3 point={b.baseX+x/b.invCell,clamp1(q.x,.5f*b.h)-.85f*b.h,b.baseZ+z/b.invCell};
    float3 v{};float w=0.f;
    stencil(point,b,[&](int n,float t) {
        const auto c=g->after[n];t*=c.w;v.x+=t*c.x;v.y+=t*c.y;v.z+=t*c.z;w+=t;
    });
    const float u=(point.x-b.x)/b.h,r=(point.z-b.z)/b.h;
    const float blend=__saturatef((min(min(u,X-1-u),min(r,Z-1-r))-3.f)/6.f);
    const float scale=b.dt*blend;
    const float rise=clamp1(v.y,2.f);
    // Feed the long-wave continuity equation with horizontal flux.
    // Adding vertical velocity directly to height would inject or drain
    // volume whenever the moving tank crosses the edge of a wave.
    q.y=clamp1(q.y+scale*3.4f*(v.x-q.y*w),1.6f);
    q.z=clamp1(q.z+scale*3.4f*(v.z-q.z*w),1.6f);
    q.w=__saturatef(q.w+scale*b.foam*1.4f*fmaxf(0.f,fabsf(rise)-.45f));
}

inline void step(History* history,Scratch* g,const Forces& f,float4* grid,const Wake& w,bool initialize,cudaStream_t stream) {
    const float length=w.hullLength>0.f?w.hullLength:2.7f*w.width;
    const float h=std::clamp(length/26.f,.08f,.4f);
    Tank b{w.x-.5f*X*h,w.z-.5f*Z*h,h,f.dt,f.x,f.z,1.f/f.cell,
           w.x,w.z,w.fx,w.fz,w.width,length,std::min(w.speed,18.f),std::max(.8f*h,std::min(.32f*w.width,2.f*w.amplitude)),w.foam,f.driftX,f.driftZ};
    const auto e=cudaMemsetAsync(g->sums,0,sizeof(g->sums),stream);
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
    scatter<<<particles/256,256,0,stream>>>(history,g,grid,b,initialize);
    forces<<<count/256,256,0,stream>>>(g,grid,b);
    divergence<<<count/256,256,0,stream>>>(g);
    for(int k=0;k<18;++k)jacobi<<<count/256,256,0,stream>>>(g,k&1);
    project<<<count/256,256,0,stream>>>(g);
    gather<<<particles/256,256,0,stream>>>(history,g,b);
    const int span=1+int(X*h/f.cell);
    const int ox=int((b.x-f.x)/f.cell),oz=int((b.z-f.z)/f.cell);
    couple<<<dim3((span+15)/16,(span+15)/16),dim3(16,16),0,stream>>>(g,grid,b,ox,oz,span);
}
}
