#pragma once
#include "SnowAccumulation.h"

namespace zeno::mega::snow {
using namespace zeno_water_device::accumulation;
using namespace surface;
constexpr float Empty=-1.e20f;
using Deposit=zeno_mega_surface::SnowDeposit;
using Cell=zeno_mega_surface::SnowCell;
struct Map {
  float* heights;
  float left,back,scale;
  int side;
};
struct Field {
  Map map;
  float windX,windZ,snowCover;
  unsigned snowSeed;
};

// Select the highest receiver and its triangle in one operation. Ties have
// deterministic ownership, including along welded edges.
using Hit=unsigned long long;
__global__ void heights(Map m,const Hit* hits) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=m.side*m.side)return;
  const unsigned key=unsigned(hits[i]>>32);
  m.heights[i]=key?__uint_as_float(key^(key&0x80000000u?0x80000000u:~0u)):Empty;
}

// Project only the supplied receivers, once, in their common coordinate
// system. Top height is used for exposure, never to reconstruct triangles
// across steps, eaves, or gaps between meshes.
template<bool Terrain=false>
__device__ void projectTriangle(Map m,Hit* hits,unsigned triangle,float3 p,float3 q,float3 r,
                                float3 np={},float3 nq={},float3 nr={}) {
  auto grid=[&](float3 v){return make_float3((v.x-m.left)*m.scale,v.y,(v.z-m.back)*m.scale);};
  const auto a=grid(p),b=grid(q),c=grid(r);
  const auto e=b-a,g=c-a;
  const float det=e.x*g.z-e.z*g.x;
  if(fabsf(det)<1.e-12f)return;
  const int x0=max(0,int(ceilf(fminf(a.x,fminf(b.x,c.x)))));
  const int z0=max(0,int(ceilf(fminf(a.z,fminf(b.z,c.z)))));
  const int w=min(m.side-1,int(floorf(fmaxf(a.x,fmaxf(b.x,c.x)))))-x0+1;
  const int h=min(m.side-1,int(floorf(fmaxf(a.z,fmaxf(b.z,c.z)))))-z0+1;
  if(w<=0 || h<=0)return;
  for(int k=Terrain?0:threadIdx.x;k<w*h;k+=Terrain?1:blockDim.x) {
    const int x=x0+k%w,z=z0+k/w;
    const float u=((x-a.x)*g.z-(z-a.z)*g.x)/det;
    const float v=((z-a.z)*e.x-(x-a.x)*e.z)/det;
    if(u<-.00001f || v<-.00001f || u+v>1.00001f)continue;
    const unsigned bits=__float_as_uint(a.y+u*e.y+v*g.y);
    const unsigned key=bits^(bits&0x80000000u?~0u:0x80000000u);
    unsigned support=triangle;
    if constexpr(Terrain) {
      // Store the limit normal with the winning height. A triangle index
      // would point back to the coarse cage, in a different surface.
      const auto n=(1.f-u-v)*np+u*nq+v*nr;
      const float inv=-SlopeUnits/fmaxf(n.y,1.e-6f);
      auto pack=[&](float t){return unsigned(__float2int_rn(fminf(32767.f,fmaxf(-32767.f,t*inv))))&65535u;};
      support=pack(n.x)|(pack(n.z)<<16);
    }
    atomicMax(hits+z*m.side+x,(Hit(key)<<32)|support);
  }
}

__global__ void projectReceivers(Map m,Hit* hits,const float3* points,const zeno_mega_surface::Face* faces) {
  const auto& v=faces[blockIdx.x].vertices;
  projectTriangle(m,hits,2*blockIdx.x,points[v[0]],points[v[1]],points[v[2]]);
  if(v[2]!=v[3])projectTriangle(m,hits,2*blockIdx.x+1,points[v[0]],points[v[2]],points[v[3]]);
}

// Subpixel cracks between adjacent planks should not erode the snow
// on both sides. Close a single missing height sample for exposure only.
__global__ void closeSeams(Map src,float* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=src.side*src.side)return;
  const float* h=src.heights+i;
  float y=h[0];
  if(i>=src.side && i<src.side*(src.side-1) && i%src.side && i%src.side!=src.side-1) {
    auto close=[&](int step) {
      const float a=h[-step],b=h[step];
      if(fminf(a,b)>y+1.55f/src.scale && fabsf(a-b)<.75f/src.scale)y=.5f*(a+b);
    };
    close(1);close(src.side);
  }
  out[i]=y;
}

__global__ void reduceHeight(Map src,Map dst,int stride) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<dst.side*dst.side)
    dst.heights[i]=src.heights[((i/dst.side)*src.side+i%dst.side)*stride];
}

__global__ void settle(Map m,Field field,float depthScale,bool coatReceiver,Cell* layer,
                       const Hit* hits,const float3* points,const zeno_mega_surface::Face* faces,bool terrainSurface) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=m.side*m.side)return;
  const float y=m.heights[i];
  if(y==Empty){layer[i]={Empty,0,0,0,0,0,0};return;}
  const int x=i%m.side,z=i/m.side;
  const float wx=m.left+x/m.scale,wz=m.back+z/m.scale;
  // Use the geometric plane for support and shelter, and the continuous
  // vertex normal for retention. Never infer a flat shelf from a missing
  // neighbour at the edge of a steep triangle.
  float3 plane=make_float3(0.f,1.f,0.f),n=plane;
  if(terrainSurface && hits[i]) {
    const auto slopes=unsigned(hits[i]);
    n=plane=normalize(make_float3(-float(short(slopes)),SlopeUnits,-float(short(slopes>>16))));
  } else if(hits[i]) {
    const unsigned id=unsigned(hits[i]),b=1+(id&1u),c=b+1;
    const auto& f=faces[id/2];
    const float3 p=points[f.vertices[0]],e=points[f.vertices[b]]-p,g=points[f.vertices[c]]-p;
    const float inv=1.f/(e.x*g.z-e.z*g.x);
    const float u=((wx-p.x)*g.z-(wz-p.z)*g.x)*inv;
    const float v=((wz-p.z)*e.x-(wx-p.x)*e.z)*inv;
    plane=normalize(cross(e,g));
    const auto shading=f.normal[0]*(1.f-u-v)+f.normal[b]*u+f.normal[c]*v;
    n=shading.y>0.f ? normalize(shading) : plane;
  }
  const float dx=-plane.x/plane.y,dz=-plane.z/plane.y;
  // The projection has a guard band around every receiver. Round the
  // exposed lip back into its support, never extrude vertical side walls.
  const int radius=max(1,int(ceilf(.08f*m.scale)));
  float rim=1.f;
  auto axis=[&](int step,float slope) {
    for(int sign=-1;sign<=1;sign+=2) {
      for(int k=1;k<=radius;++k) {
        const float delta=m.heights[i+sign*k*step]-y-sign*k*slope/m.scale;
        if(fabsf(delta)>1.55f*k/m.scale) {
          rim=fminf(rim,float(k-1)/radius);
          break;
        }
      }
    }
  };
  axis(1,dx);axis(m.side,dz);
  const float inv=rsqrtf(.32f+field.windX*field.windX+field.windZ*field.windZ);
  const auto shelter=terrain(field.map,wx,y,wz,plane.x,plane.y,plane.z,field.windX*inv,field.windZ*inv);
  const float supply=depth(field,wx,wz,n.x,n.y,n.z,shelter);
  const float h=depthScale*supply;
  // Thin dust stays in the underlying material. The sheet intersects it
  // slightly at the transition so no coplanar surfaces compete for a hit.
  const float fine=Buried+(h-Buried)*smooth((h-.012f)/.012f)*smooth(rim);
  // At terrain scale a texel may span several clumps. Give the exposed
  // fringe to the continuous material, and reserve relief for deeper snow.
  // A signed depth avoids stretching a high sample across an entire dry
  // triangle when the camera switches to a coarser subdivision.
  // Standalone layers have no matching material on the receiver.
  const float fringe=coatReceiver ? smooth((1.f/m.scale-.0625f)*8.f) : 0.f;
  const float body=depthScale*(supply-.015f);
  const float bank=body<0.f ? fmaxf(-.022f,body)+Buried :
      Buried+(body-Buried)*smooth(body/.012f)*smooth(rim);
  // depth is the unscaled supply used for powder coverage.
  // rise is the signed physical displacement (including the buried fringe).
  layer[i]={y,short(__float2int_rn((fine+fringe*(bank-fine))*RiseUnits)),
            static_cast<unsigned short>(__float2int_rn(supply*DepthUnits)),
            short(__float2int_rn(dx*SlopeUnits)),short(__float2int_rn(dz*SlopeUnits)),
            short(__float2int_rn(-n.x/n.y*SlopeUnits)),short(__float2int_rn(-n.z/n.y*SlopeUnits))};
}

// Bake the normal of the deposited surface once. Use the same smooth
// receiver normal at every LOD and add only the gradient of the relief.
// The two output channels are private to this thread. Adjacent threads
// read only the immutable heights and rises.
__global__ void finishNormals(Cell* layer,int side,float scale) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=side*side || layer[i].height==Empty)return;
  Cell& a=layer[i];
  auto derivative=[&](int step,short plane,short skin) {
    auto lift=[&](int sign) {
      const Cell& b=layer[i+sign*step];
      const float offset=(b.height-a.height)*scale-sign*plane/SlopeUnits;
      return fabsf(offset)<1.55f ? b.rise/RiseUnits : Buried;
    };
    const float slope=skin/SlopeUnits+.5f*scale*(lift(1)-lift(-1));
    return short(__float2int_rn(fminf(7.99f,fmaxf(-7.99f,slope))*SlopeUnits));
  };
  a.skinX=derivative(1,a.dx,a.skinX);
  a.skinZ=derivative(side,a.dz,a.skinZ);
}

template<class Project>
inline Deposit prepareField(const SnowSource& settings,const MeshSource& mesh,Buffer& layer,
                            const Buffer& points,const Buffer& faces,cudaStream_t stream,Project project) {
  auto lo=mesh.frames[0].front(),hi=lo;
  for(const auto& point:mesh.frames[0])for(int k:{0,2}) {
    lo[k]=std::min(lo[k],point[k]);hi[k]=std::max(hi[k],point[k]);
  }
  // 1.56 cm for small props, with a bounded working set on large terrains.
  // The exposure pass only reads receivers, never the displaced result.
  constexpr int limit=1536;
  const float span=std::max(hi[0]-lo[0],hi[2]-lo[2]);
  int stride=4;
  while(stride>1 && (span*16.f+35.f)*stride>limit)stride/=2;
  const float coarseScale=std::min(16.f,(limit-36.f)/std::max(span,1.f));
  const int side=int(ceilf(span*coarseScale))+34;
  const float left=(floorf(lo[0]*coarseScale)-16.f)/coarseScale;
  const float back=(floorf(lo[2]*coarseScale)-16.f)/coarseScale;
  Buffer high,low,closed,hits;
  const int n=side*stride;
  high.reserve(n*n*sizeof(float),stream);
  low.reserve(side*side*sizeof(float),stream);
  layer.reserve(n*n*sizeof(Cell),stream);
  Map fine{ptr<float>(high.p),left,back,coarseScale*stride,n};
  Map coarse{ptr<float>(low.p),left,back,coarseScale,side};
  Field field{coarse,settings.wind[0],settings.wind[1],settings.cover,settings.seed};
  hits.reserve(n*n*sizeof(Hit),stream);
  auto* hit=ptr<Hit>(hits.p);
  check(cudaMemsetAsync(hit,0,n*n*sizeof(Hit),stream));
  project(fine,hit);
  heights<<<(n*n+255)/256,256,0,stream>>>(fine,hit);
  if(stride>1) {
    closed.reserve(n*n*sizeof(float),stream);
    closeSeams<<<(n*n+255)/256,256,0,stream>>>(fine,ptr<float>(closed.p));
    fine.heights=ptr<float>(closed.p);
  }
  reduceHeight<<<(side*side+255)/256,256,0,stream>>>(fine,coarse,stride);
  settle<<<(n*n+255)/256,256,0,stream>>>(fine,field,settings.depthScale,settings.coatReceiver,
      ptr<Cell>(layer.p),hit,ptr<float3>(points.p),ptr<zeno_mega_surface::Face>(faces.p),settings.terrain());
  finishNormals<<<(n*n+255)/256,256,0,stream>>>(ptr<Cell>(layer.p),n,fine.scale);
  check(cudaGetLastError());
  high.release(stream);low.release(stream);closed.release(stream);hits.release(stream);
  return {ptr<Cell>(layer.p),left,back,fine.scale,n};
}

inline Deposit prepare(const SnowSource& settings,const MeshSource& mesh,Buffer& layer,
                       const Buffer& points,const Buffer& faces,unsigned count,cudaStream_t stream) {
  return prepareField(settings,mesh,layer,points,faces,stream,[&](Map map,Hit* hits){
    projectReceivers<<<count,128,0,stream>>>(map,hits,ptr<float3>(points.p),ptr<zeno_mega_surface::Face>(faces.p));
  });
}

__global__ void displace(Deposit d,unsigned count,float3* positions,zeno_mega_surface::Vertex* attrs,
                         bool includeTerrain=false) {
  const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
  if(id>=count)return;
  auto& p=positions[id];
  auto& normal=attrs[id].normal;
  if(includeTerrain) {
    positions[id+count]=p;
    attrs[id+count].normal=normal;
  }
  const auto center=lookup(d,p.x,p.y,p.z);
  p.y+=center.rise;
  if(center.weight>0.f)normal=normalize(make_float3(-center.dx,1.f,-center.dz));
}
} // namespace zeno::mega::snow
