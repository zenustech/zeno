#pragma once
#include "WaterRain.h"
#if !defined(__CUDACC__)
#include <cmath>
#endif

// Shared by CUDA tessellation and the OptiX material. Coordinates stay in
// the receiver's frame, independent of the camera and of the current LOD.
namespace zeno_water_device::accumulation {
#if defined(__CUDACC__)
#define ZENO_SNOW_FN __forceinline__ __device__
#else
#define ZENO_SNOW_FN inline
#endif
ZENO_SNOW_FN float smooth(float x) {
    x=fminf(1.f,fmaxf(0.f,x));
    return x*x*(3.f-2.f*x);
}

ZENO_SNOW_FN float value(unsigned h) {
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return float(h>>8)*(2.f/16777216.f)-1.f;
}

ZENO_SNOW_FN float noise(float x,float z,unsigned seed) {
    const float i=floorf(x),j=floorf(z);
    constexpr unsigned a=0x85ebca6bu,b=0xc2b2ae35u;
    const unsigned h=unsigned(int(i))*a+unsigned(int(j))*b+seed;
    const float u=smooth(x-i),v=smooth(z-j);
    return (1.f-v)*((1.f-u)*value(h)+u*value(h+a))+
                v *((1.f-u)*value(h+b)+u*value(h+a+b));
}

// Domain distortion is independent in the two directions. Stretch the
// broad deposits along the wind and leave the fine breakup isotropic.
ZENO_SNOW_FN float drift(float x,float z,float windX,float windZ,unsigned seed) {
    const float along=.68f*(windX*x+windZ*z);
    const float u=x-windX*along,v=z-windZ*along;
    const float a=u+.37f*noise(.84f*u-.62f*v,.62f*u+.84f*v,seed+13u);
    const float b=v+.41f*noise(1.15f*v+.29f*u,.29f*v-1.15f*u,seed+31u);
    const float bank=noise(.83f*a+.51f*b,.83f*b-.51f*a,seed+47u);
    const float fold=noise(2.29f*a-1.31f*b,1.31f*a+2.29f*b,seed+71u);
    const float grain=noise(5.63f*x+3.31f*z+fold,5.63f*z-3.31f*x-bank,seed+101u);
    return .25f*bank+.13f*fold+.056f*grain;
}

constexpr float Buried=-.003f;
constexpr float RiseUnits=16384.f,DepthUnits=262144.f,SlopeUnits=4096.f;
struct Sample {
    float rise, depth, dx, dz, height, weight, shelter, cut;
};

// Filter on one support surface. Compare the hit to the tangent plane at
// each tap. A steep plane can span several texels vertically, while a step
// of the same height must not join two unrelated surfaces.
template<class Deposit>
ZENO_SNOW_FN Sample lookup(const Deposit& d,float x,float y,float z,bool raised=false) {
    const float gx=(x-d.left)*d.scale,gz=(z-d.back)*d.scale;
    Sample s{Buried,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if(!(gx>=0.f && gz>=0.f && gx<d.side-1 && gz<d.side-1))return s;
    const int ix=int(gx),iz=int(gz);
    const float u=gx-ix,v=gz-iz;
    const auto* p=d.layer+iz*d.side+ix;
    for(int j=0;j<2;++j)for(int i=0;i<2;++i) {
        const auto a=p[j*d.side+i];
        const float dx=a.dx/SlopeUnits,dz=a.dz/SlopeUnits;
        const float h=a.height+(dx*(u-i)+dz*(v-j))/d.scale;
        const float rise=a.rise/RiseUnits;
        const float error=fabsf(y-h-(raised?rise:0.f));
        const float tap=(i?u:1.f-u)*(j?v:1.f-v);
        const float tolerance=.012f+.55f/d.scale;
        const float w=tap*smooth(2.f-error/tolerance);
        s.shelter+=tap*smooth((h-y)/tolerance-1.f);
        s.rise+=w*(rise-Buried);
        s.depth+=w*(a.depth/DepthUnits);
        s.dx+=w*(a.skinX/SlopeUnits);
        s.dz+=w*(a.skinZ/SlopeUnits);
        s.height+=w*h;
        s.weight+=w;
    }
    // Uncovered taps taper the relief into the support. Preserve the
    // deposited depth and normal up to the edge of the actual receiver.
    if(s.weight>0.f) {
        const float inv=1.f/s.weight;
        s.depth*=inv*(1.f-s.shelter); s.dx*=inv; s.dz*=inv; s.height*=inv;
    }
    return s;
}

constexpr int TileCells=64, TilePitch=TileCells+3;
constexpr float CutUnits=RiseUnits;

// Apply the same physical cut to the sampled geometry and the coat. A ray
// hitting the compressed sheet must test support against its original height.
template<class Deposit>
ZENO_SNOW_FN Sample surfaceSample(const Deposit& d,float x,float y,float z,bool raised=false) {
    const auto& t=d.tracks;
    if(!t.tiles)return lookup(d,x,y,z,raised);
    const float u=(x-t.left)*t.scale,v=(z-t.back)*t.scale;
    if(!(u>=0 && v>=0 && u<t.width*TileCells && v<t.height*TileCells))
        return lookup(d,x,y,z,raised);
    const int ix=int(u),iz=int(v);
    const int tile=t.tiles[(iz/TileCells)*t.width+ix/TileCells];
    if(!tile)return lookup(d,x,y,z,raised);
    const auto* data=t.cuts+(tile-1)*TilePitch*TilePitch+
        (1+iz%TileCells)*TilePitch+1+ix%TileCells;
    const float a=u-ix,b=v-iz;
    auto read=[&](int i) {
        const auto* p=data+i;
        return ((1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[TilePitch]+a*p[TilePitch+1]))/CutUnits;
    };
    const float cut=read(0);
    Sample s=lookup(d,x,raised?y+cut:y,z,raised);
    if(s.weight>0.f && s.rise>0.f) {
        const float removed=fminf(cut,s.rise);
        s.cut=removed;
        // Keep a thin compressed skin. A grazing contact cannot expose
        // the ground under a thicker neighbouring sample.
        s.depth*=1.f-removed/fmaxf(.001f,s.rise);
        s.rise-=removed;
        s.dx-=.5f*t.scale*(read(1)-read(-1));
        s.dz-=.5f*t.scale*(read(TilePitch)-read(-TilePitch));
    }
    return s;
}

// Filter visibility rather than height across a discontinuity. A high roof
// shelters the ground, but cannot become part of its slope or curvature.
struct Terrain {float exposure, hollow;};
template<class Map>
ZENO_SNOW_FN Terrain terrain(const Map& map,float x,float y,float z,
                           float nx,float ny,float nz,
                           float windX,float windZ) {
    const float scale=map.scale;
    // Measure actual departures from the receiver plane. A sloping plane
    // must have zero curvature even on a coarse grid or in a crosswind.
    const float shiftX=.19f*windX,shiftZ=.19f*windZ;
    const float gx=(x-map.left)*scale,gz=(z-map.back)*scale;
    const int ix=int(floorf(gx-shiftX*scale+.5f));
    const int iz=int(floorf(gz-shiftZ*scale+.5f));
    if(ix<4 || iz<4 || ix>=map.side-4 || iz>=map.side-4)return {1.f,0.f};
    float sky=0.f,total=0.f,curve=0.f;
    const float invY=1.f/fmaxf(.22f,ny);
    for(int j=-2;j<=2;++j) {
        const float dz=iz+2*j-gz;
        const auto* row=map.heights+ix+(iz+2*j)*map.side;
        for(int i=-2;i<=2;++i) {
            const float dx=ix+2*i-gx;
            const float a=dx+shiftX*scale,b=dz+shiftZ*scale;
            const float w=fmaxf(0.f,1.f-.04f*(a*a+b*b));
            const float delta=row[2*i]-y+invY*(nx*dx+nz*dz)/scale;
            const float visible=1.f-smooth((delta-.095f)*6.f);
            const float weight=w*w;
            sky+=weight*visible;
            total+=weight;
            curve+=weight*visible*fminf(.06f,fmaxf(-.06f,delta));
        }
    }
    return {sky/total,curve/total};
}

template<class Field>
ZENO_SNOW_FN float depth(const Field& field,float wx,float wz,
                         float nx,float ny,float nz,Terrain t) {
    const float inv=1.f/sqrtf(.32f+field.windX*field.windX+field.windZ*field.windZ);
    const float windX=field.windX*inv,windZ=field.windZ*inv;
    if(t.exposure<=0.f || ny<=.22f)return 0.f;
    const float lee=nx*windX+nz*windZ;
    const float supply=field.snowCover-.39f+drift(wx,wz,windX,windZ,field.snowSeed)
                      +.23f*lee+3.6f*t.hollow;
    return .064f*fmaxf(0.f,supply)*smooth((ny-.22f)*1.9f)*
           smooth(6.f*field.snowCover)*smooth((t.exposure-.06f)*1.18f);
}
ZENO_SNOW_FN float layerRise(float supply,float depthScale,float scale,float rim,bool coatReceiver) {
  const float h=depthScale*supply;
  // Thin dust stays in the underlying material. The sheet intersects it
  // slightly at the transition so no coplanar surfaces compete for a hit.
  const float fine=Buried+(h-Buried)*smooth((h-.012f)/.012f)*smooth(rim);
  // At terrain scale a texel may span several clumps. Give the exposed
  // fringe to the continuous material, and reserve relief for deeper snow.
  // A signed depth avoids stretching a high sample across an entire dry
  // triangle when the camera switches to a coarser subdivision.
  // Standalone layers have no matching material on the receiver.
  const float fringe=coatReceiver ? smooth((1.f/scale-.0625f)*8.f) : 0.f;
  const float body=depthScale*(supply-.015f);
  const float bank=body<0.f ? fmaxf(-.022f,body)+Buried :
      Buried+(body-Buried)*smooth(body/.012f)*smooth(rim);
  return fine+fringe*(bank-fine);
}

template<class Point>
struct Contact {
  Point start,step;
  float invLength2, halfWidth,halfLength,fx,fz,tilt,pressure;
  int shape;
};

// A later pass through a ridge must still cut the snow. Keep the deepest
// compression or, outside all cuts, the highest bank. Order independent.
ZENO_SNOW_FN float combine(float a,float b) {
  return (a>0.f || b>0.f) ? fmaxf(a,b) : fminf(a,b);
}

// Depth is a maximum over swept contacts, not a sum over viewport frames.
// Work against the original deposit so a held foot cannot dig a deeper hole.
template<class Point>
ZENO_SNOW_FN float impression(const Contact<Point>& a,float x,float z,float ground,float rise,float filter) {
  const float px=x-a.start.x,pz=z-a.start.z;
  const float t=a.invLength2>0.f ?
      fminf(1.f,fmaxf(0.f,(px*a.step.x+pz*a.step.z)*a.invLength2)) : float(a.step.y<0.f);
  const float dx=px-t*a.step.x,dz=pz-t*a.step.z;
  const float across=fabsf(dx*a.fz-dz*a.fx),along=dx*a.fx+dz*a.fz;
  float bottom=a.start.y+t*a.step.y-ground;
  // Never project a contact under a bridge up onto its deck.
  if(bottom<-.04f || bottom>rise+fabsf(a.tilt)*a.halfLength)return 0.f;
  const float w=a.halfWidth,h=a.halfLength;
  float distance=0.f;
  if(a.shape==1 || a.shape==2) {
    const bool ball=a.shape==1;
    const float radius=ball?w:h;
    const float r2=along*along+(ball?across*across:0.f);
    // The ball pushes a fraction of the removed layer to the shoulders
    // of the track. Evaluate against the sphere/snow contact circle at
    // this point, so the ridge narrows as the ball leaves the snow.
    if(ball && bottom<rise && rise-bottom<radius) {
      const float push=rise-fmaxf(.002f,bottom);
      const float reach=sqrtf((rise-bottom)*(2.f*radius-(rise-bottom)));
      const float width=fminf(.56f*reach,.072f);
      const float gap=sqrtf(r2)-reach;
      if(gap>=0.f) {
        if(gap>=1.55f*width || push<=.001f || width<=.001f)return 0.f;
        const float fold=noise(14.f*x+7.f*z,14.f*z-7.f*x,71u);
        const float seam=noise(37.f*x-26.f*z,37.f*z+26.f*x,347u);
        const float q=gap/width;
        const float lobe=smooth(q*2.3f)*smooth((1.32f+.21f*fold-q)*1.27f);
        const float lift=fminf(.50f*push,.36f*width)*(.75f+.41f*fold+.32f*seam);
        // The inner shoulder must fit beneath the rolling surface.
        const float room=radius-sqrtf(fmaxf(0.f,radius*radius-r2))+bottom-rise;
        return -a.pressure*fmaxf(0.f,fminf(room,lobe*lift));
      }
    }
    if(r2>=radius*radius)return 0.f;
    bottom+=radius-sqrtf(radius*radius-r2);
    distance=ball?sqrtf(r2)-radius:across-w;
  } else {
    bottom+=a.tilt*along;
    float width=w,r=.14f*fminf(w,h);
    if(a.shape==0) {
      // A narrower heel, recessed arch and rounded toe, in sole space.
      const float q=along/h;
      const float arch=smooth(1.f-fabsf(q+.24f)*3.6f);
      width*=.82f+.18f*smooth(1.6f*(q+.35f))-.18f*arch;
      bottom+=arch*.018f+.006f*smooth((q-.72f)*4.f);
      r=fminf(width,h)*(q>0.f?.88f:.58f);
    }
    const float u=across-width+r,v=fabsf(along)-h+r;
    const float du=fmaxf(u,0.f),dv=fmaxf(v,0.f);
    distance=sqrtf(du*du+dv*dv)+fminf(0.f,fmaxf(u,v))-r;
  }
  const float edge=fmaxf(filter,fminf(.35f*w,.32f*rise));
  const float inside=smooth(.5f-.5f*distance/edge);
  return a.pressure*inside*fmaxf(0.f,rise-fmaxf(.002f,bottom));
}
#undef ZENO_SNOW_FN
} // namespace zeno_water_device::accumulation
