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

// Thaw thin deposits first. Keep the cut and its ridges proportional to
// the remaining layer so a deep print never opens a hole in melting snow.
ZENO_SNOW_FN float remaining(float supply,float melt) {
    // Retire the physical sheet while the continuous powder coat still
    // covers the receiver. Otherwise the last lifted triangle exposes bare
    // ground directly. Keep the transition continuous for thin deposits.
    const float body=fmaxf(supply-.012f,.35f*supply);
    return melt>0.f ? fmaxf(0.f,1.f-melt/fmaxf(body,1.e-8f)) : 1.f;
}
ZENO_SNOW_FN float thaw(float rise,float fraction) {
    return rise>Buried && fraction<1.f ? Buried+(rise-Buried)*fraction : rise;
}
ZENO_SNOW_FN float reliefFraction(float initial,float rise) {
    return initial>0.f ? fmaxf(0.f,rise)/initial : 0.f;
}

// Filter on one support surface. Compare the hit to the tangent plane at
// each tap. A steep plane can span several texels vertically, while a step
// of the same height must not join two unrelated surfaces.
template<class Deposit>
ZENO_SNOW_FN Sample lookup(const Deposit& d,float x,float y,float z,bool raised=false,
                          float melt=0.f,float cut=0.f,float* fractionOut=nullptr) {
    const float gx=(x-d.left)*d.scale,gz=(z-d.back)*d.scale;
    Sample s{Buried,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float remainingWeight=0.f;
    if(!(gx>=0.f && gz>=0.f && gx<d.side-1 && gz<d.side-1))return s;
    const int ix=int(gx),iz=int(gz);
    const float u=gx-ix,v=gz-iz;
    const auto* p=d.layer+iz*d.side+ix;
    for(int j=0;j<2;++j)for(int i=0;i<2;++i) {
        const auto a=p[j*d.side+i];
        const float dx=a.dx/SlopeUnits,dz=a.dz/SlopeUnits;
        const float h=a.height+(dx*(u-i)+dz*(v-j))/d.scale;
        const float supply=a.depth/DepthUnits;
        const float fraction=remaining(supply,melt);
        const float initial=a.rise/RiseUnits;
        const float rise=thaw(initial,fraction);
        const float relief=fractionOut?reliefFraction(initial,rise):0.f;
        const float error=fabsf(y-h-(raised?rise-cut*relief:0.f));
        const float tap=(i?u:1.f-u)*(j?v:1.f-v);
        const float tolerance=.012f+.55f/d.scale;
        const float w=tap*smooth(2.f-error/tolerance);
        s.shelter+=tap*smooth((h-y)/tolerance-1.f);
        s.rise+=w*(rise-Buried);
        s.depth+=w*fmaxf(0.f,supply-melt);
        s.dx+=w*(a.skinX/SlopeUnits+(1.f-fraction)*(dx-a.skinX/SlopeUnits));
        s.dz+=w*(a.skinZ/SlopeUnits+(1.f-fraction)*(dz-a.skinZ/SlopeUnits));
        if(fractionOut)remainingWeight+=w*relief;
        s.height+=w*h;
        s.weight+=w;
    }
    // Uncovered taps taper the relief into the support. Preserve the
    // deposited depth and normal up to the edge of the actual receiver.
    if(s.weight>0.f) {
        const float inv=1.f/s.weight;
        s.depth*=inv*(1.f-s.shelter); s.dx*=inv; s.dz*=inv; s.height*=inv;
        if(fractionOut)*fractionOut=remainingWeight*inv;
    }
    return s;
}

constexpr int TileCells=64, TilePitch=TileCells+3;
constexpr float CutUnits=RiseUnits;

ZENO_SNOW_FN float recover(float cut,float fill) {
    return copysignf(fmaxf(0.f,fabsf(cut)-fill),cut);
}

// Apply the same physical cut to the sampled geometry and the coat. A ray
// hitting the compressed sheet must test support against its original height.
template<class Deposit>
ZENO_SNOW_FN Sample surfaceSample(const Deposit& d,float x,float y,float z,bool raised=false) {
    const auto& t=d.tracks;
    if(!t.tiles)return lookup(d,x,y,z,raised,t.melt);
    const float u=(x-t.left)*t.scale,v=(z-t.back)*t.scale;
    if(!(u>=0 && v>=0 && u<t.width*TileCells && v<t.height*TileCells))
        return lookup(d,x,y,z,raised,t.melt);
    const int ix=int(u),iz=int(v);
    const int tile=t.tiles[(iz/TileCells)*t.width+ix/TileCells];
    if(!tile)return lookup(d,x,y,z,raised,t.melt);
    const auto* data=t.cuts+(tile-1)*TilePitch*TilePitch+
        (1+iz%TileCells)*TilePitch+1+ix%TileCells;
    const float a=u-ix,b=v-iz;
    // Remove the settled depth before interpolation, including the halo
    // for centred differences. Untouched tiles never need a time-step pass.
    const float fill=t.epochs ? float(t.refill-t.epochs[tile-1]) : 0.f;
    auto read=[&](int i) {
        const auto* p=data+i;
        auto tap=[&](int k){return fill>0.f ? recover(p[k],fill) : float(p[k]);};
        return ((1-b)*((1-a)*tap(0)+a*tap(1))+b*((1-a)*tap(TilePitch)+a*tap(TilePitch+1)))/CutUnits;
    };
    const float cut=read(0);
    float fraction=1.f;
    Sample s=t.melt>0.f ? lookup(d,x,y,z,raised,t.melt,cut,&fraction)
                        : lookup(d,x,raised?y+cut:y,z,raised);
    if(s.weight>0.f && s.rise>0.f) {
        const float removed=fminf(cut*fraction,s.rise);
        s.cut=removed;
        // Keep a thin compressed skin. A grazing contact cannot expose
        // the ground under a thicker neighbouring sample.
        s.depth*=1.f-removed/fmaxf(.001f,s.rise);
        s.rise-=removed;
        s.dx-=.5f*t.scale*fraction*(read(1)-read(-1));
        s.dz-=.5f*t.scale*fraction*(read(TilePitch)-read(-TilePitch));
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

constexpr short MissingHeight=32767;
struct Relief {
  const short* samples=nullptr;
  int columns=0,rows=0;
};
// Do not interpolate empty space as a deep recess. Filter the footprint
// separately from the height, including at the wrap on the bottom of a tire.
ZENO_SNOW_FN float profileHeight(Relief m,float u,float v,bool wheel,float& coverage) {
  coverage=0.f;
  if(u<0.f || u>1.f || (!wheel && (v<0.f || v>1.f)))return 0.f;
  if(wheel)v-=floorf(v);
  const float x=u*m.columns-.5f,y=v*m.rows-.5f;
  const int i=int(floorf(x)),j=int(floorf(y));
  const float a=x-i,b=y-j;
  float h=0.f;
  for(int k=0;k<2;++k) {
    int row=j+k;
    if(row<0 || row>=m.rows) {
      if(!wheel)continue;
      row=row<0?m.rows-1:0;
    }
    for(int l=0;l<2;++l) {
      if(unsigned(i+l)>=unsigned(m.columns))continue;
      const short sample=m.samples[row*m.columns+i+l];
      if(sample==MissingHeight)continue;
      const float weight=(k?b:1.f-b)*(l?a:1.f-a);
      h+=weight*sample;
      coverage+=weight;
    }
  }
  return h/(RiseUnits*fmaxf(.00001f,coverage));
}

template<class Point>
struct Contact {
  Point start,step;
  float invLength2, halfWidth,halfLength,fx,fz,tilt,pressure;
  int shape;
  Relief relief{};
  float roll=0.f;
  unsigned pressed=0;
};

// A later pass through a ridge must still cut the snow. Keep the deepest
// compression or, outside all cuts, the highest bank. Order independent.
ZENO_SNOW_FN float combine(float a,float b) {
  return (a>0.f || b>0.f) ? fmaxf(a,b) : fminf(a,b);
}

// Resolve overlapping presses at the last contact with this *sample*.
// Neighbouring tiles can have different epochs. Picking the winning sign
// at tile time instead could resurrect a buried ridge on just one side.
struct TimedRelief {
  unsigned last=0,cutEnd=0,bankEnd=0;
  ZENO_SNOW_FN void add(float raw,unsigned pressed) {
    const unsigned units=unsigned(fabsf(raw)*CutUnits+.5f);
    if(!units)return;
    last=last>pressed?last:pressed;
    auto& end=raw>0.f?cutEnd:bankEnd;
    const unsigned limit=pressed+units;
    end=end>limit?end:limit;
  }
  ZENO_SNOW_FN float at(unsigned now,float room) const {
    if(cutEnd>last)return cutEnd>now?float(cutEnd-now)/CutUnits:0.f;
    if(bankEnd<=last)return 0.f;
    return -recover(fminf(room,float(bankEnd-last)/CutUnits),float(now-last)/CutUnits);
  }
};

// A compressed edge has a shoulder on both sides of the contact line.
// Use the same outer bound when binning the sweep into the sparse map.
#if defined(__CUDACC__) && !defined(__CUDACC_RTC__)
__host__
#endif
ZENO_SNOW_FN float wheelShoulder(float halfWidth) {
  return fminf(.025f,.2f*halfWidth);
}

// Negative cuts are loose snow outside the compressed footprint. Keep the
// break-up fixed in receiver coordinates, including where sweeps overlap.
constexpr float BankReach=.060f;
ZENO_SNOW_FN float bank(float x,float z,float gap,float push,float width,float* room) {
  // Limit every overlapping lip, including the bank from an earlier step.
  // Otherwise the deepest cut wins abruptly at a heel/toe intersection.
  if(room)*room=fminf(*room,1.25f*gap);
  if(push<=.002f || gap<=0.f || gap>=BankReach)return 0.f;
  const float reach=fminf(BankReach,fminf(.58f*width,1.1f*push));
  if(gap>=reach)return 0.f;
  const float fold=noise(12.f*x+8.f*z,12.f*z-8.f*x,151u);
  const float crust=noise(34.f*x-21.f*z,34.f*z+21.f*x,853u);
  const float q=gap/reach;
  const float lobe=smooth(q*3.5f)*smooth((.88f+.12f*fold-q)*1.8f);
  return -lobe*reach*(.32f+.15f*fold+.11f*crust);
}

// Depth is a maximum over swept contacts, not a sum over viewport frames.
// Work against the original deposit so a held foot cannot dig a deeper hole.
template<class Point>
ZENO_SNOW_FN float impression(const Contact<Point>& a,float x,float z,float ground,float rise,float filter,
                              float* room=nullptr) {
  const float px=x-a.start.x,pz=z-a.start.z;
  const float t=a.invLength2>0.f ?
      fminf(1.f,fmaxf(0.f,(px*a.step.x+pz*a.step.z)*a.invLength2)) : float(a.step.y<0.f);
  const float dx=px-t*a.step.x,dz=pz-t*a.step.z;
  const float lateral=dx*a.fz-dz*a.fx,across=fabsf(lateral),along=dx*a.fx+dz*a.fz;
  float bottom=a.start.y+t*a.step.y-ground;
  // Never project a contact under a bridge up onto its deck.
  if(bottom<-.04f)return 0.f;
  const float w=a.halfWidth,h=a.halfLength;
  if(a.relief.samples) {
    const float shoulder=a.shape==2 ? fminf(wheelShoulder(w),.4f*rise) : 0.f;
    if(across>w+shoulder+BankReach || fabsf(along)>h+BankReach)return 0.f;
    const float u=.5f+.5f*lateral/w;
    float coverage;
    if(a.shape==2) {
      // Evaluate a continuous roll even if one frame spans several lugs.
      // Clamp the contact to the circular end caps outside the sweep.
      if(fabsf(along)>=h)return 0.f;
      const float advance=t*(a.step.x*a.fx+a.step.z*a.fz);
      const float angle=a.roll+advance/h+asinf(along/h);
      const float inset=.5f/a.relief.columns;
      const float r=h-profileHeight(a.relief,fminf(1.f-inset,fmaxf(inset,u)),
                                    angle*.15915494309f,true,coverage);
      if(r<=fabsf(along))return 0.f;
      bottom+=h-sqrtf(fmaxf(0.f,r*r-along*along));
      if(across>=w+shoulder || bottom>=rise)
        return a.pressure*coverage*bank(x,z,fmaxf(across-w-shoulder,bottom-rise),
                                        rise-fmaxf(.002f,bottom),w,room);
      coverage*=smooth((w+shoulder-across)/fmaxf(filter,2.f*shoulder));
    } else {
      // Undo the pitched sole's projection. A point on a recessed part
      // moves forward by its local height times sin(pitch).
      const float sec=sqrtf(1.f+a.tilt*a.tilt);
      const float soleZ=along*sec;
      if(bottom+a.tilt*along>rise+BankReach*2.f*sec)return 0.f;
      // bakeProfile bounds the slope of the outsole wall to 2:1.
      // Continue that wall beyond the texture margin for the loose lip.
      const float ex=w-w/a.relief.columns,ez=h-h/a.relief.rows;
      const float sx=fminf(ex,fmaxf(-ex,lateral));
      float sz=fminf(ez,fmaxf(-ez,soleZ));
      const float su=.5f+.5f*sx/w;
      float y=profileHeight(a.relief,su,.5f+.5f*sz/h,false,coverage);
      float projected=soleZ;
      if(a.tilt!=0.f && coverage>0.f) {
        projected-=y*a.tilt;
        sz=fminf(ez,fmaxf(-ez,projected));
        y=profileHeight(a.relief,su,.5f+.5f*sz/h,false,coverage);
      }
      const float base=bottom+a.tilt*along;
      bottom=base+y*sec;
      const float outside=fmaxf(fabsf(lateral-sx),fabsf(projected-sz));
      if(bottom>=rise || outside>0.f) {
        const float gap=.5f*fmaxf(0.f,bottom-rise)/sec+outside;
        return a.pressure*coverage*bank(x,z,gap,rise-fmaxf(.002f,base),w,room);
      }
    }
    return a.pressure*coverage*fmaxf(0.f,rise-fmaxf(.002f,bottom));
  }
  if(bottom>rise+fabsf(a.tilt)*a.halfLength)return 0.f;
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
        const float clearance=radius-sqrtf(fmaxf(0.f,radius*radius-r2))+bottom-rise;
        if(room)*room=fminf(*room,fmaxf(0.f,clearance));
        return -a.pressure*fmaxf(0.f,fminf(clearance,lobe*lift));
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
  if(distance>=edge && a.shape!=1)
    return a.pressure*bank(x,z,distance-edge,rise-fmaxf(.002f,bottom),w,room);
  const float inside=smooth(.5f-.5f*distance/edge);
  return a.pressure*inside*fmaxf(0.f,rise-fmaxf(.002f,bottom));
}
#undef ZENO_SNOW_FN
} // namespace zeno_water_device::accumulation
