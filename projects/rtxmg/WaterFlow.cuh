#pragma once
#include "WaterDevice.h"
#include "WaterSettings.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace zeno::water::flow {
using namespace zeno_water_device;

// One local interaction domain per surface. Velocities, particles and old
// crests stay in water coordinates, even if the tracking source turns.
constexpr int N=FlowSize, pixels=N*N, capacity=131072;
constexpr size_t outputBytes=pixels*sizeof(float4);
struct Particle {
    float x,z,y,life; // y relative to the surface, negative for submerged air
    float vx,vz,vy,weight; // At y=0, negative vy encodes remaining crest transport time.
};
struct Waves {
    float2 gravity[2][pixels]; // radiated height and vertical velocity
    float4 state[2][pixels]; // height, two current components, entrained air
};
struct Whitewater {
    uint2 density[pixels];
    Particle drops[capacity];
};
struct Storage { Waves waves; Whitewater white; };
struct Frame {
    float time,cell,x,z;
    unsigned count,mask,anchor,flipEnabled;
    float scattering;
    WakeConditions conditions;
    Wake wakes[MaxWakes];
    Waterline shape[MaxWakes];
    FoamSources sources[MaxWakes];
    HullProfile profiles[MaxWakes];
    float feedback;
    float depth;
    float chop;
};
struct Hull {
    float x,z,fx,fz,speed,turn,beam,length,draft,foam,jet;
    float wavelength;
    Waterline shape;
    float stern,bow,contact;
    float planing,pressureCenter;
    float4 motion[HullProfile::count]; // lateral centre, tip, half-width, lateral velocity
    FoamSources sources;
};
struct Forces {
    Hull hulls[MaxWakes];
    int count;
    float x,z,cell,time,dt,breakerGain,depth;
    float driftX,driftZ; // Displacement of the local water frame in one substep
    WakeRates rates;
};

}
#include "WaterFlip.cuh"
namespace zeno::water::flow {

inline float spacing(const Settings& s) {
    float span=24.f;
    for(const auto& w:s.wakes)
        if(w.amplitude>0.f && w.impulseDuration==0.f)
            span=std::max(span,std::min(128.f,std::max(2.f*w.length,4.f*w.hullLength)));
    return span/N;
}

__device__ inline float bell(float x) {return __expf(-x*x);}
__device__ inline float bounded(float x,float r){return fminf(r,fmaxf(-r,x));}

// Flow is expressed in the moving hull's horizontal basis. The effective
// draft drives surface pressure, while the source amplitude stays a gain.
inline void wetHull(Hull& h,const Waterline& prev,float t) {
    if(h.bow>h.stern)return; // The animated cage has its own cross sections.
    auto& s=h.shape;
    if(s.volume>=0.f && prev.volume>=0.f) {
        auto lerp=[t](float a,float b){return a+(b-a)*t;};
        s.stern=lerp(prev.stern,s.stern);s.bow=lerp(prev.bow,s.bow);
        for(int i=0;i<2*Waterline::stations;++i)s.edge[i]=lerp(prev.edge[i],s.edge[i]);
        s.volume=lerp(prev.volume,s.volume);s.area=lerp(prev.area,s.area);
        s.center=lerp(prev.center,s.center);s.trim=lerp(prev.trim,s.trim);
    }
    const float length=h.length;
    const float fr=h.speed/std::sqrt(9.81f*length);
    // Spread the lift transition over a range of speeds. At speed a
    // positive trim shifts the centre of pressure towards the transom.
    const float u=std::clamp((fr-.32f)/.77f+1.4f*s.trim,0.f,1.f);
    h.planing=u*u*(3.f-2.f*u);
    const float span=s.bow>s.stern?s.bow-s.stern:length;
    const float mid=.5f*(s.stern+s.bow);
    float balance=0.f;
    if(s.volume>=0.f) {
        const float waterplane=std::max(.08f*length*h.beam,s.area);
        const float immersion=s.volume/waterplane;
        const float cover=std::clamp(s.area/(length*h.beam),0.f,1.f);
        const float displacement=std::min(2.f,immersion/(.225f*h.beam));
        const float load=std::sqrt(cover*(1.4f*displacement+.52f*h.planing));
        h.draft*=std::min(1.8f,load);
        balance=std::clamp((s.center-mid)/span,-.25f,.25f);
    }
    h.pressureCenter=std::clamp(balance-.14f*h.planing-.7f*s.trim,-.34f,.24f);
}

// Local coordinates are lateral and longitudinal metres. Smooth at
// subcell scale so that a translating hull has no staircase in its forcing.
__device__ inline float2 section(const Hull& w,float along) {
    const auto& p=w.shape;
    if(p.bow>p.stern) {
        const float t=__saturatef((along-p.stern)/(p.bow-p.stern));
        const float x=fminf(Waterline::stations-1.f,fmaxf(0.f,t*Waterline::stations-.5f));
        const int i=min(int(x),Waterline::stations-2);
        const auto* a=p.edge+2*i;
        return make_float2(a[0]+(x-i)*(a[2]-a[0]),a[1]+(x-i)*(a[3]-a[1]));
    }
    const float t=__saturatef(.5f-along/w.length);
    const float width=w.beam*(.07f+.43f*__saturatef(4.f*t*(1.f-t)+.88f*t*w.jet));
    return make_float2(-width,width);
}

// Launch at a station on the actual wet length. Positive trim moves
// the point of entry aft.
__device__ inline float stationZ(const Hull& w,float t) {
    return w.shape.bow>w.shape.stern?w.shape.stern+t*(w.shape.bow-w.shape.stern):(t-.5f)*w.length;
}
__device__ inline float entryZ(const Hull& w) {
    return stationZ(w,.85f+.48f*w.pressureCenter);
}
__device__ inline float aeration(const Hull& w) {
    const float speed=__saturatef((w.speed*rsqrtf(9.81f*w.beam)-.38f)*.9f);
    return __saturatef(14.f*w.draft/w.beam)*speed*speed*(3.f-2.f*speed);
}
}

namespace zeno::water::flow {
static_assert(sizeof(Forces)<=4096,"Keep launch arguments portable");
// A submerged cross-section transmits less pressure to the surface as
// the clearance increases. Resolve a narrow contact over at least one cell.
__device__ inline float4 envelope(const Hull& w,float along) {
    constexpr int n=HullProfile::count;
    const float u=fminf(n-1.f,fmaxf(0.f,(along-w.stern)*(n/(w.bow-w.stern))-.5f));
    const int j=min(int(u),n-2);
    const float t=u-j;
    const auto a=w.motion[j],b=w.motion[j+1];
    return make_float4(a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z),a.w+t*(b.w-a.w));
}
__device__ inline float surfaceWeight(float top,float beam) {
    return __expf(fminf(0.f,top)/fmaxf(.04f,.52f*beam));
}
__device__ inline float exposure(float top,float beam) {
    const float t=__saturatef(.5f+top/fmaxf(.06f,.48f*beam));
    return t*t*(3.f-2.f*t);
}
} // namespace zeno::water::flow

#include "WaterAiry.cuh"
namespace zeno::water::flow {

// Linear gravity waves with a dissipative stencil. dt is bounded by the
// smallest supported cell. Currents also transport their vorticity and air.
static __global__ void integrate(const float4* src,float4* dst,int sx,int sz,Forces f) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int u=i+sx,v=j+sz;
    const int id=j*N+i;
    if(u<1 || v<1 || u>=N-1 || v>=N-1) {dst[id]={};return;}
    const auto* p=src+v*N+u;
    const auto l=p[-1],r=p[1],b=p[-N],t=p[N],m=p[0];
    const float dt=f.dt,k=dt/f.cell;
    const float diff=.58f*k;
    const float ax=bounded(.5f*k*m.y,.17f),az=bounded(.5f*k*m.z,.17f);
    auto transport=[&](float c,float left,float right,float down,float up) {
        return c+fmaxf(diff,fabsf(ax))*(left+right-2.f*c)+ax*(left-right)
                +fmaxf(diff,fabsf(az))*(down+up-2.f*c)+az*(down-up);
    };
    float h=m.x+diff*(l.x+r.x+b.x+t.x-4.f*m.x)-.16f*k*(r.y-l.y+t.z-b.z);
    float vx=transport(m.y,l.y,r.y,b.y,t.y)-4.905f*k*(r.x-l.x);
    float vz=transport(m.z,l.z,r.z,b.z,t.z)-4.905f*k*(t.x-b.x);
    float air=transport(m.w,l.w,r.w,b.w,t.w)*(1.f-.66f*dt*f.rates.bubbleDecay);
    const float x=f.x+i*f.cell,z=f.z+j*f.cell;
    for(int n=0;n<f.count;++n) {
        const auto& w=f.hulls[n];
        const float X=x-w.x,Z=z-w.z;
        const float a=-X*w.fx-Z*w.fz,q=(X*w.fz-Z*w.fx)/w.beam;
        if(w.bow>w.stern) {
            const float along=-a;
            if(along<w.stern || along>w.bow)continue;
            const auto p=envelope(w,along);
            const float span=fmaxf(1.25f*f.cell,p.z-.42f*fminf(0.f,p.y));
            const float s=(q*w.beam-p.x)/span;
            if(fabsf(s)>3.f)continue;
            const float t=(along-w.stern)/(w.bow-w.stern);
            const float mask=surfaceWeight(p.y,w.beam)*__saturatef(12.f*t*(1.f-t))*bell(s);
            const float fin=exposure(p.y,w.beam);
            const float relative=p.w-(vx*w.fz-vz*w.fx);
            const float drive=dt*mask*fminf(1.f,6.f*w.draft/w.beam);
            // The broad side of the tail accelerates liquid laterally.
            // Its alternating impulses leave a pair of shear layers behind.
            const float impulse=drive*(14.f*relative+7.f*fin*s*w.speed);
            vx+=w.fz*impulse;vz-=w.fx*impulse;
            h+=drive*(.32f*relative*s+.24f*w.speed*fin*(2.f*s*s-1.f));
            air+=dt*mask*w.foam*w.sources.hull*(.7f*fin*w.speed+fabsf(relative)*.38f);
            continue;
        }
        const bool shaped=w.shape.bow>w.shape.stern;
        const float span=shaped?w.shape.bow-w.shape.stern:w.length;
        const float station=shaped?(a+w.shape.bow)/span:a/w.length+.5f;
        if(station<-.17f || a>.5f*w.length+2.5f*w.beam || fabsf(q)>1.6f)continue;

        // The volume swept through each cross section raises
        // the bow wave, then draws down the free surface behind the stern.
        const auto edges=section(w,-a);
        const float halfBeam=fmaxf(.04f,.5f*(edges.y-edges.x)/w.beam);
        const float wet=bell((q-.5f*(edges.x+edges.y)/w.beam)/halfBeam);
        const float entry=bell((station-.15f+.48f*w.pressureCenter)*6.f);
        const float exit=bell((station-.92f)*7.f);
        const float shove=w.draft*w.speed*dt/fmaxf(.42f*w.length,span);
        h+=shove*wet*(entry-1.16f*exit);
        float side=shove*(9.f*entry-4.f*exit)*q*wet/halfBeam;
        float along=shove*wet*(1.7f*entry-.6f*exit);
        const float edge=bell((fabsf(q-.5f*(edges.x+edges.y)/w.beam)-halfBeam)*7.f);
        const float shoulder=bell((station-.64f)*3.3f);
        air+=dt*w.foam*w.speed*edge*aeration(w)*(.85f*entry*w.sources.bow+.34f*shoulder*w.sources.hull);
        // A propeller drives a stern jet with two counter-rotating shear
        // layers. Shed alternating vortices into the current, then leave
        // them to advect in the grid. The outside of a turn gets more wash.
        const float aft=(a+(shaped?w.shape.stern:-.5f*w.length))/w.beam;
        if(w.jet>0.f && aft>-.55f) {
            const float swirl=__sinf(8.f*f.time+2.f*aft);
            const float lane=q-.12f*swirl-.16f*w.turn;
            const float jet=bell((aft-.28f)*1.7f)*bell(lane*3.5f);
            const float impulse=dt*w.speed*__saturatef(12.f*w.draft/w.beam);
            const float pulse=__sinf(18.f*f.time-5.f*aft+6.f*lane);
            along-=(1.65f+.6f*pulse)*impulse*jet;
            side+=impulse*jet*(3.1f*lane+.8f*swirl+.8f*w.turn);
            // Pressure fluctuations shed short waves into the prop wash.
            // Keep their phase in simulation time as the hull changes speed.
            h+=w.draft*impulse*jet*(.72f*pulse+.5f*__sinf(9.f*lane-15.f*f.time))/w.beam;
            for(int sign=-1;sign<=1;sign+=2) {
                const float da=aft-.46f-.17f*sign*swirl,dq=lane-sign*.36f;
                const float curl=sign*impulse*5.1f*__expf(-5.f*da*da-14.f*dq*dq);
                along+=curl*dq;
                side+=curl*da;
            }
            // The jet entrains air along the shear layers. Avoid a solid
            // streak of foam down its centreline.
            const float shear=bell(5.2f*(fabsf(lane)-.29f));
            const float wash=w.speed*rsqrtf(w.speed*w.speed+3.f*9.81f*w.beam);
            air+=impulse*w.foam*w.sources.propeller*wash*
                 ((.54f+.16f*pulse)*jet+(.55f-.31f*w.planing)*shear*bell(1.9f*(aft-.31f))*(1.f+.53f*pulse));
        }
        vx+=w.fx*along+w.fz*side;
        vz+=w.fz*along-w.fx*side;
    }
    const int edge=min(min(i,N-1-i),min(j,N-1-j));
    const float absorb=__saturatef(edge/20.f);
    const float loss=1.f-.22f*(1.f-absorb);
    dst[id]=make_float4(loss*(1.f-.55f*dt)*bounded(h,.38f),loss*(1.f-.68f*dt)*bounded(vx,1.6f),
                        loss*(1.f-.68f*dt)*bounded(vz,1.6f),loss*__saturatef(air));
}

__device__ inline float rand01(unsigned& state) {
    state=state*747796405u+2891336453u;
    unsigned x=((state>>((state>>28u)+4u))^state)*277803737u;
    return float((x^(x>>22u))>>8)*5.96046448e-8f;
}

__device__ inline Particle emit(const Hull& w,unsigned seed,float dt,float time) {
    // Keep the familiar cage response. Boat aeration depends on beam
    // and remains sensitive to speed even past the onset of planing.
    const float speed=w.bow>w.stern?__saturatef(w.speed*.18f):
        w.speed*rsqrtf(w.speed*w.speed+1.5f*9.81f*w.beam);
    if(w.foam<=0.f || speed<=0.f)return {};
    const float side=rand01(seed)<.5f?-1.f:1.f;
    if(w.bow>w.stern) {
        const bool cut=rand01(seed)<.55f;
        const float length=w.bow-w.stern;
        const float z=cut?w.contact+.18f*length*(rand01(seed)-.5f):
            w.stern+length*(.025f+.255f*rand01(seed));
        const auto q=envelope(w,z);
        const float fin=exposure(q.y,w.beam);
        const float surge=__saturatef(.3f*fabsf(q.w));
        const float strength=w.foam*w.sources.hull*speed*speed*surfaceWeight(q.y,w.beam)*(.045f+.67f*fin+.36f*surge);
        if(strength<.0005f)return {};
        const float x=q.x+side*(q.z+w.beam*(.06f+.19f*rand01(seed)));
        const float drift=q.w*.48f+side*w.speed*(.04f+.12f*fin)*rand01(seed);
        const float depth=fminf(0.f,q.y)-.055f*rand01(seed);
        const bool airborne=rand01(seed)<.09f*fin*(.3f+surge);
        return {w.x+w.fx*z+w.fz*x,w.z+w.fz*z-w.fx*x,airborne?0.f:depth,
            1.2f+rand01(seed)*1.9f,.11f*w.speed*w.fx+w.fz*drift,
            .11f*w.speed*w.fz-w.fx*drift,airborne?.8f+surge:.18f,strength};
    }
    // A bow breaker propagates through the liquid faster than a parcel
    // drifts. Carry the front in world space, then release the aerated
    // parcels into the local flow at different times behind the lip.
    const float froude=w.speed*rsqrtf(9.81f*w.length);
    const float wet=aeration(w);
    const float drive=wet*__saturatef((froude-.26f)*1.9f);
    if(rand01(seed)<.68f*drive) {
        const bool bow=rand01(seed)<.78f;
        const float jitter=rand01(seed)+rand01(seed)-1.f;
        const float gain=bow?w.sources.bow:w.sources.hull;
        if(gain<=0.f)return {};
        const float forward=(bow?entryZ(w):stationZ(w,.06f))+dt*(.5f-rand01(seed))*w.speed;
        const auto edges=section(w,forward);
        const float beam=side>0.f?edges.y:-edges.x;
        const float reach=__saturatef((beam/w.beam)*2.f);
        const float spread=side*(beam+(.068f+.12f*jitter)*w.beam);
        const float group=fminf(.32f*w.speed,.268f*sqrtf(9.81f*w.length));
        const float u=rand01(seed);
        // Neighboring parcels leave together as a breaking crest. Vary
        // lateral speed and entrained air by the passage of each surge.
        const float phase=time*sqrtf(9.81f/w.beam);
        const float surge=.62f*__sinf(8.3f*phase+side)+.38f*__sinf(15.4f*phase-2.f*side);
        const float drift=side*group*(bow?.76f+.28f*reach:.19f)*
                          (.96f+.097f*jitter+.105f*side*w.turn+.126f*surge);
        const float along=(bow?.052f:-.09f)*w.speed;
        const float duration=(bow?2.85f:1.6f)*(.12f+.88f*u);
        const float mass=gain*w.foam*speed*(.42f+.58f*reach)*(.75f+rand01(seed))*(bow?2.9f+1.03f*surge:.67f);
        return {w.x+w.fx*forward+w.fz*spread,w.z+w.fz*forward-w.fx*spread,0.f,
                duration+.52f+1.14f*rand01(seed),w.fx*along+w.fz*drift,
                w.fz*along-w.fx*drift,-duration,mass};
    }
    const float r=rand01(seed),r2=rand01(seed);
    const bool jet=w.jet && r<.61f;
    const bool rail=!jet && r2<.63f;
    // Keep source selection independent of the gains so muting one
    // channel cannot redirect its particle budget to another.
    const float gain=jet?w.sources.propeller:w.sources.hull*wet;
    if(gain<=0.f)return {};
    const float z=jet?stationZ(w,0.f)-rand01(seed)*.32f*w.beam:
        stationZ(w,rail?.12f+.62f*rand01(seed):.12f*rand01(seed));
    const auto edge=section(w,z);
    const float spread=jet?w.beam*(.07f*side+.18f*(rand01(seed)+rand01(seed)-1.f)):
        (side>0.f?edge.y:edge.x)+side*w.beam*(.02f+.1f*rand01(seed));
    const float outer=__saturatef(.5f+side*w.turn*.5f);
    const float vx=w.speed*(jet?-.13f-.34f*rand01(seed):.04f+.22f*rand01(seed));
    const float vz=w.speed*side*(jet?.084f*rand01(seed):(.015f+.14f*rand01(seed))*
                                  (.6f+.9f*outer)*fminf(1.f,w.beam));
    const float air=rand01(seed);
    const float y=air<(jet?.72f:.16f)?-(jet?.33f:.18f)*rand01(seed):0.f;
    const float vy=y<0.f?.10f+.24f*rand01(seed):air>.93f?speed*(.4f+rand01(seed)):0.f;
    const float strength=gain*w.foam*speed*speed*(jet?.65f:.42f)*(.5f+rand01(seed));
    const float forward=z+dt*(.5f-rand01(seed))*w.speed;
    const float lifetime=jet?5.f+5.5f*rand01(seed):(1.6f+2.5f*rand01(seed))*fminf(1.f,w.beam);
    return {w.x+w.fx*forward+w.fz*spread,w.z+w.fz*forward-w.fx*spread,
        y,lifetime,w.fx*vx+w.fz*vz,w.fz*vx-w.fx*vz,vy,strength};
}

}
#include "WaterWetFoam.cuh"
namespace zeno::water::flow {

// Fixed slots cap both storage and work. Splats use integer sums, so the
// result does not depend on the order in which warps reach a crowded cell.
static __global__ void advect(Particle* particles,const float4* field,const float2* wave,
                              const int4* moments,uint2* bins,int4* reaction,
                              Forces f,unsigned first,unsigned births,unsigned sequence,bool draw) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned slot=(id-first)&(capacity-1);
    auto p=particles[id];
    if(slot<births)p=emit(f.hulls[slot%f.count],sequence+slot,f.dt,f.time);
    if(p.life<=0.f) {if(slot<births)particles[id]={};return;}
    const float u=(p.x-f.x)/f.cell,v=(p.z-f.z)/f.cell;
    if(!(u>=1.f && u<N-2 && v>=1.f && v<N-2)) {particles[id]={};return;}
    const int i=int(u),j=int(v),index=j*N+i;
    const float a=u-i,b=v-j;
    const float4 l=field[index],r=field[index+1],s=field[index+N],t=field[index+N+1];
    const float dx=(1-b)*((1-a)*l.y+a*r.y)+b*((1-a)*s.y+a*t.y);
    const float dz=(1-b)*((1-a)*l.z+a*r.z)+b*((1-a)*s.z+a*t.z);
    const auto* w=wave+index;
    const float sx=((1-b)*(r.x-l.x+w[1].x-w[0].x)+b*(t.x-s.x+w[N+1].x-w[N].x))/f.cell;
    const float sz=((1-a)*(s.x-l.x+w[N].x-w[0].x)+a*(t.x-r.x+w[N+1].x-w[1].x))/f.cell;
    const bool submerged=p.y<0.f;
    const auto impulse=guideParcel(p,id,dx,dz,sx,sz,moments+index,a,b,f);
    if(reaction && submerged)
        scatterDrag(reaction,index,a,b,fminf(6.f,p.weight)*__saturatef(p.life),impulse);
    // Bin in the same water frame as the liquid. Only the stored position
    // moves with the current. Relative velocities still drive bubble drag.
    p.x+=f.driftX;p.z+=f.driftZ;
    particles[id]=p;
    if(!draw || p.y>.035f)return;
    const float du=(p.x-(f.x+f.driftX))/f.cell,dv=(p.z-(f.z+f.driftZ))/f.cell;
    if(!(du>=0 && dv>=0 && du<N-1 && dv<N-1))return;
    const float mass=4096.f*p.weight*__saturatef(p.life)*__saturatef(1.f-p.y*28.f);
    const int base=int(dv)*N+int(du);
    const float h=du-int(du),vfrac=dv-int(dv);
    auto deposit=[&](int idx,float w) {
        atomicAdd(p.y<0.f?&bins[idx].y:&bins[idx].x,unsigned(mass*w+.5f));
    };
    deposit(base,(1-h)*(1-vfrac));deposit(base+1,h*(1-vfrac));
    deposit(base+N,(1-h)*vfrac);deposit(base+N+1,h*vfrac);
}

static __global__ void publish(const float4* state,const float2* gravity,const uint2* bins,float4* cells,float cell) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int id=j*N+i;
    const int edge=min(min(i,N-1-i),min(j,N-1-j));
    if(edge<1){cells[id]={};return;}
    const float fade=__saturatef((edge-2)/32.f);
    const auto* p=state+id;
    const auto m=*p;
    const float scale=.5f*fade/cell;
    const auto* w=gravity+id;
    const float height=fade*(m.x+w->x);
    const float dx=scale*((p[1].x-p[-1].x)+(w[1].x-w[-1].x));
    const float dz=scale*((p[N].x-p[-N].x)+(w[N].x-w[-N].x));
    if(!bins) {
        // QueryWaterSurface and FloatOnWater sample liquid velocity instead
        // of particle coverage. Reuse the non-current time slice as output.
        const float rate=-.32f*scale*(p[1].y-p[-1].y+p[N].z-p[-N].z)-.55f*m.x*fade;
        cells[id]=make_float4(height,dx,dz,rate+w->y*fade);
        return;
    }
    float mass=0.f,air=0.f,mx=0.f,mz=0.f;
    #pragma unroll
    for(int k=-1;k<=1;++k) {
        #pragma unroll
        for(int l=-1;l<=1;++l) {
            const auto d=bins[id+k*N+l];
            const int weight=(k?1:2)*(l?1:2);
            mass+=weight*d.x;air+=weight*d.y;
            mx+=l*weight*float(d.x);mz+=k*weight*float(d.x);
        }
    }
    const float gain=.00034f/(65536.f*cell*cell);
    // Dense surface parcels hide the darker liquid. Account for
    // freshly entrained air at the rails before parcels resurface.
    const float coverage=1.f-__expf(-2.68f*gain*mass-.73f*m.w);
    const float foam=fade*coverage;
    const float bubbles=fade*.29f*(1.f-__expf(-1.9f*gain*air-.85f*m.w));
    const unsigned packed=unsigned(foam*65535.f+.5f)|(unsigned(bubbles*65535.f+.5f)<<16);
    // Coverage saturates even as parcels continue to pack together.
    // Resolve their drained mass as an additional, smoothly limited foam
    // layer. The gradient differentiates the binomial smoothing footprint.
    const float column=gain*mass;
    const float lift=fade*fminf(.070f,.56f*cell);
    const float inv=1.f/(.8f+column);
    const float grad=2.f*lift*.8f*gain*inv*inv/cell;
    cells[id]=make_float4(height+lift*column*inv,dx+grad*mx,dz+grad*mz,__uint_as_float(packed));
}

inline void checked(cudaError_t err) {
    if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}

class Solver {
    Frame last{};
    unsigned current=0,sequence=0,primed=0;
    float remainder=0.f,age=0.f;
    float offsetX=0.f,offsetZ=0.f; // Fractional cell drift, saved with the solver checkpoints
    bool initialized3D=false;
public:
    unsigned phase() const {return current;}
    const Frame& frame() const {return last;}
    // A zero-speed emitter is a ripple unless it is a previously moving
    // hull braking in the current shot. Never replay an unbounded time gap.
    Frame plan(const Settings& s) const {return planAfter(s,last);}
    static Frame planAfter(const Settings& s,const Frame& last) {
        Frame a{};
        a.count=unsigned(s.wakes.size());a.cell=spacing(s);a.time=s.time;
        a.flipEnabled=s.localFlip;a.depth=s.depth;a.feedback=s.bubbleFeedback;a.chop=s.wakeChop;
        a.scattering=s.bubbleScattering;a.conditions=s.conditions;
        float longest=0.f;
        for(unsigned i=0;i<a.count;++i) {
            a.shape[i]=s.waterlines[i];a.profiles[i]=s.profiles[i];a.sources[i]=s.foamSources[i];
            const auto& w=a.wakes[i]=s.wakes[i];
            if(w.impulseDuration>0.f)continue;
            const bool stopped=a.count==last.count && (last.mask&(1u<<i)) &&
                a.time>=last.time && a.time-last.time<=.25f &&
                last.wakes[i].propeller==w.propeller && last.wakes[i].width==w.width;
            if(w.amplitude<=0.f || (w.speed<=0.f && !stopped && a.profiles[i].bow<=a.profiles[i].stern))continue;
            a.mask|=1u<<i;
            if(w.length>longest) {
                a.anchor=i;longest=w.length;
                const float snap=8.f*a.cell;
                a.x=std::floor(w.x/snap)*snap-.5f*N*a.cell;
                a.z=std::floor(w.z/snap)*snap-.5f*N*a.cell;
            }
        }
        return a;
    }

    FlowField update(const Frame& a,Waves* pool,float4* cells,cudaStream_t stream,Airy& airy,Whitewater* white=nullptr,
                     flip::History* local=nullptr,flip::Scratch* scratch=nullptr) {
        float delta=a.time-last.time;
        bool reset=!last.mask || a.count!=last.count || a.cell!=last.cell || delta<0.f || delta>.25f ||
                   (delta==0.f && !(a.conditions==last.conditions));
        for(unsigned i=0;!reset && i<a.count;++i) {
            const auto& w=a.wakes[i];const auto& v=last.wakes[i];
            const float maxStep=delta*(1.f+2.f*std::max(w.speed,v.speed))+2.f*a.cell;
            reset=w.propeller!=v.propeller || w.width!=v.width || w.hullLength!=v.hullLength ||
                  std::abs(w.x-v.x)>maxStep || std::abs(w.z-v.z)>maxStep ||
                  (delta==0.f && (!(a.sources[i]==last.sources[i]) || w.x!=v.x || w.z!=v.z || w.fx!=v.fx || w.fz!=v.fz ||
                                  w.speed!=v.speed || w.foam!=v.foam || w.amplitude!=v.amplitude));
        }
        if(reset) {
            checked(cudaMemsetAsync(pool,0,sizeof(Waves),stream));
            if(white)checked(cudaMemsetAsync(white,0,sizeof(Whitewater),stream));
            if(local)checked(cudaMemsetAsync(local,0,sizeof(flip::History),stream));
            initialized3D=false;
            current=sequence=primed=0;age=remainder=0.f;last=a;delta=0.f;
            // A moving hull already has a wake on the first frame. Seed
            // the same flow and foam solver at constant speed and trim,
            // without advancing the timeline or the ambient wave spectrum.
            // Animated cages require actual poses, so start those normally.
            for(unsigned i=0;i<a.count;++i)if(a.mask&(1u<<i)) {
                const auto& w=a.wakes[i];
                if(w.speed>.001f && a.profiles[i].bow<=a.profiles[i].stern)
                    primed|=1u<<i;
            }
            if(primed) {
                delta=.875f;
                last.time-=delta;
                for(unsigned i=0;i<a.count;++i)if(primed&(1u<<i)) {
                    auto& w=last.wakes[i];
                    const float travel=delta*std::min(w.speed,22.f);
                    w.x-=travel*w.fx;w.z-=travel*w.fz;
                }
            }
        }
        if(a.anchor!=last.anchor || !local)initialized3D=false;
        if(!reset)age+=delta;
        FlowField out{};
        out.scattering=a.scattering;
        // Translate the whole local solution in a uniform current. Reuse
        // the solver's integer grid shift and keep its subcell remainder
        // instead of repeatedly resampling (and diffusing) both grids.
        const auto& cur=a.conditions.current;
        const float driftX=.5f*delta*(last.conditions.current[0]+cur[0]);
        const float driftZ=.5f*delta*(last.conditions.current[1]+cur[1]);
        auto shift=[&](float& offset,float origin,float prev,float drift) {
            if(reset){offset=0.f;return 0;}
            // Preserve an exact half-cell offset when rendering the same
            // time again. Rounding it twice could move the published grid.
            if(drift==0.f)return int(std::round((origin-prev)/a.cell));
            const float travel=offset+drift;
            const int cellsMoved=int(std::round(travel/a.cell));
            offset=travel-cellsMoved*a.cell;
            return int(std::round((origin-prev)/a.cell))-cellsMoved;
        };
        const int shiftX=shift(offsetX,a.x,last.x,driftX);
        const int shiftZ=shift(offsetZ,a.z,last.z,driftZ);
        out.x=a.x+offsetX;out.z=a.z+offsetZ;out.scale=1.f/a.cell;out.cells=cells;out.hulls=a.mask;
        const auto rates=a.conditions.rates();
        for(unsigned i=0;i<a.count;++i)if(a.mask&(1u<<i)) {
            const auto& w=a.wakes[i];
            const float d=std::max(std::abs(w.x-a.x-.5f*N*a.cell),std::abs(w.z-a.z-.5f*N*a.cell));
            const float blend=(primed&(1u<<i))?1.f:std::min(1.f,age*2.f);
            out.blend[i]=blend*std::clamp((.46f*N-d/a.cell)/64.f,0.f,1.f);
        }
        const dim3 block(32,8),grid(N/32,N/8);
        // Fixed upper bound for the Courant number even at the finest spacing.
        const int steps=delta>0.f?std::max(1,int(std::ceil(delta*std::max(72.f,5.f/a.cell)-.0001f))):0;
        for(int k=0;k<steps;++k) {
            const float t=(k+.5f)/steps;
            Forces f{};f.depth=a.depth;
            f.cell=a.cell;f.dt=delta/steps;f.time=last.time+delta*t;
            f.rates=rates;f.driftX=driftX/steps;f.driftZ=driftZ/steps;
            f.x=out.x-(steps-k)*f.driftX;f.z=out.z-(steps-k)*f.driftZ;
            for(unsigned i=0;i<a.count;++i)if(a.mask&(1u<<i)) {
                const auto& w=a.wakes[i];const auto& v=last.wakes[i];
                auto mix=[&](float x,float y){return x+(y-x)*t;};
                const float speed=mix(v.speed,w.speed);
                if((speed<=.001f && a.profiles[i].bow<=a.profiles[i].stern) || out.blend[i]<=0.f)continue;
                const float x=mix(v.x,w.x)-.5f*f.driftX,z=mix(v.z,w.z)-.5f*f.driftZ;
                const float fx=mix(v.fx,w.fx),fz=mix(v.fz,w.fz);
                const float norm=std::max(.001f,std::sqrt(fx*fx+fz*fz));
                const float turn=std::clamp((v.fz*w.fx-v.fx*w.fz)/delta*.62f,-1.f,1.f);
                const float length=w.hullLength>0.f?w.hullLength:2.7f*w.width;
                // Ease in the oldest part of the initial trail to avoid
                // an impulse from suddenly applying full hull pressure.
                const float drive=out.blend[i]*(reset?std::min(1.f,5.f*t):1.f);
                const float draft=std::min(w.amplitude,.25f*w.width);
                const float through=std::clamp(speed-(cur[0]*fx+cur[1]*fz)/norm,0.f,22.f);
                f.hulls[f.count++]={x,z,fx/norm,fz/norm,through,turn,w.width,length,
                    draft*drive,w.foam*drive*rates.entrainment,float(w.propeller!=0),w.wavelength,a.shape[i]};
                auto& h=f.hulls[f.count-1];
                const auto& b=a.profiles[i];
                h.sources=a.sources[i];
                if(b.bow<=b.stern) {
                    wetHull(h,reset?a.shape[i]:last.shape[i],t);
                    if(h.draft<=0.f){--f.count;continue;}
                }
                f.breakerGain=std::max(f.breakerGain,h.foam*h.sources.breaker);
                if(b.bow>b.stern) {
                    const auto& prev=last.profiles[i].bow>last.profiles[i].stern?last.profiles[i]:b;
                    h.stern=mix(prev.stern,b.stern);h.bow=mix(prev.bow,b.bow);
                    float highest=-1.e30f;
                    for(int j=0;j<HullProfile::count;++j) {
                        const auto u=prev.slices[j],q=b.slices[j];
                        const float z=h.stern+(j+.5f)*(h.bow-h.stern)/HullProfile::count;
                        const float lateral=(q.center-u.center)/delta+turn*z/.62f;
                        auto& d=h.motion[j];
                        d=make_float4(mix(u.center,q.center),mix(u.top,q.top),mix(u.radius,q.radius),
                                      std::clamp(lateral,-8.f,8.f));
                        if(d.y>highest){highest=d.y;h.contact=z;}
                    }
                }
            }
            const int sx=k?0:shiftX,sz=k?0:shiftZ;
            integrate<<<grid,block,0,stream>>>(pool->state[current],pool->state[1-current],sx,sz,f);
            airy.advance(pool,current,sx,sz,f,stream);
            current=1-current;
            if(local && !reset) {
                auto w=a.wakes[a.anchor];
                const auto& v=last.wakes[a.anchor];
                auto mix=[&](float x,float y){return x+(y-x)*t;};
                w.x=mix(v.x,w.x);w.z=mix(v.z,w.z);w.speed=mix(v.speed,w.speed);
                const float dx=mix(v.fx,w.fx),dz=mix(v.fz,w.fz);
                const float norm=std::max(.001f,std::sqrt(dx*dx+dz*dz));
                w.fx=dx/norm;w.fz=dz/norm;
                w.x-=.5f*f.driftX;w.z-=.5f*f.driftZ;
                w.speed=std::max(0.f,w.speed-cur[0]*w.fx-cur[1]*w.fz);
                w.foam*=a.sources[a.anchor].breaker*rates.entrainment;
                flip::step(local,scratch,f,pool->state[current],w,!initialized3D,stream);
                initialized3D=true;
            }
            if(!white)continue;
            const bool draw=k==steps-1;
            if(draw)checked(cudaMemsetAsync(white->density,0,sizeof(white->density),stream));
            // Keep at least 10.5 seconds of history even with all eight
            // sources active. Split one bounded emission rate across them.
            const float emission=f.count?12288.f:0.f;
            // The shared slot budget changes the number, not the amount, of
            // droplets per hull. Increase each particle's weight accordingly.
            if(f.count)for(int i=0;i<f.count;++i)f.hulls[i].foam*=10240.f*f.count/emission;
            const float count=remainder+emission*f.dt;
            const unsigned births=unsigned(count);remainder=count-births;
            auto* moments=reinterpret_cast<int4*>(pool->state[1-current]);
            checked(cudaMemsetAsync(moments,0,outputBytes,stream));
            collectAir<<<capacity/256,256,0,stream>>>(white->drops,moments,f);
            // This back bank is only published after all substeps. Reuse
            // its float4 plane for integer impulses without a new allocation.
            auto* reaction=a.feedback>0.f?reinterpret_cast<int4*>(cells):nullptr;
            if(reaction)checked(cudaMemsetAsync(reaction,0,outputBytes,stream));
            advect<<<capacity/256,256,0,stream>>>(white->drops,pool->state[current],pool->gravity[current],
                moments,white->density,reaction,f,
                sequence&(capacity-1),births,sequence,draw);
            if(reaction)applyDrag<<<pixels/256,256,0,stream>>>(reaction,pool->state[current],
                pool->gravity[current],a.cell,a.feedback);
            sequence+=births;
        }
        // The solver state remains linear. Publication and queries see
        // the same horizontally displaced elevation on the Eulerian grid.
        auto* gravity=pool->gravity[current];
        if(a.chop>0.f && (primed || age>0.f))gravity=airy.chop(pool,current,a.cell,a.chop,stream);
        if(!white)out.cells=cells=pool->state[1-current];
        publish<<<grid,block,0,stream>>>(pool->state[current],gravity,white?white->density:nullptr,cells,a.cell);
        checked(cudaGetLastError());
        last=a;
        return out;
    }
};
}
