#pragma once
#include "WaterRiverFlow.cuh"

namespace zeno::water::shore::riverbank {

using zeno_water_device::FoamParcels;

struct FoamState {
    const ushort4 *older,*newer;
    float4 weights;
};

// The field is evaluated in the water object's local XZ plane. Store the
// signed depth, fractional downstream velocity and aeration source at rest.
// Only the narrow wet/dry band needs a finer foam solution.
struct Forcing {
    const float4* bed;
    unsigned n;
    float step,height,speed,strength;
    float time;
    float3 k;
    float amplitude;
    const Response* response;
    FoamState state;
    FoamParcels parcels;
    float cycle,drift;
    bool refined;
};

// Compute the source before backtracing, so a sample crossing multiple
// cells sees the current discharge everywhere. Only the solver reads bed.
static __global__ void entrain(float4* bed,const Response* response,unsigned count,float speed) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    auto& p=bed[i];
    const auto r=response[i];
    // Squared Froude number. Suppress whitewater below the onset of
    // critical flow. A separating wake also mixes at subcritical speeds.
    const float fr2=speed*speed*(p.y*p.y+p.z*p.z)/(9.81f*fmaxf(.045f,p.x));
    const float breaking=ramp(.36f,1.85f,fr2);
    const float powered=ramp(.12f,1.9f,speed);
    const float source=.79f*r.shoal*breaking+.91f*r.lee+.67f*r.drop;
    p.w=(2.f*r.bank+powered*fminf(source,255.f))*(1.f/255.f);
}

__device__ inline float4 at(const Forcing& f,float x,float z) {
    x=fminf(float(f.n-1),fmaxf(0.f,x));z=fminf(float(f.n-1),fmaxf(0.f,z));
    const unsigned i=min(unsigned(x),f.n-2),j=min(unsigned(z),f.n-2);
    const float a=x-i,b=z-j;
    const auto* p=f.bed+j*f.n+i;
    const auto mix=[&](float u,float v,float r,float s) {
        return (1-b)*((1-a)*u+a*v)+b*((1-a)*r+a*s);
    };
    const auto l=p[0],r=p[1],s=p[f.n],t=p[f.n+1];
    return make_float4(mix(l.x,r.x,s.x,t.x),mix(l.y,r.y,s.y,t.y),
                       mix(l.z,r.z,s.z,t.z),mix(l.w,r.w,s.w,t.w));
}

// Each pair holds total and young foam in units of 1/16384. The two
// histories restart alternately at zero weight, bounding work on seeks.
__device__ inline float4 upstream(const ushort4* src,unsigned n,float x,float z) {
    if(!src || x<0.f || z<0.f || x>=n-1 || z>=n-1)return {};
    const unsigned i=unsigned(x),j=unsigned(z);
    const float a=x-i,b=z-j;
    src+=j*n+i;
    const auto p=src[0],q=src[1],r=src[n],s=src[n+1];
    const auto mix=[&](float u,float v,float l,float h) {
        return ((1-b)*((1-a)*u+a*v)+b*((1-a)*l+a*h))*(1.f/16384.f);
    };
    return make_float4(mix(p.x,q.x,r.x,s.x),mix(p.y,q.y,r.y,s.y),
                       mix(p.z,q.z,r.z,s.z),mix(p.w,q.w,r.w,s.w));
}

static __global__ void carry(Forcing f,const float4* coordinates,float t,float dt,float lifetime,
                             const ushort4* previous,ushort4* next,int reset) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n*f.n)return;
    const auto p=f.bed[i];
    if(p.x<=-.24f*f.height || (p.x>=2.9f*f.height && p.w<=0.f)) {
        next[i]={};
        return;
    }
    const float x=float(i%f.n),z=float(i/f.n),ds=dt*f.speed/f.step;
    const auto mid=at(f,x-.5f*ds*p.y,z-.5f*ds*p.z);
    const auto old=upstream(previous,f.n,x-ds*mid.y,z-ds*mid.z);
    const float wet=ramp(-.16f*f.height,.08f*f.height,mid.x);
    const float turbulence=__saturatef(.6f*p.w+.28f*(p.y*p.y+p.z*p.z));
    const float decay=expf(-dt/(lifetime*(1.12f-.54f*turbulence)));
    const float survive=wet*decay,young=survive*decay*decay*decay;
    // An obstruction stays fixed but aerates in bursts as crests pass.
    // Use the same two travelling phases as the surface displacement.
    const auto q=coordinates[i];
    const float along=q.y-f.speed*t,bend=noise(.37f*q.y,.61f*q.z)-.5f;
    const float wave=.56f*sinf(f.k.x*(along+.38f*q.z)+2.1f*bend)+
                     .44f*sinf(f.k.y*(along-.73f*q.z)-2.8f*bend+1.2f);
    const float source=p.w*(.09f+1.84f*ramp(-.59f,.62f,wave));
    const float injection=(1.f-decay)*source;
    const auto pack=[](float value){return (unsigned short)__float2uint_rn(fminf(65535.f,value*16384.f));};
    const auto mass=[&](float value,bool seed){return pack(seed?p.w:survive*value+injection);};
    const auto newMass=[&](float value,bool seed){return pack(seed?.26f*p.w:young*value+injection);};
    next[i]=make_ushort4(mass(old.x,reset==0),newMass(old.y,reset==0),
                         mass(old.z,reset==1),newMass(old.w,reset==1));
}

// Fixed simulation ticks allow fractional frames and reverse scrubbing.
// Only consecutive forward playback reuses history. An arbitrary seek
// needs at most two windows to reconstruct exactly the same pair.
struct Transport {
    ushort4* buffers[2]{};
    int64_t last=0;
    float speed=0.f,lifetime=0.f,loop=0.f;
    bool ready=false;
    FoamState advance(const Settings& s,const Forcing& f,const float4* coordinates,cudaStream_t stream) {
        const float life=std::clamp(s.foamLifetime>0.f?s.foamLifetime:.55f,.18f,1.15f);
        const double windows=s.loopDuration>0.f?std::max(1.,std::round(s.loopDuration/1.2)):0.;
        const double window=windows?s.loopDuration/windows:1.2;
        const int steps=std::max(1,int(std::round(24.*window)));
        const double tick=double(s.time)*steps/window;
        const int64_t lo=int64_t(std::floor(tick)),hi=lo+1;
        const int64_t start=(int64_t(std::floor(tick/steps))-1)*steps;
        bool cold=!ready || speed!=f.speed || loop!=s.loopDuration || lifetime!=life || last<start || last>hi;
        if(cold)last=start-1;
        const int64_t period=int64_t(windows)*steps;
        for(int64_t t=last+1;t<=hi;++t) {
            const int64_t k=period?((t%period)+period)%period:t;
            const int reset=t%steps?-1:int((t/steps)&1);
            carry<<<(f.n*f.n+255)/256,256,0,stream>>>(f,coordinates,float(k*window/steps),
                float(window/steps),life,cold?nullptr:buffers[(t&1)^1],buffers[t&1],reset);
            cold=false;
        }
        last=hi;ready=true;speed=f.speed;lifetime=life;loop=s.loopDuration;
        const auto weight=[&](int64_t t) {
            const auto offset=(t%steps+steps)%steps;
            const float w=smooth(float(offset)/steps);
            return ((t-offset)/steps)&1?1.f-w:w;
        };
        const float a=weight(lo),b=weight(hi),t=float(tick-lo);
        return {buffers[lo&1],buffers[hi&1],make_float4((1.f-t)*a,(1.f-t)*(1.f-a),t*b,t*(1.f-b))};
    }
};

__device__ inline float2 history(const Forcing& f,float x,float z,float4 p) {
    if(!f.state.newer)return make_float2(p.w,.26f*p.w);
    const auto a=upstream(f.state.older,f.n,x,z),b=upstream(f.state.newer,f.n,x,z);
    const auto w=f.state.weights;
    return make_float2(w.x*a.x+w.y*a.z+w.z*b.x+w.w*b.z,w.x*a.y+w.y*a.w+w.z*b.y+w.w*b.w);
}

// Abrupt shear at the stem of a rock would stretch one bubble across
// several cells. Filter only the texture velocity, keeping the actual
// aeration transport and the liquid velocity at native resolution.
__device__ inline float2 filmVelocity(const Forcing& f,float x,float z,float4 p) {
    const float d=fminf(2.5f,.13f/f.step);
    const auto a=at(f,x-d,z),b=at(f,x+d,z),c=at(f,x,z-d),e=at(f,x,z+d);
    return make_float2(.32f*p.y+.17f*(a.y+b.y+c.y+e.y),
                       .32f*p.z+.17f*(a.z+b.z+c.z+e.z));
}

// Two overlapping parcels keep the distortion bounded as the current
// slows over the bed. Phase wrapping happens at zero contribution.
__device__ inline float parcel(float x,float z,float u,float v,float t) {
    x-=t*u;z-=t*v;
    const float curl=noise(3.5f*x+17.f,3.5f*z)-.5f;
    return .54f*noise(1.6f*x+curl,1.6f*z-.5f*curl)+
           .31f*noise(5.6f*x+3.7f*z,5.6f*z-3.7f*x+curl)+.15f*noise(12.f*x,12.f*z);
}

struct Foam { float amount,fresh,turbulence; };
__device__ inline Foam coverage(const Forcing& f,float x,float z,float4 p,float2 flow) {
    const float h=f.height;
    if(h<=0.f || f.strength<=0.f || p.x<=-.24f*h || (p.x>=2.9f*h && p.w<=0.f))return {};
    const float wet=ramp(-.24f*h,.17f*h,p.x);
    const float outer=1.f-ramp(1.25f*h,2.9f*h,p.x)*(1.f-ramp(0.f,.055f,p.w));
    const auto air=history(f,x,z,p);
    const float fresh=ramp(.16f,.58f,air.y/fmaxf(.001f,air.x));
    const float turbulence=__saturatef(.55f*p.w+.33f*(p.y*p.y+p.z*p.z));
    const float u=flow.x*f.speed*f.cycle,v=flow.y*f.speed*f.cycle;
    x*=f.step;z*=f.step;
    const auto film=f.parcels;
    const float t=film.phase;
    const float a=parcel(x+film.a.x,z+film.a.y,u,v,t-.5f);
    const float b=parcel(x+film.b.x,z+film.b.y,u,v,t-floorf(t+.5f));
    const float w=ramp(0.f,1.f,fabsf(2.f*t-1.f));
    // Preserve contrast during a crossfade between independent parcels.
    const float variation=(a-.5f+(b-a)*w)*rsqrtf(1.f-2.f*w*(1.f-w));
    const float bands=ramp(-.12f,.25f,variation+.061f*fresh+.036f*fminf(air.x,1.f));
    return {1.f-expf(-f.strength*wet*outer*air.x*(.024f+1.84f*bands)),fresh,turbulence};
}

// A transition from a supercritical approach to a subcritical pool
// supports a stationary roller. Use the conjugate-depth ratio to limit
// the rise, leaving the authored grade and far-field water level intact.
__device__ inline float jump(const Forcing& f,unsigned i,float4 p) {
    const float v2=p.y*p.y+p.z*p.z;
    const float speed2=f.speed*f.speed;
    const float pool=speed2*v2/(9.81f*fmaxf(.045f,p.x));
    if(pool>=1.24f || v2<.025f || p.x<=0.f)return 0.f;
    const float reach=fmaxf(f.step,.45f)*rsqrtf(v2)/f.step;
    const auto u=at(f,float(i%f.n)-reach*p.y,float(i/f.n)-reach*p.z);
    if(u.x<=0.f || u.y*p.y+u.z*p.z<=0.f)return 0.f;
    const float fr2=speed2*(u.y*u.y+u.z*u.z)/(9.81f*fmaxf(.045f,u.x));
    const float rise=.5f*u.x*(sqrtf(1.f+8.f*fr2)-3.f);
    return ramp(0.f,f.height,rise)*(1.f-ramp(.52f,1.24f,pool));
}

// Evaluate the river directly, without the ocean breaker pulse. Preserve
// the mean grade and the identical displacement in queries and rendering.
template<bool Outlet>
static __global__ void surface(Forcing f,const float4* coordinates,float4* out,uint2* contact,
                              float* depth,const float* influence) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n*f.n)return;
    const float mix=Outlet?influence[i]:1.f;
    if(Outlet && mix<=0.f)return;
    const auto p=f.bed[i],q=coordinates[i];
    if(!Outlet)depth[i]=p.x;
    else if(depth)depth[i]=fmaxf(depth[i],fminf(depth[i]+q.x,q.w));
    uint2 previous{};
    if(Outlet && contact)previous=contact[i];
    if(contact)contact[i]={};
    const float H=f.height;
    const float edge=ramp(0.f,1.5f*f.step,q.w);
    const auto response=f.response[i];
    const float active=ramp(.12f,1.9f,f.speed);
    const float fall=active*response.drop*(1.f/255.f);
    const float gain=edge*(H>0.f?ramp(-.28f*H,1.75f*H,p.x):ramp(0.f,f.step,p.x))*(1.f-.84f*fall);
    float level=q.x,rate=0.f;
    if(edge>0.f && p.x>-.4f*H) {
        const float x=q.y-f.speed*f.time,z=q.z;
        const float bend=noise(.37f*q.y,.61f*z)-.5f;
        float s0,c0,s1,c1,s2,c2;
        sincosf(f.k.x*(x+.38f*z)+2.1f*bend,&s0,&c0);
        sincosf(f.k.y*(x-.73f*z)-2.8f*bend+1.2f,&s1,&c1);
        sincosf(f.k.z*(x+.85f*z)+3.2f*bend,&s2,&c2);
        const float a=f.amplitude*gain;
        level+=a*(.86f*s0+.65f*s1+.49f*s2);
        rate-=f.speed*a*(.86f*f.k.x*c0+.65f*f.k.y*c1+.49f*f.k.z*c2);
        if(H>0.f && (response.shoal || response.lee || response.drop)) {
            const float air=fmaxf(0.f,p.w-2.f*response.bank*(1.f/255.f));
            const float roller=jump(f,i,p);
            const float force=edge*ramp(.04f*H,1.9f*H,p.x)*fminf(.46f*p.x,H)*fminf(1.f,air+.43f*roller);
            // Pin a crest to the obstruction while smaller waves pass
            // through it. Track the derivative for the buoyancy query.
            const float wave=.35f*s0+.23f*s1+.22f*s2;
            level+=force*(.31f+.58f*roller-.47f*fall+wave);
            rate-=force*f.speed*(.35f*f.k.x*c0+.23f*f.k.y*c1+.22f*f.k.z*c2);
        }
        if(H>0.f && p.x<2.f*H) {
            // Irregular small surges travel down the guide. They fade
            // into the submerged ripples instead of cresting in unison.
            const float run=edge*ramp(-.4f*H,-.06f*H,p.x)*(1.f-ramp(.12f*H,2.f*H,p.x));
            const float lift=run*fminf(.18f*H,.017f*f.speed*f.speed)*(.6f+.4f*p.w);
            level+=lift*(.63f*s1+.45f*s2);
            rate-=lift*f.speed*(.63f*f.k.y*c1+.45f*f.k.z*c2);
        }
    }
    float wash=0.f;
    if(contact && H>0.f && p.x>-.52f*H && (p.x<2.9f*H || p.w>0.f)) {
        const float x=float(i%f.n),z=float(i/f.n);
        const auto flow=filmVelocity(f,x,z,p);
        const auto c=coverage(f,x,z,p,flow);
        // Wetness belongs to exposed sand and the draining film. The
        // submerged bed is already attenuated by water transmission.
        const float wet=ramp(-.48f*H,.02f*H,p.x)*(1.f-ramp(.12f*H,.74f*H,p.x));
        const float afloat=ramp(-.18f*H,.16f*H,p.x);
        wash=c.amount*afloat;
        contact[i].x=byteCoverage(wet) | (byteCoverage(c.amount-wash)<<8) |
                     (byteCoverage(wet*(1.f-afloat))<<16) | (byteCoverage(c.fresh)<<24);
        if(!f.refined)contact[i].y=foamMotion(f.drift*flow.x,f.drift*flow.y,0.f).y;
    }
    const auto value=make_float4(level,gain,wash,contact?.66f*wash:rate);
    if(!Outlet) {out[i]=value;return;}
    // Both solvers write one surface. The grade in q.x already includes
    // the blending weight, so only attenuate the unsteady displacement.
    const auto coast=out[i];
    const auto blend=[&](float a,float b){return a+mix*(b-a);};
    out[i]=make_float4(q.x+blend(coast.x,level-q.x),blend(coast.y,gain),
                       blend(coast.z,wash),blend(coast.w,value.w));
    if(contact) {
        const auto flow=contact[i];
        const auto layer=[&](int shift) {
            return unsigned(blend(float(previous.x>>shift&255),float(flow.x>>shift&255))+.5f)<<shift;
        };
        const auto offset=[&](int shift) {
            return blend(float(short(previous.y>>shift)),float(short(flow.y>>shift)))/4096.f;
        };
        // Shore shading uses speed in the high byte, unlike river tiles.
        const float speed=f.speed*sqrtf(p.y*p.y+p.z*p.z);
        auto motion=foamMotion(offset(0),offset(16),blend(float(previous.x>>24)/64.f,speed));
        motion.x|=layer(0)|layer(8)|layer(16);
        contact[i]=motion;
    }
}

static __global__ void refine(Forcing f,const unsigned* tiles,unsigned count,unsigned rate,uint2* contact) {
    const unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned stride=rate+1,area=stride*stride;
    if(idx>=count*area)return;
    const unsigned tile=idx/area,k=tiles[tile],j=idx%area;
    const unsigned base=f.n*f.n+tile*area;
    if(!j)contact[k].y=base;
    const float x=float(k%f.n)+float(j%stride)/rate,z=float(k/f.n)+float(j/stride)/rate;
    const auto p=at(f,x,z);
    const auto flow=filmVelocity(f,x,z,p);
    const auto c=coverage(f,x,z,p,flow);
    const float amount=c.amount*ramp(-.18f*f.height,.16f*f.height,p.x);
    auto q=foamMotion(f.drift*flow.x,f.drift*flow.y,0.f);
    q.x=__float2uint_rn(65535.f*__saturatef(amount));
    if(q.x)q.x|=(byteCoverage(c.turbulence)<<16)|(byteCoverage(c.fresh)<<24);
    contact[base+j]=q;
}

struct Band {
    Transport transport;
    Response* response=nullptr;
    unsigned* tiles=nullptr;
    unsigned count=0,rate=0;
    size_t samples() const {return rate?size_t(count)*(rate+1)*(rate+1):0;}
    void prepare(const std::vector<float4>& data,const std::vector<Response>& flow,unsigned n,float H,
                 std::vector<unsigned>& active) {
        if(H<=0.f)return;
        // Include all corners straddling the band. Shared boundaries are
        // evaluated at the same coordinates in both adjacent tiles.
        for(unsigned z=0;z+1<n;++z)for(unsigned x=0;x+1<n;++x) {
            const unsigned i=z*n+x;
            const float a=data[i].x,b=data[i+1].x,c=data[i+n].x,d=data[i+n+1].x;
            const auto rapid=[&](unsigned j) {
                const auto r=flow[j];
                return r.lee || r.shoal || r.drop;
            };
            if((std::min({a,b,c,d})<2.9f*H && std::max({a,b,c,d})>-.18f*H) ||
               rapid(i) || rapid(i+1) || rapid(i+n) || rapid(i+n+1))active.push_back(i);
        }
        count=unsigned(active.size());
        // Bound extra storage per render bank to 6 MiB for broad flats.
        constexpr size_t limit=(6u<<20)/sizeof(uint2);
        rate=!count?0:count*25<=limit?4:count*9<=limit?2:0;
        if(!rate)active.clear();
    }

    ShoreField update(const Settings& s,unsigned n,float4* data,const float4* guide,
                      float4* out,uint2* contact,cudaStream_t stream,const float* influence=nullptr) {
        const auto& a=s.shore;
        const float dx=a.width/(n-1),speed=a.current,loop=s.loopDuration*speed;
        auto frequency=[&](float length) {
            return loop>=.5f*length?6.28318531f*std::round(loop/length)/loop:
                   (loop>0.f?0.f:6.28318531f/length);
        };
        const float wavelength=std::max(5.f*dx,1.25f);
        const float3 k=make_float3(frequency(wavelength),frequency(1.41f*wavelength),frequency(2.25f*wavelength));
        const float drive=std::min(1.5f,.19f*speed*speed+1.9f*s.rmsHeight());
        Forcing f{data,n,dx,a.height,speed,a.foam*drive,s.time,k,
                  std::min(.65f*s.rmsHeight(),.006f*speed*speed),response};
        const unsigned pixels=n*n;
        entrain<<<(pixels+255)/256,256,0,stream>>>(data,response,pixels,speed);
        FoamParcels film{};
        if(contact && a.height>0.f && f.strength>0.f) {
            if(speed>0.f && transport.buffers[0])
                f.state=transport.advance(s,f,guide+2*n,stream);
            f.cycle=std::clamp(1.68f/std::max(speed,.1f),.32f,1.6f);
            f.parcels=filmAt(s,f.cycle,s.seed);
            float duration=std::clamp(.89f/std::max(speed,.1f),.22f,1.f);
            film=filmAt(s,duration,s.seed+0x6a09e667u);
            f.drift=std::min(3.1f,speed*duration);
        }
        f.refined=rate>0;
        auto* depth=contact?reinterpret_cast<float*>(contact+pixels+samples()):reinterpret_cast<float*>(out+pixels);
        if(influence && !a.lake)depth=nullptr;
        if(influence)
            surface<true><<<(pixels+255)/256,256,0,stream>>>(f,guide+2*n,out,contact,depth,influence);
        else
            surface<false><<<(pixels+255)/256,256,0,stream>>>(f,guide+2*n,out,contact,depth,nullptr);
        if(contact && samples())
            refine<<<(samples()+255)/256,256,0,stream>>>(f,tiles,count,rate,contact);
        const float lift=contact && a.foam>0.f?.036f*std::min(1.f,a.height):0.f;
        return {out,a.center[0]-.5f*a.width,a.center[1]-.5f*a.width,1.f/dx,n,contact,lift,depth,
                {guide,n,a.riverBlocks},contact?rate:0u,film};
    }
};
} // namespace zeno::water::shore::riverbank
