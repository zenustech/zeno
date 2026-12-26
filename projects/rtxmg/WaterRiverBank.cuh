#pragma once
#include "WaterShore.cuh"

namespace zeno::water::shore::riverbank {

// The field is evaluated in the water object's local XZ plane. Store the
// signed depth, fractional downstream velocity and aeration source at rest.
// Only the narrow wet/dry band needs a finer foam solution.
struct Forcing {
    const float4* bed;
    unsigned n;
    float step,height,speed,strength;
    float time,phase,cycle;
    float3 k;
    float amplitude;
};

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

// Trace the path back through the velocity field, integrating recent
// aeration with exponential decay. This finite history also works on the
// first frame, after an arbitrary seek, or when timeline frames are skipped.
__device__ inline float history(const Forcing& f,float x,float z,float4 p) {
    float result=0.f,weight=.30f;
    constexpr float dt=.16f;
    #pragma unroll 1
    for(int i=0;i<6;++i) {
        result+=weight*p.w;
        if(i==5 || weight<.002f)break;
        const float ds=dt*f.speed/f.step;
        const auto mid=at(f,x-.5f*ds*p.y,z-.5f*ds*p.z);
        x-=ds*mid.y;z-=ds*mid.z;
        p=at(f,x,z);
        weight*=.74f*ramp(-.12f*f.height,.18f*f.height,mid.x);
    }
    return result;
}

// Two overlapping parcels keep the distortion bounded as the current
// slows over the bed. Phase wrapping happens at zero contribution.
__device__ inline float parcel(float x,float z,float u,float v,float t) {
    x-=t*u;z-=t*v;
    const float curl=noise(3.5f*x+17.f,3.5f*z)-.5f;
    return .54f*noise(1.6f*x+curl,1.6f*z-.5f*curl)+
           .31f*noise(5.6f*x+3.7f*z,5.6f*z-3.7f*x+curl)+.15f*noise(12.f*x,12.f*z);
}

__device__ inline float coverage(const Forcing& f,float x,float z,float4 p) {
    const float h=f.height;
    if(h<=0.f || f.strength<=0.f || p.x<=-.24f*h || p.x>=2.9f*h)return 0.f;
    const float wet=ramp(-.24f*h,.17f*h,p.x);
    const float outer=1.f-ramp(1.25f*h,2.9f*h,p.x);
    const float retained=history(f,x,z,p);
    const float u=p.y*f.speed*f.cycle,v=p.z*f.speed*f.cycle;
    x*=f.step;z*=f.step;
    const float t=f.speed>0.f?f.phase:0.f;
    const float a=parcel(x,z,u,v,t-.5f);
    const float b=parcel(x+13.1f,z-6.7f,u,v,t-floorf(t+.5f));
    const float noiseBand=a+(b-a)*ramp(0.f,1.f,fabsf(2.f*t-1.f));
    const float lace=ramp(.38f,.74f,noiseBand+.052f*retained);
    const float energy=.86f*retained+.14f*p.w;
    return 1.f-expf(-f.strength*wet*outer*energy*(.022f+1.87f*lace));
}

// Evaluate the river directly, without the ocean breaker pulse. Preserve
// the mean grade and the identical displacement in queries and rendering.
static __global__ void surface(Forcing f,const float4* coordinates,float4* out,uint2* contact,float* depth) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.n*f.n)return;
    const auto p=f.bed[i],q=coordinates[i];
    depth[i]=p.x;
    if(contact)contact[i]={};
    const float H=f.height;
    const float edge=ramp(0.f,1.5f*f.step,q.w);
    const float gain=edge*(H>0.f?ramp(-.28f*H,1.75f*H,p.x):ramp(0.f,f.step,p.x));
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
    if(contact && H>0.f && p.x>-.52f*H && p.x<2.9f*H) {
        const float c=coverage(f,float(i%f.n),float(i/f.n),p);
        // Wetness belongs to exposed sand and the draining film. The
        // submerged bed is already attenuated by water transmission.
        const float wet=ramp(-.48f*H,.02f*H,p.x)*(1.f-ramp(.12f*H,.74f*H,p.x));
        const float afloat=ramp(-.18f*H,.16f*H,p.x);
        wash=c*afloat;
        contact[i].x=byteCoverage(wet) | (byteCoverage(c-wash)<<8) |
                     (byteCoverage(wet*(1.f-afloat))<<16);
    }
    out[i]=make_float4(level,gain,wash,contact?.66f*wash:rate);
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
    const float amount=coverage(f,x,z,p)*ramp(-.18f*f.height,.16f*f.height,p.x);
    // The envelope follows the current. The fine bubble layer is the
    // slower film caught on the bed, with a much shorter excursion.
    const float drift=.055f*fminf(3.f,f.speed*f.cycle);
    auto q=foamMotion(drift*p.y,drift*p.z,0.f);
    q.x=__float2uint_rn(65535.f*__saturatef(amount));
    contact[base+j]=q;
}

struct Band {
    unsigned* tiles=nullptr;
    unsigned count=0,rate=0;
    size_t samples() const {return rate?size_t(count)*(rate+1)*(rate+1):0;}
    void prepare(std::vector<float4>& data,const float4* guide,unsigned n,float dx,float H,
                 std::vector<unsigned>& active) {
        if(H<=0.f)return;
        const auto* sections=guide+n;
        const auto* coords=sections+n;
        const float scale=(n-1)/sections[n-1].y;
        const auto smooth=[](float t) {
            t=std::clamp(t,0.f,1.f);
            return t*t*(3.f-2.f*t);
        };
        for(unsigned z=1;z+1<n;++z)for(unsigned x=1;x+1<n;++x) {
            const unsigned i=z*n+x;
            auto& p=data[i];
            if(p.x<=-.8f*H)continue;
            const float u=std::clamp(coords[i].y*scale,0.f,float(n-1));
            const unsigned j=std::min(unsigned(u),n-2);
            const float tx=sections[j].z+(u-j)*(sections[j+1].z-sections[j].z);
            const float tz=sections[j].w+(u-j)*(sections[j+1].w-sections[j].w);
            const float gx=(data[i+1].x-data[i-1].x)*(.5f/dx);
            const float gz=(data[i+n].x-data[i-n].x)*(.5f/dx);
            const float slope=std::hypot(gx,gz),inv=1.f/std::max(.04f,slope);
            const float nx=gx*inv,nz=gz*inv,dot=nx*tx+nz*tz;
            const float lateral=dot*(1.f-smooth(p.x/(2.6f*H)));
            const float speed=.16f+.84f*smooth(p.x/(2.85f*H));
            p.y=speed*(tx-lateral*nx);
            p.z=speed*(tz-lateral*nz);
            const float impact=std::max(0.f,-dot);
            const float shear=smooth((slope-.065f)*3.f);
            const float shelter=1.f-.98f*smooth((dot-.02f)*1.75f);
            p.w=(.062f+.52f*shear+1.14f*impact)*shelter*smooth((p.x/H+.18f)*3.f)*
                (1.f-smooth((p.x/H-.35f)/1.48f));
        }
        // Include all corners straddling the band. Shared boundaries are
        // evaluated at the same coordinates in both adjacent tiles.
        for(unsigned z=0;z+1<n;++z)for(unsigned x=0;x+1<n;++x) {
            const unsigned i=z*n+x;
            const float a=data[i].x,b=data[i+1].x,c=data[i+n].x,d=data[i+n+1].x;
            if(std::min({a,b,c,d})<2.9f*H && std::max({a,b,c,d})>-.18f*H)active.push_back(i);
        }
        count=unsigned(active.size());
        // Bound extra storage per render bank to 6 MiB for broad flats.
        constexpr size_t limit=(6u<<20)/sizeof(uint2);
        rate=!count?0:count*25<=limit?4:count*9<=limit?2:0;
        if(!rate)active.clear();
    }

    ShoreField update(const Settings& s,unsigned n,const float4* data,const float4* guide,
                      float4* out,uint2* contact,cudaStream_t stream) const {
        const auto& a=s.shore;
        const float dx=a.width/(n-1),speed=a.current,loop=s.loopDuration*speed;
        const float cycle=wavePeriod(s);
        const float phase=s.time/cycle;
        auto frequency=[&](float length) {
            return loop>=.5f*length?6.28318531f*std::round(loop/length)/loop:
                   (loop>0.f?0.f:6.28318531f/length);
        };
        const float wavelength=std::max(5.f*dx,1.25f);
        const float3 k=make_float3(frequency(wavelength),frequency(1.41f*wavelength),frequency(2.25f*wavelength));
        const float drive=std::min(1.5f,.19f*speed*speed+1.9f*s.rmsHeight());
        const Forcing f{data,n,dx,a.height,speed,a.foam*drive,s.time,phase-std::floor(phase),cycle,k,
                        std::min(.65f*s.rmsHeight(),.006f*speed*speed)};
        const unsigned pixels=n*n;
        auto* depth=contact?reinterpret_cast<float*>(contact+pixels+samples()):reinterpret_cast<float*>(out+pixels);
        surface<<<(pixels+255)/256,256,0,stream>>>(f,guide+2*n,out,contact,depth);
        if(contact && samples())
            refine<<<(samples()+255)/256,256,0,stream>>>(f,tiles,count,rate,contact);
        const float lift=contact && a.foam>0.f?.036f*std::min(1.f,a.height):0.f;
        return {out,a.center[0]-.5f*a.width,a.center[1]-.5f*a.width,1.f/dx,n,contact,lift,depth,
                {guide,n,a.riverBlocks},contact?rate:0u};
    }
};
} // namespace zeno::water::shore::riverbank
