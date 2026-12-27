#pragma once
#include "WaterSwash.cuh"

namespace zeno::water::shore {
// Snapshot the quantities needed by ice. The solver's scratch
// terrain and current atlas may be reused while the last bank is in flight.
static __global__ void iceBed(float3* out,unsigned n,const float4* terrain,
                              const float4* riverBed,const float4* guide,const float* influence,
                              float current,float shore,float flow) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n)return;
    const float depth=fmaxf(0.f,terrain[i].x);
    float bias=shore*(.34f/(1.f+depth*2.5f)-.075f);
    float level=0.f;
    if(guide) {
        const float4 v=riverBed[i];
        const float speed=current*sqrtf(v.y*v.y+v.z*v.z);
        bias-=flow*.38f*speed/(speed+1.4f)*(influence?influence[i]:1.f);
        level=guide[2*n+i].x;
    }
    // Keep the excluded-cell sentinel out of the interpolated depth.
    out[i]=make_float3(bias,level,fminf(4.f,fmaxf(-4.f,terrain[i].x)));
}

// Reconstruct from time and position on each evaluation, including seeks
// and backwards playback. No solver history is owned by a render bank.
static __global__ void icePlates(zeno_water_device::Surface surface,zeno_water_device::IceBreak* out,
        const float4* riverBed,const float* influence,float speed,float2 current) {
    using namespace zeno_water_device;
    const auto& w=surface.wakes[blockIdx.x].wake;
    const unsigned j=threadIdx.x;
    auto& b=out[blockIdx.x];
    const bool impact=w.impulseDuration>0.f;
    const float age=w.phase,heal=surface.ice.refreeze;
    const float life=impact && heal>0.f?1.f-wakeRamp((age/heal-.45f)/.55f):1.f;
    const bool active=w.iceLoad>0.f && (impact?(age>=0.f && life>0.f):w.speed>0.f);
    if(!j)b.life=active?life:0.f;
    if(!active)return;
    const float radius=w.width*(impact?2.1f+fminf(2.f,.76f*w.iceLoad):1.18f);
    const float bow=fmaxf(.5f*w.hullLength,w.width);
    const float step=fmaxf(.64f*w.width,(w.length+bow)/(IceRows-3));
    const float along=w.x*w.fx+w.z*w.fz;
    const float first=floorf((along-w.length)/step)-1.f;
    if(!j) {
        b.radius=radius;
        b.rowLength=step;
        b.firstRow=first;
        float x=w.x,z=w.z;
        if(impact && w.iceLoad>=1.f) {
            // Follow the authored current through bends. Bound travel to the
            // local interaction domain and stop at the bank.
            const auto& g=surface.shore;
            const float dt=fminf(age,30.f)/24.f;
            for(int k=0;k<24;++k) {
                float vx=current.x,vz=current.y;
                if(riverBed) {
                    const float u=(x-g.x)*g.scale,v=(z-g.z)*g.scale;
                    if(u<0 || v<0 || u>=g.size-1 || v>=g.size-1)break;
                    const auto cell=riverbank::at({riverBed,g.size},u,v);
                    if(cell.x<=0.f)break;
                    const float f=speed*(influence?influence[unsigned(v)*g.size+unsigned(u)]:1.f);
                    vx+=cell.y*f;vz+=cell.z*f;
                }
                const float dx=x-w.x+vx*dt,dz=z-w.z+vz*dt;
                if(dx*dx+dz*dz>w.length*w.length)break;
                x+=vx*dt;z+=vz*dt;
            }
        }
        b.dx=x-w.x;b.dz=z-w.z;
    }
    __syncthreads();
    if(w.iceLoad<1.f || (impact && j>=ImpactPlates))return;
    const float row=first+float(j/2);
    const unsigned seed=foamHash(surface.ice.seed+blockIdx.x,impact?j:2u*__float_as_uint(row)+(j&1u));
    const float a=float(seed&1023u)/1024.f,c=float((seed>>10)&1023u)/1024.f;
    const float rand=float(seed>>20)/4096.f;
    auto& p=b.plates[j];
    float t=age;
    if(impact) {
        const float angle=6.283185307f*(j+.74f*a)/ImpactPlates;
        const float spread=radius*(.32f+.31f*c+.22f*(1.f-expf(-2.6f*t)));
        // Smaller fragments entrain sooner. A single translation would
        // preserve the initial ring all the way down a river.
        const float entrained=1.f-.58f*rand*rand;
        p.x=b.dx*entrained+cosf(angle)*spread;p.z=b.dz*entrained+sinf(angle)*spread;
        p.radius=radius*(.082f+.18f*rand);
    } else {
        // Rows are anchored in world distance, so advancing the hull pushes
        // plates laterally instead of dragging a pattern along with it.
        const float axis=(row+.22f+.56f*a)*step-along;
        t=fmaxf(0.f,(bow-axis)/w.speed);
        const float side=radius*(.34f+.24f*c+.34f*(1.f-expf(-1.8f*t)))*(j&1?1.f:-1.f);
        p.x=axis*w.fx+side*w.fz;p.z=axis*w.fz-side*w.fx;
        p.radius=fminf(.41f*radius,step*(.24f+.32f*rand));
    }
    const float yaw=6.28f*rand+(a-.5f)*3.6f*(1.f-expf(-t));
    p.c=cosf(yaw);p.s=sinf(yaw);
    // A rigid plane rides the FFT at its centre, with a damped heave
    // around the hydrostatic freeboard already provided by freezeWater.
    const auto wave=sample(surface,w.x+p.x,w.z+p.z);
    const float kick=expf(-1.85f*t)*sinf(t*sqrtf(9.81f/fmaxf(.045f,p.radius*.21f)));
    const float roll=.18f*kick;
    p.lift=fminf(.06f,fmaxf(-.06f,wave.height))+.075f*radius/(1.f+radius)*kick;
    const float scale=fminf(1.f,.21f/p.radius);
    p.dx=scale*(.08f*tanhf(wave.dx*10.f)+roll*p.c);
    p.dz=scale*(.08f*tanhf(wave.dz*10.f)+roll*p.s);
}

inline size_t iceBytes(const Settings& s,unsigned n) {
    if(s.ice.amount<=0.f)return 0;
    const size_t plates=s.ice.resistance>0.f?s.wakes.size()*sizeof(zeno_water_device::IceBreak):0;
    return size_t(n)*n*sizeof(float3)+plates+s.ice.mask.size();
}

inline void prepareIce(zeno_water_device::Surface& d,const Settings& s,const Swash* solver,
                       unsigned char* storage,cudaStream_t stream) {
    const auto& i=s.ice;
    if(i.amount<=0.f)return;
    auto& field=d.ice;
    field={i.amount,i.thickness,i.patchSize,i.shore,i.flow,i.slush,i.seed,i.width,i.height,
           nullptr,nullptr,i.clarity,i.bubbles,i.cracks};
    field.snowCover=s.iceSnow();
    if(field.snowCover>0.f) {
        const auto& w=s.weather.wind;
        const float inv=1.f/std::sqrt(.32f+w[0]*w[0]+w[1]*w[1]);
        field.snowWind=make_float2(w[0]*inv,w[1]*inv);
        field.snowSeed=s.weather.seed;
    }
    const unsigned n=d.shore.size;
    if(n) {
        auto* bed=reinterpret_cast<float3*>(storage);
        iceBed<<<(n*n+255)/256,256,0,stream>>>(bed,n,solver->terrain,solver->riverBed,
            solver->river,solver->mix,s.shore.current,i.shore,i.flow);
        Swash::check(cudaGetLastError());
        field.bed=bed;
        storage+=size_t(n)*n*sizeof(float3);
    }
    if(d.wakeCount && i.resistance>0.f) {
        using namespace zeno_water_device;
        auto* breaks=reinterpret_cast<IceBreak*>(storage);
        field.refreeze=i.refreezeTime;
        icePlates<<<d.wakeCount,2*IceRows,0,stream>>>(d,breaks,n && solver->river?solver->riverBed:nullptr,
            n?solver->mix:nullptr,s.shore.current,make_float2(s.conditions.current[0],s.conditions.current[1]));
        Swash::check(cudaGetLastError());
        field.breaks=breaks;
        storage+=d.wakeCount*sizeof(IceBreak);
    }
    if(!i.mask.empty()) {
        Swash::check(cudaMemcpyAsync(storage,i.mask.data(),i.mask.size(),cudaMemcpyHostToDevice,stream));
        field.mask=storage;
    }
}
}
