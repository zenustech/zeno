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
        // Preserve the fast thalweg while quiet banks freeze over.
        bias-=flow*.47f*speed/(speed+1.4f)*(influence?influence[i]:1.f);
        level=guide[2*n+i].x;
    }
    // Keep the excluded-cell sentinel out of the interpolated depth.
    out[i]=make_float3(bias,level,fminf(4.f,fmaxf(-4.f,terrain[i].x)));
}

// Intersect a sheet with the bisectors of the fracture sites. Work once
// per piece, in units of opening radius, never per hit or per grid vertex.
struct FractureCell {
    using Point=zeno_water_device::IcePoint;
    static constexpr unsigned capacity=16;
    unsigned count=4;
    Point edge[capacity]={{-2,-2},{-2,2},{2,2},{2,-2}};

    __device__ void clip(Point n,float offset) {
        if(count<3)return;
        Point next[capacity];
        unsigned size=0;
        Point a=edge[count-1];
        float da=a.x*n.x+a.z*n.z-offset;
        for(unsigned i=0;i<count;++i) {
            const Point b=edge[i];
            const float db=b.x*n.x+b.z*n.z-offset;
            if((da>0.f)!=(db>0.f) && size<capacity) {
                const float t=da/(da-db);
                next[size++]={a.x+t*(b.x-a.x),a.z+t*(b.z-a.z)};
            }
            if(db<=0.f && size<capacity)next[size++]=b;
            a=b;da=db;
        }
        count=size;
        for(unsigned i=0;i<count;++i)edge[i]=next[i];
    }

    __device__ void bisect(Point a,Point b) {
        clip({b.x-a.x,b.z-a.z},.5f*((b.x+a.x)*(b.x-a.x)+(b.z+a.z)*(b.z-a.z)));
    }

    // Keep sharp corners, remove tiny facets, then chip the longest
    // remaining edges. A radial inset preserves the fan's winding.
    __device__ Point finish(zeno_water_device::IcePlate& p,unsigned seed) {
        using namespace zeno_water_device;
        while(count>3) {
            float shortest=1.e20f;
            unsigned drop=0;
            for(unsigned i=0;i<count;++i) {
                const auto a=edge[i],b=edge[i+1==count?0:i+1];
                const float d=(b.x-a.x)*(b.x-a.x)+(b.z-a.z)*(b.z-a.z);
                if(d<shortest){shortest=d;drop=i;}
            }
            if(count<=PlateSides && shortest>.000025f)break;
            for(unsigned i=drop+1;i<count;++i)edge[i-1]=edge[i];
            --count;
        }
        if(count<3)return {};
        Point center{};
        float area=0.f;
        for(unsigned i=0;i<count;++i) {
            const auto a=edge[i],b=edge[i+1==count?0:i+1];
            const float d=a.z*b.x-a.x*b.z;
            area+=d;center.x+=d*(a.x+b.x);center.z+=d*(a.z+b.z);
        }
        if(area<.0007f)return {};
        center.x/=3.f*area;center.z/=3.f*area;
        p.radius=sqrtf(area*(.5f/3.14159265f));
        for(unsigned i=0;i<count;++i)
            edge[i]={(edge[i].x-center.x)/p.radius,(edge[i].z-center.z)/p.radius};
        while(count<PlateSides) {
            float longest=-1.f;
            unsigned split=0;
            for(unsigned i=0;i<count;++i) {
                const auto a=edge[i],b=edge[i+1==count?0:i+1];
                const float d=(b.x-a.x)*(b.x-a.x)+(b.z-a.z)*(b.z-a.z);
                if(d>longest){longest=d;split=i;}
            }
            const auto a=edge[split],b=edge[split+1==count?0:split+1];
            const unsigned h=foamHash(seed,count);
            const float t=.26f+.48f*float(h&255u)/255.f;
            const float chip=.985f-.11f*float(h>>24)/255.f;
            for(unsigned i=count;i>split+1;--i)edge[i]=edge[i-1];
            edge[split+1]={chip*(a.x+t*(b.x-a.x)),chip*(a.z+t*(b.z-a.z))};
            ++count;
        }
        for(unsigned i=0;i<PlateSides;++i)p.outline[i]=edge[i];
        return center;
    }
};

// Reconstruct from time and position on each evaluation, including seeks
// and backwards playback. No solver history is owned by a render bank.
static __global__ void icePlates(zeno_water_device::Surface surface,zeno_water_device::IceBreak* out,
        const float4* riverBed,const float* influence,float speed,float2 current) {
    using namespace zeno_water_device;
    const auto& w=surface.wakes[blockIdx.x].wake;
    const unsigned j=threadIdx.x;
    auto& b=out[blockIdx.x];
    b.plates[j]={};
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
    const unsigned key=foamHash(surface.ice.seed,blockIdx.x);
    if(impact && j<ImpactFacets) {
        // Irregular perimeter with its long axis aligned to the impactor.
        const unsigned h=foamHash(key,j+PlateCount);
        const float angle=6.2831853f*(j+.46f*float(h&255u)/255.f)/ImpactFacets;
        const float scale=1.f/(.78f+.26f*float(h>>24)/255.f);
        const float stretch=1.f+.21f*__saturatef((w.entryAspect-1.f)*.5f);
        const float u=cosf(angle)*scale/stretch,v=sinf(angle)*scale*stretch;
        b.facets[j]={w.fx*u-w.fz*v,w.fz*u+w.fx*v};
    }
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
    if(w.iceLoad<1.f)return;
    const float row=first+float(j/2);
    const unsigned seed=impact?foamHash(key,j):foamHash(key+(j&1u),__float_as_uint(row));
    const float a=float(seed&1023u)/1024.f,c=float((seed>>10)&1023u)/1024.f;
    const float rand=float(seed>>20)/4096.f;
    auto& p=b.plates[j];
    FractureCell cell;
    float t=age;
    float yaw;
    if(impact) {
        // Many small chips at contact, larger intact slabs at the rim.
        __shared__ IcePoint sites[PlateCount];
        const float angle=2.39996323f*j+1.43f*a;
        const float r=powf((j+.14f+.72f*c)/PlateCount,.79f);
        sites[j]={r*cosf(angle),r*sinf(angle)};
        __syncthreads();
        for(const auto n:b.facets)cell.clip(n,1.f);
        for(unsigned i=0;i<PlateCount;++i)if(i!=j)cell.bisect(sites[j],sites[i]);
        const auto center=cell.finish(p,seed);
        if(!p.radius)return;
        const float size=__saturatef(p.radius*4.5f);
        const float impulse=__saturatef((w.iceLoad-1.f)*.52f);
        const float loosen=1.f-expf(-t*3.8f);
        const float entrained=1.f-(.11f+.47f*rand)*size;
        const float scatter=(.045f+.105f*impulse)*(1.f-.65f*size)*loosen;
        p.x=b.dx*entrained+radius*(center.x+scatter*(a-.5f));
        p.z=b.dz*entrained+radius*(center.z+scatter*(c-.5f));
        p.radius*=radius*(.97f-loosen*(.06f+.13f*impulse+.15f*(1.f-size)*rand));
        yaw=(a-.5f)*loosen*(1.6f-1.13f*size);
    } else {
        // Recreate neighbours beyond the two ends of the rolling window
        // so a row always has the same shape while the boat advances.
        const float pitch=fminf(1.4f,step/radius);
        auto site=[&](int offset,unsigned side) {
            const unsigned h=foamHash(key+side,__float_as_uint(row+offset));
            return IcePoint{pitch*(offset+.13f+.74f*float(h&1023u)/1024.f),
                            (side?-.1f:.1f)*(1.6f+6.9f*float((h>>10)&1023u)/1024.f)};
        };
        const auto start=site(0,j&1u);
        cell.clip({0,1},1.f);cell.clip({0,-1},1.f);
        for(int k=-2;k<=2;++k)for(unsigned side=0;side<2;++side)
            if(k || side!=(j&1u))cell.bisect(start,site(k,side));
        const auto center=cell.finish(p,seed);
        if(!p.radius)return;
        const float axis=row*step+center.x*radius-along;
        t=fmaxf(0.f,(bow-axis)/w.speed);
        const float push=1.f-expf(-2.4f*t);
        const float side=radius*(center.z*(.76f-.28f*push)+(j&1u?-1.f:1.f)*(.13f+.31f*push));
        p.x=axis*w.fx-side*w.fz;p.z=axis*w.fz+side*w.fx;
        p.radius*=radius*(.42f+.39f*rand);
        yaw=atan2f(w.fz,w.fx)+(a-.5f)*2.9f*push;
    }
    p.c=cosf(yaw);p.s=sinf(yaw);
    // A rigid plane rides the FFT at its centre, with a damped heave
    // around the hydrostatic freeboard already provided by freezeWater.
    const auto wave=sample(surface,w.x+p.x,w.z+p.z);
    const float kick=expf(-1.85f*t)*sinf(t*sqrtf(9.81f/fmaxf(.02f,p.radius*.21f))*(.8f+.39f*c));
    const float roll=(.08f+.17f*rand)*kick;
    p.lift=fminf(.06f,fmaxf(-.06f,wave.height))+fminf(.05f,.32f*p.radius)*kick*(.35f+.65f*a);
    const float scale=fminf(1.f,.21f/p.radius);
    p.dx=scale*(.055f*tanhf(wave.dx*10.f)+roll*cosf(6.28f*c));
    p.dz=scale*(.055f*tanhf(wave.dz*10.f)+roll*sinf(6.28f*c));
    p.seed=seed;
}

// Solve short-range contacts from the same time sample on every seek.
// Each lane reads a common snapshot, then applies its half of each contact.
// Light pieces can raft up on the shoulders of heavier neighbours.
static __global__ void settlePlates(zeno_water_device::Surface s,zeno_water_device::IceBreak* out) {
    using namespace zeno_water_device;
    constexpr unsigned count=PlateCount;
    const unsigned i=threadIdx.x;
    auto& b=out[blockIdx.x];
    auto& p=b.plates[i];
    const auto& w=s.wakes[blockIdx.x].wake;
    if(!b.life || w.iceLoad<1.f)return;
    const bool impact=w.impulseDuration>0.f;
    const float axis=p.x*w.fx+p.z*w.fz;
    const float bow=fmaxf(.5f*w.hullLength,w.width)-.81f*b.radius;
    const float age=impact?w.phase:(bow-axis)/w.speed;
    const float heal=s.ice.refreeze;
    const float life=heal>0.f?1.f-wakeRamp((age/heal-.45f)/.55f):1.f;
    // Release pieces as the opening reaches them. Reweld from the outside
    // in, damping roll and closing the gaps before retiring the geometry.
    const float f=impact?__saturatef((p.x*b.dx+p.z*b.dz)/fmaxf(1.e-6f,b.dx*b.dx+b.dz*b.dz)):0.f;
    const float x=impact?f*b.dx:w.fx*fminf(bow,fmaxf(-w.length,axis));
    const float z=impact?f*b.dz:w.fz*fminf(bow,fmaxf(-w.length,axis));
    const float dist=impact?iceRim(b,p.x-x,p.z-z).value:hypotf(p.x-x,p.z-z);
    const float aperture=b.radius*life*(impact?wakeRamp(age/.19f):1.f);
    const float radius=p.radius;
    p.radius*=wakeRamp((aperture-dist+.36f*radius)/fmaxf(.001f,1.08f*radius));
    __shared__ float3 sites[count];
    float stack=0.f;
    for(int pass=0;pass<4;++pass) {
        sites[i]=make_float3(p.x,p.z,p.radius);
        __syncthreads();
        float dx=0.f,dz=0.f;
        if(p.radius>0.f) {
            for(unsigned j=0;j<count;++j) {
                const auto q=sites[j];
                if(j==i || !q.z)continue;
                const float u=p.x-q.x,v=p.z-q.y;
                const float r=p.radius+q.z;
                const float d=sqrtf(u*u+v*v+1.e-8f);
                const float overlap=(impact?.79f:.84f)*r-d;
                if(overlap<=0.f)continue;
                const float ride=p.radius<q.z?wakeRamp(3.6f*overlap/r):0.f;
                stack=fmaxf(stack,ride);
                const float scale=.73f*(1.f-.76f*ride)*overlap*q.z/(d*r);
                dx+=u*scale;dz+=v*scale;
            }
        }
        __syncthreads();
        p.x+=dx;p.z+=dz;
        // Keep the contact footprint clear of fragments at breakthrough.
        // Neighbours can still stack along its perimeter.
        if(impact && p.radius>0.f) {
            const float distance=hypotf(p.x,p.z);
            const float keep=w.width*.67f+1.08f*p.radius;
            if(distance<keep) {
                const float inv=keep/fmaxf(.0001f,distance);
                p.x*=inv;p.z*=inv;
            }
        }
    }
    if(!p.radius)return;
    const float clearance=aperture-(impact?iceRim(b,p.x-x,p.z-z).value:hypotf(p.x-x,p.z-z));
    const float weld=wakeRamp((clearance+.10f*p.radius)/(.86f*p.radius));
    p.radius*=weld;
    if(!p.radius)return;
    // Contacts use a disk, but a long corner can reach well beyond it.
    // Fit the rotated outline to the opening with one uniform scale so
    // reprojection still maps every point with the previous pose and radius.
    if(impact) {
        for(const auto n:b.facets) {
            const float u=n.x*p.c+n.z*p.s,v=n.z*p.c-n.x*p.s;
            float reach=0.f;
            for(const auto q:p.outline)reach=fmaxf(reach,q.x*u+q.z*v);
            const float room=aperture-n.x*(p.x-x)-n.z*(p.z-z);
            p.radius=fminf(p.radius,room/fmaxf(reach,1.e-6f));
        }
    } else {
        // The hull cut is a capsule. Use convexity of distance to its
        // centreline to bound how far each corner can travel from the centre.
        auto distance=[&](float u,float v) {
            const float t=fminf(bow,fmaxf(-w.length,u*w.fx+v*w.fz));
            return hypotf(u-t*w.fx,v-t*w.fz);
        };
        const float center=distance(p.x,p.z);
        float reach=center;
        for(const auto q:p.outline) {
            const float u=p.x+p.radius*(q.x*p.c-q.z*p.s);
            const float v=p.z+p.radius*(q.x*p.s+q.z*p.c);
            reach=fmaxf(reach,distance(u,v));
        }
        if(reach>aperture)p.radius*=__saturatef((aperture-center)/fmaxf(1.e-6f,reach-center));
    }
    if(p.radius<=0.f){p.radius=0.f;return;}
    const float px=w.x+p.x,pz=w.z+p.z;
    Sample base{};IceSample layer{};
    // s has the undamaged ice field, including bathymetry and any mask.
    freezeWater(s,px,pz,base,nullptr,nullptr,nullptr,nullptr,&layer);
    const float lock=layer.solid*wakeRamp(layer.thickness/.025f);
    p.radius*=lock;
    // Retire a closing cell before its bevel rounds across the fan centre.
    const float precision=64.f*1.1920929e-7f*fmaxf(fabsf(px),fabsf(pz));
    if(p.radius<fmaxf(.00005f,precision)) {p.radius=0.f;return;}
    const float release=lock*weld*wakeRamp(life*2.f);
    p.draft=layer.thickness*release;
    p.snow=layer.snowDepth*release;
    p.lift=release*(p.lift+.82f*stack*p.draft);
    p.top=base.height+p.lift-(1.f-weld)*layer.thickness*.14f;
    p.dx=release*(p.dx+.18f*stack*p.c);
    p.dz=release*(p.dz+.18f*stack*p.s);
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
    if(i.pack) {
        field.pack=1;
        field.drift=make_float2(s.conditions.current[0]*s.time,s.conditions.current[1]*s.time);
        field.ridgeHeight=i.ridgeHeight;
    }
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
    if(!i.mask.empty()) {
        auto* mask=storage+(i.resistance>0.f?d.wakeCount*sizeof(zeno_water_device::IceBreak):0);
        Swash::check(cudaMemcpyAsync(mask,i.mask.data(),i.mask.size(),cudaMemcpyHostToDevice,stream));
        field.mask=mask;
    }
    if(d.wakeCount && i.resistance>0.f) {
        using namespace zeno_water_device;
        auto* breaks=reinterpret_cast<IceBreak*>(storage);
        field.refreeze=i.refreezeTime;
        icePlates<<<d.wakeCount,2*IceRows,0,stream>>>(d,breaks,n && solver->river?solver->riverBed:nullptr,
            n?solver->mix:nullptr,s.shore.current,make_float2(s.conditions.current[0],s.conditions.current[1]));
        Swash::check(cudaGetLastError());
        settlePlates<<<d.wakeCount,2*IceRows,0,stream>>>(d,breaks);
        Swash::check(cudaGetLastError());
        field.breaks=breaks;
    }
}
}
