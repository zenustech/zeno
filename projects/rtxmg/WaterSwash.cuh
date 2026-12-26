#pragma once
#include "WaterShore.cuh"
#include "WaterRiverBank.cuh"

namespace zeno::water::shore {

// Sparse finite-volume grid.
// A missing neighbour is a closed face. The offshore rim is wave-driven.
struct Cell {
    int west,east,south,north;
    unsigned texel;
    float depth;
};
struct Sheet {
    float h;        // water column above the bed, metres
    float foam;     // suspended foam concentration
    float wet;      // retained moisture
    float residue;  // foam stranded on the falling edge
    struct { float x,y; } drift; // parcel displacement for bubble detail
    float fresh;    // remaining young fraction of the suspended foam
    float surfaced; // bubble concentration that has reached the surface
};
struct State {
    const Cell* cells;
    unsigned count;
    float dt;
    Forcing sea;
    float2* velocity;
};
static __global__ void still(State s,Sheet* sheet) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.count)return;
    const float h=fmaxf(0.f,s.cells[i].depth);
    sheet[i]={h,0.f,h>0.f?1.f:0.f,0.f,{0,0},0.f,0.f};
    s.velocity[i]=make_float2(0,0);
}
// Reconstruct each side above the higher bed. At rest both columns
// match, including at a dry cell, so the net pressure and flux vanish.
static __global__ void transport(State s,const Sheet* sheet,Sheet* next,float2* flow,
                                 const float4* map,float time) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.count)return;
    const Cell c=s.cells[i];
    const Sheet a=sheet[i];
    const float dt=s.dt,ratio=dt/s.sea.step,H=s.sea.height;
    // Bound wave travel per step even for extremely fine depth maps.
    const float g=fminf(9.81f,.058f/(H*ratio*ratio));
    const float2 v=s.velocity[i];
    float2 driftFlux{};
    float mass=0.f,bubbles=0.f,youngFlux=0.f,skinFlux=0.f,mx=0.f,mz=0.f;
    const auto face=[&](int j,float nx,float nz) {
        if(j<0)return;
        const Sheet b=sheet[j];
        const float2 u=s.velocity[j];
        const float dh=c.depth-s.cells[j].depth;
        const float l=fmaxf(0.f,a.h-fmaxf(0.f,dh)),r=fmaxf(0.f,b.h+fminf(0.f,dh));
        const float vl=nx*v.x+nz*v.y,vr=nx*u.x+nz*u.y;
        const float speed=fmaxf(fabsf(vl)+sqrtf(g*l),fabsf(vr)+sqrtf(g*r));
        // Opposite faces use the same limited mass flux with opposite
        // signs. The donor cannot empty more than one quarter per face.
        const float q=fminf(.24f*l/ratio,fmaxf(-.24f*r/ratio,.5f*(l*vl+r*vr+speed*(l-r))));
        const float pressure=.25f*g*(r*r-l*l);
        const float viscosity=.28f*speed*fminf(l,r);
        mass+=q;
        bubbles+=q*(q>0.f?a.foam:b.foam);
        youngFlux+=q*(q>0.f?a.fresh:b.fresh);
        skinFlux+=q*(q>0.f?a.surfaced:b.surfaced);
        driftFlux.x+=q*(q>0.f?a.drift.x:b.drift.x);
        driftFlux.y+=q*(q>0.f?a.drift.y:b.drift.y);
        mx+=q*(q>0.f?v.x:u.x)+nx*pressure+viscosity*(v.x-u.x);
        mz+=q*(q>0.f?v.y:u.y)+nz*pressure+viscosity*(v.y-u.y);
    };
    face(c.west,-1,0);face(c.east,1,0);face(c.south,0,-1);face(c.north,0,1);
    const float delta=-ratio*mass;
    float h=fmaxf(0.f,a.h+delta);
    const float inv=1.f/fmaxf(.003f,h);
    const float carried=__saturatef((a.surfaced*a.h-ratio*skinFlux)*inv);
    float vx=(a.h*v.x-ratio*mx)*inv,vz=(a.h*v.y-ratio*mz)*inv;
    float froth=__saturatef((a.foam*a.h-ratio*bubbles)/fmaxf(h,.0006f))*expf(-dt*.74f);
    // Air entrainment where an incoming bore meets the backwash.
    const float churn=fmaxf(0.f,delta-.12f*H*dt)/(.075f*H+.54f*h);
    froth+=__saturatef(.54f*churn)*(1.f-froth);
    // Newly entrained air initially scatters as a dense layer. Advect
    // its concentration, then let fine bubbles coalesce into a thin film.
    float young=__saturatef((a.fresh*a.h-ratio*youngFlux)*inv)*expf(-dt*2.7f);
    young+=(1.f-young)*__saturatef(.54f*churn);
    if(c.depth>.18f*H) {
        const unsigned k=c.texel,n=s.sea.n;
        const float4 wave=incident<false>(s.sea,k,map[k],time,1.f);
        const float relax=1.f-expf(-dt*21.f*ramp(.18f,.57f,c.depth/H));
        // The direction of travel turns with the refracted wavefront.
        const float x=map[k+1].y-map[k-1].y,z=map[k+n].y-map[k-n].y;
        // Remove the mean head of the asymmetric surf pulse. Otherwise
        // a persistent onshore current floods the backwash zone.
        const float surge=.78f*wave.x-.14f*H*map[k].z*ramp(.7f,.3f,c.depth/H);
        const float speed=(surge-.055f*H*map[k].z)*sqrtf(g/c.depth)*rsqrtf(x*x+z*z+1.e-9f);
        vx+=relax*(x*speed-vx);vz+=relax*(z*speed-vz);
        h+=relax*(fmaxf(0.f,c.depth+surge)-h);
        young+=relax*(.86f*wave.z-young);
        froth+=relax*(.86f*wave.z-froth);
    }
    const float speed=sqrtf(vx*vx+vz*vz);
    // More drag in shallow sand pockets breaks up the moving front.
    const float bed=.011f+.058f*hash(c.texel%s.sea.n,c.texel/s.sea.n);
    const float drag=1.f+dt*(.19f+bed*speed/fmaxf(.005f,h));
    const float damp=fminf(h/((h+.0007f)*drag),.20f/(ratio*(speed+1.e-6f)));
    flow[i]=make_float2(damp*vx,damp*vz);
    // Thin water seeps into the bed. Stranded bubbles disappear sooner
    // than the wet sheen, or are picked up by the next advancing front.
    if(c.depth<.025f*H)h=fmaxf(0.f,h-dt*.009f*(1.f-ramp(0,.035f,h)));
    const float wet=fmaxf(ramp(.0006f,.013f,h),a.wet*expf(-dt*.21f));
    const float deposited=fmaxf(a.residue*expf(-dt*.84f),froth*ramp(.0005f,.01f,h));
    // Carry material coordinates with the same donor flux as the water.
    // Relax the offset as bubbles disperse so shear cannot stretch the
    // fine pattern indefinitely. Incoming boundary water has zero offset.
    const float retain=expf(-dt*1.42f);
    const auto drift=[&](float prev,float flux,float velocity){
        const float offset=retain*((a.h*prev-ratio*flux)*inv+dt*velocity);
        return fminf(7.f,fmaxf(-7.f,offset));
    };
    // Let entrained air rise over a fraction of a second. Integrate with
    // the water flux so the response follows the bore at any render rate.
    const float surfaced=carried+(1.f-expf(-dt*10.f))*(froth-carried);
    next[i]={h,froth,wet,deposited,{drift(a.drift.x,driftFlux.x,flow[i].x),
                                   drift(a.drift.y,driftFlux.y,flow[i].y)},fminf(froth,young),surfaced};
}

static __global__ void publishSheet(State s,const Sheet* sheet,const Sheet* previous,const float2* previousFlow,const float4* map,
                                   float4* wave,uint2* contact,float strength,float fraction,bool lake) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.count)return;
    const Cell c=s.cells[i];
    const auto a=sheet[i],b=previous[i];
    const auto lerp=[&](float v0,float v1){return v0+fraction*(v1-v0);};
    const unsigned k=c.texel;
    const float H=s.sea.height;
    const float blend=map[k].w*(1.f-ramp(.25f,.66f,c.depth/H))*ramp(-.79f,-.53f,c.depth/H);
    float4 w=wave[k];

    const float x=float(k%s.sea.n)*s.sea.step,z=float(k/s.sea.n)*s.sea.step;
    const float pocket=noise(2.4f*x,2.4f*z)*.57f+noise(6.5f*x,6.5f*z)*.43f;
    // Reconstruct both endpoints of the film before interpolating time.
    // A compact 3x3 binomial stencil follows the free surface across a
    // sloping bed. Block dry steps and preserve a resting water level.
    float2 filtered=make_float2(0.f,0.f);
    const float froth=lerp(b.foam,a.foam),residue=lerp(b.residue,a.residue);
    float filmFoam=froth,beachFoam=residue;
    const auto neighbour=[&](int j,float weight) {
        if(j<0)return;
        const float bed=c.depth-s.cells[j].depth;
        const auto column=[&](float here,float other) {
            const float diff=other+bed-here;
            return fminf(other,fmaxf(-here,diff));
        };
        filtered.x+=weight*column(b.h,previous[j].h);
        filtered.y+=weight*column(a.h,sheet[j].h);
        filmFoam+=weight*(lerp(previous[j].foam,sheet[j].foam)-froth);
        beachFoam+=weight*(lerp(previous[j].residue,sheet[j].residue)-residue);
    };
    const float band=fminf(.12f,.12f*H);
    if(fminf(a.h,b.h)<band) {
        neighbour(c.west,.125f);neighbour(c.east,.125f);
        neighbour(c.south,.125f);neighbour(c.north,.125f);
        const auto corners=[&](int j) {
            if(j<0)return;
            neighbour(s.cells[j].west,.0625f);neighbour(s.cells[j].east,.0625f);
        };
        corners(c.south);corners(c.north);
    }
    const auto reconstruct=[&](float depth,float adjustment) {
        return depth+adjustment*(1.f-ramp(.4f*band,band,depth));
    };
    const float h0=reconstruct(b.h,filtered.x),h1=reconstruct(a.h,filtered.y);
    const float h=lerp(h0,h1);
    const float film=1.f-ramp(.005f,.17f,h);
    // Keep the dry surface below the bed and vary the clearance smoothly
    // without letting sand texture noise alone create a wet cell.
    const float clearance=fminf(.014f,.12f*band)*(1.5f-pocket);
    const auto thickness=[&](float depth) {
        return depth-clearance*(1.f-ramp(0.f,.5f*band,depth));
    };
    // On mesh banks, interpolating the elevation of a completely dry
    // sample can bridge a crease and leave a suspended film. Return the
    // empty part of the run-up to the still plane below the bank.
    const float retreat=lake && c.depth<0.f ? -c.depth*(1.f-ramp(0.f,.5f*band,h)) : 0.f;
    const float level=thickness(h)-c.depth-retreat;
    const float dx=lerp(b.drift.x,a.drift.x),dz=lerp(b.drift.y,a.drift.y);
    // Move floating clumps with the bubbles inside them. Preserve the
    // transfer to wet sand until the foam is completely afloat.
    const float riding=ramp(.56f*band,band,h);
    constexpr float entrainment=.45f;
    // The rising face sweeps across the foam even with little horizontal
    // motion. Use the change during a solver step, independent of playback.
    const float u=entrainment*(a.drift.x-b.drift.x),v=entrainment*(a.drift.y-b.drift.y);
    const float rise=(thickness(h1)-thickness(h0))/s.dt;
    // The drift is a relaxed offset. In the dense breaking front the foam
    // itself travels faster. Include the actual transport velocity until
    // the freshly entrained bubbles disperse.
    const float vx=lerp(previousFlow[i].x,s.velocity[i].x);
    const float vz=lerp(previousFlow[i].y,s.velocity[i].y);
    const float crest=ramp(.12f,.4f,froth);
    const float speed2=(u*u+v*v)/(s.dt*s.dt)+4.f*rise*rise+
                       crest*(vx*vx+vz*vz);
    const float travel=1.f-(1.f-entrainment)*riding;
    const float streak=noise(2.3f*(x-travel*dx),2.3f*(z-travel*dz));
    const float lace=ramp(.26f,.78f,.70f*streak+.30f*pocket+.14f*froth);
    // Use one foam coverage for the translucent sheet and the sand that
    // shows through it. Transfer it gradually above the intersection, so
    // switching the primary hit cannot replace an opaque white rim at once.
    const float sandPores=ramp(.335f,.715f,pocket);
    const float afloat=ramp(.04f*band,.56f*band,h);
    // The stencil may reach dry sand ahead of an incoming wave. Only
    // bubbles left behind by receding water can remain on exposed grains.
    const float stranded=fmaxf(0.f,fminf(residue,beachFoam)-froth);
    const float trapped=1.48f*stranded*sandPores;
    const float carried=filmFoam*(.25f+.65f*sandPores);
    const float bubbles=trapped+ramp(0.f,.38f*band,h)*(carried-trapped);
    // Bubbles suspended beneath the surface froth show through gaps.
    // Let them fade with the transported concentration, without flattening
    // the brighter crests or leaving a veil on clear water.
    const float gap=1.f-lace;
    const float suspended=.34f*riding*gap*gap;
    const float pattern=.08f+(1.17f-.06f*riding)*lace+suspended;
    // Recover the mean coverage when the front outruns the clump detail.
    const float blur=riding*(1.f-rsqrtf(1.f+6.25f*speed2));
    const float visible=froth+.85f*riding*(lerp(b.surfaced,a.surfaced)-froth);
    const float floating=visible*(pattern+blur*(.78f-pattern)+.82f*film);
    const float loose=ramp(.055f*band,.8f*band,h);
    const float fresh=lerp(b.fresh,a.fresh);
    const float youth=fresh/(.024f+froth);
    const float density=fmaxf(0.f,strength*(bubbles+loose*(floating-bubbles)));
    // Interpolate the optical depth of the young and drained layers.
    // Leave the thin film on the beach on its existing coverage curve.
    const float transmittance=expf(-density*(.78f+.89f*youth));
    const float coverage=__saturatef(density+riding*(1.f-transmittance-density));
    const float fringe=coverage*afloat;
    w.x+=blend*(level-w.x);
    if(contact) {
        // Young wet foam is supported by the aerated column. The film
        // collapses as the water drains, before it reaches the dry beach.
        const float volume=strength*(.38f*filmFoam+.62f*fresh);
        const float thickness=fminf(.032f*H,.30f*h);
        w.x+=blend*riding*thickness*volume/(.45f+volume);
    }
    w.y*=1.f-blend*film;
    w.z+=blend*(fringe-w.z);
    const float cloud=1.f-expf(-1.65f*strength*riding*(.5f*froth+.5f*fresh));
    w.w+=blend*((contact?cloud:rise)-w.w);
    wave[k]=w;
    if(contact) {
        const float strands=coverage-fringe;
        // The advancing film wets neighbouring grains even where the
        // remaining water is too shallow for a visible triangle.
        float wet=lerp(b.wet,a.wet);
        const auto soak=[&](int j) {
            if(j>=0)wet=fmaxf(wet,(.34f+.4f*pocket)*lerp(previous[j].wet,sheet[j].wet));
        };
        if(wet<1.f) {
            soak(c.west);soak(c.east);soak(c.south);soak(c.north);
        }
        const auto outer=contact[k];
        const float coast=1.f-blend;
        // Retained bubbles move less than the clumps carried by the bore.
        // Filter against this same excursion so fine structure survives
        // the fast front without crawling across the draining film.
        constexpr float filmDrift=.30f;
        const float driftWeight=filmDrift*entrainment*blend;
        auto motion=foamMotion(dx*driftWeight+coast*float(short(outer.y&65535u))/4096.f,
                               dz*driftWeight+coast*float(short(outer.y>>16))/4096.f,
                               filmDrift*sqrtf(speed2)*blend+coast*float(outer.x>>24)/64.f);
        motion.x|=byteCoverage(wet*blend) | (byteCoverage(strands*blend)<<8) |
                  (byteCoverage(film*blend)<<16);
        contact[k]=motion;
    }
}



// Work and checkpoint storage belong to the water stream. Rays see only
// the published height field and material map in the selected render bank.
struct Swash {
    Map map;
    State state{};
    Sheet* current=nullptr;
    Sheet* previous=nullptr;
    Sheet* initial=nullptr;
    float2* previousFlow=nullptr;
    float2* initialFlow=nullptr;
    float4* terrain=nullptr;
    float4* river=nullptr;
    float4* riverBed=nullptr;
    float* mix=nullptr;
    riverbank::Band bank;
    const Patch* roots=nullptr;
    int frequency=0;
    int64_t tick=0,checkpoint=0;
    bool seeded=false;
    size_t pixels() const {return size_t(map.size)*map.size;}
    static void check(cudaError_t e) {
        if(e!=cudaSuccess)throw std::runtime_error(std::string("WaterShore: ")+cudaGetErrorString(e));
    }
    template<class Allocate>
    void prepare(const Settings& s,Allocate reserve,cudaStream_t stream,bool render=true) {
        const bool carryFoam=render && (s.shore.riverBlocks || s.shore.outlet) && s.shore.height>0.f &&
                             s.shore.foam>0.f && s.shore.current>0.f;
        if(map.matches(s) && (!carryFoam || bank.transport.buffers[0]))return;
        auto data=map.load(s);
        const unsigned n=unsigned(std::sqrt(data.size()));
        const auto& a=s.shore;
        const float dx=a.width/(n-1);
        std::vector<unsigned> tiles;
        std::vector<riverbank::Response> response;
        bank={};
        if(a.riverBlocks || a.outlet) {
            auto& bed=a.outlet?map.inlet:data;
            response=riverbank::currentField(bed,map.river.data(),n,dx,a.height);
            if(!a.outlet)bank.prepare(data,response,n,a.height,tiles);
        }
        std::vector<int> lookup(a.riverBlocks?0:data.size(),-1);
        std::vector<Cell> cells;
        for(unsigned i=0;i<lookup.size();++i) {
            const auto& v=data[i];
            if(v.w<=0.f || !swashCell(v.x,a.height))continue;
            lookup[i]=int(cells.size());
            cells.push_back({-1,-1,-1,-1,i,v.x});
        }
        // The outermost row and column have zero map weight.
        for(auto& c:cells) {
            const auto k=c.texel;
            c.west=lookup[k-1];c.east=lookup[k+1];c.south=lookup[k-n];c.north=lookup[k+n];
        }
        // Two ushort4 histories share the solver workspace. Neither the
        // published render banks nor the buoyancy query carry this state.
        const size_t history=carryFoam?data.size():0;
        const size_t fieldSize=data.size()+map.river.size()+map.inlet.size()+
                               (tiles.size()+response.size()+3)/4+(map.mix.size()+3)/4+history;
        const size_t bytes=fieldSize*sizeof(float4)+cells.size()*(sizeof(Cell)+3*sizeof(Sheet)+3*sizeof(float2));
        map.size=0;
        const size_t rootBytes=map.roots.size()*sizeof(Patch);
        terrain=reserve((bytes+rootBytes+sizeof(float4)-1)/sizeof(float4));
        auto* start=reinterpret_cast<Patch*>(reinterpret_cast<char*>(terrain)+bytes);
        roots=rootBytes?start:nullptr;
        if(rootBytes)check(cudaMemcpyAsync(start,map.roots.data(),rootBytes,cudaMemcpyHostToDevice,stream));
        river=map.river.empty()?nullptr:terrain+data.size();
        riverBed=a.riverBlocks?terrain:nullptr;
        mix=nullptr;
        if(river)check(cudaMemcpyAsync(river,map.river.data(),map.river.size()*sizeof(float4),cudaMemcpyHostToDevice,stream));
        if(river) {
            if(history) {
                bank.transport.buffers[0]=reinterpret_cast<ushort4*>(terrain+fieldSize-history);
                bank.transport.buffers[1]=bank.transport.buffers[0]+history;
            }
            auto* extra=river+map.river.size();
            if(a.outlet) {
                riverBed=extra;
                check(cudaMemcpyAsync(riverBed,map.inlet.data(),map.inlet.size()*sizeof(float4),cudaMemcpyHostToDevice,stream));
                mix=reinterpret_cast<float*>(extra+map.inlet.size());
                check(cudaMemcpyAsync(mix,map.mix.data(),map.mix.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
                extra+=map.inlet.size()+(map.mix.size()+3)/4;
            }
            bank.response=reinterpret_cast<riverbank::Response*>(extra);
            check(cudaMemcpyAsync(bank.response,response.data(),response.size()*sizeof(response[0]),cudaMemcpyHostToDevice,stream));
            if(!tiles.empty()) {
                bank.tiles=reinterpret_cast<unsigned*>(bank.response+response.size());
                check(cudaMemcpyAsync(bank.tiles,tiles.data(),tiles.size()*sizeof(unsigned),cudaMemcpyHostToDevice,stream));
            }
        }
        auto* band=reinterpret_cast<Cell*>(terrain+fieldSize);
        // Keep the float2 arrays aligned for an odd number of active cells.
        auto* flow=reinterpret_cast<float2*>(band+cells.size());
        previousFlow=flow+cells.size();initialFlow=previousFlow+cells.size();
        current=reinterpret_cast<Sheet*>(initialFlow+cells.size());
        previous=current+cells.size();initial=previous+cells.size();
        check(cudaMemcpyAsync(terrain,data.data(),data.size()*sizeof(float4),cudaMemcpyHostToDevice,stream));
        if(!cells.empty())check(cudaMemcpyAsync(band,cells.data(),cells.size()*sizeof(Cell),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        std::vector<float4>().swap(map.river);
        std::vector<float4>().swap(map.inlet);
        std::vector<float>().swap(map.mix);
        map.uploaded(s,n);
        // Fine local maps need shorter steps to keep the physical wave
        // speed before the stability clamp in transport takes effect.
        frequency=24*int(std::clamp(std::ceil(std::sqrt(9.81f*a.height)/(24.f*.24f*dx)),2.f,20.f));
        state={band,unsigned(cells.size()),1.f/frequency,
               {n,dx,map.period,0.f,a.height,make_float2(a.direction[0],a.direction[1])},flow};
        seeded=false;
    }
    void advance(int64_t start,int64_t stop,cudaStream_t stream) {
        const auto blocks=(state.count+127)/128;
        for(int64_t t=start;t<stop;++t) {
            transport<<<blocks,128,0,stream>>>(state,current,previous,previousFlow,terrain,(t+1)*state.dt);
            std::swap(state.velocity,previousFlow);
            std::swap(current,previous);
        }
    }
    ShoreField update(const Settings& s,float4* out,uint2* contact,cudaStream_t stream) {
        if(s.shore.riverBlocks) {
            auto field=bank.update(s,map.size,terrain,river,out,contact,stream);
            check(cudaGetLastError());
            return field;
        }
        auto field=evaluate(s,map,terrain,out,stream,contact);
        if(contact) {
            float cycle=std::clamp(2.2f*s.foamLifetime,.98f,2.6f);
            field.film=filmAt(s,cycle,s.seed+0x6a09e667u);
        }
        if(state.count)updateSheet(s,out,contact,stream);
        if(mix) {
            bank.update(s,map.size,riverBed,river,out,contact,stream,mix);
            check(cudaGetLastError());
        }
        return field;
    }
    void updateSheet(const Settings& s,float4* out,uint2* contact,cudaStream_t stream) {
        const float train=s.loopDuration>0.f?s.loopDuration:4.f*map.period;
        float time=std::fmod(s.time,train);
        if(time<0.f)time+=train;
        // Fixed steps are independent of render rate. Keep a checkpoint
        // at the loop origin for normal scrubbing. For distant seeks on a
        // long timeline, spin up locally instead of replaying the whole film.
        const double position=double(time)*frequency;
        if(!(position>=0 && position<9.e18))throw std::runtime_error("Invalid WaterShore time");
        const int64_t target=int64_t(position)+1,window=24*frequency;
        const bool rewind=target<tick;
        const bool distant=target-(rewind?checkpoint:tick)>window;
        const int blocks=int((state.count+127)/128);
        const int warmup=int(std::ceil(std::clamp(3.f*map.period,5.f,16.f)*frequency));
        if(!seeded || state.sea.train!=train || target<=checkpoint || distant) {
            state.sea.train=train;
            checkpoint=(target-1)/window*window;
            still<<<blocks,128,0,stream>>>(state,current);
            advance(checkpoint-warmup,checkpoint,stream);
            check(cudaMemcpyAsync(initial,current,state.count*sizeof(Sheet),cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(initialFlow,state.velocity,state.count*sizeof(float2),cudaMemcpyDeviceToDevice,stream));
            tick=checkpoint;seeded=true;
        } else if(rewind) {
            check(cudaMemcpyAsync(current,initial,state.count*sizeof(Sheet),cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(state.velocity,initialFlow,state.count*sizeof(float2),cudaMemcpyDeviceToDevice,stream));
            tick=checkpoint;
        }
        // Keep both endpoints of the current time interval for interpolation.
        advance(tick,target,stream);
        tick=target;
        publishSheet<<<blocks,128,0,stream>>>(state,current,previous,previousFlow,terrain,out,contact,s.shore.foam,
                                             float(position-(target-1)),s.shore.bounded());
        check(cudaGetLastError());
    }
};
}
