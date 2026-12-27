#pragma once

namespace zeno::water::flow {

// Particle/grid approximation of guided bubbles and wet foam. Particle mass
// represents a parcel of air. Transfer integer moments rather than building a
// variable-length neighbor list in the most congested part of the prop wash.
// Use the consumed liquid time slice after both FFT and FLIP are finished.
static __global__ void collectAir(const Particle* particles,int4* moments,Forces f) {
    const auto p=particles[blockIdx.x*blockDim.x+threadIdx.x];
    if(p.life<=0.f || p.y>0.f)return;
    const float x=(p.x-f.x)/f.cell,z=(p.z-f.z)/f.cell;
    if(!(x>=0.f && z>=0.f && x<N-1 && z<N-1))return;
    const int i=int(x),j=int(z);
    const float u=x-i,v=z-j;
    const float mass=256.f*fminf(6.f,p.weight)*__saturatef(p.life);
    auto splat=[&](int at,float b) {
        const int q=int(mass*b+.5f);
        if(!q)return;
        int4& m=moments[at];
        atomicAdd(&m.x,__float2int_rn(q*bounded(p.vx,8.f)));
        atomicAdd(&m.z,__float2int_rn(q*bounded(p.vz,8.f)));
        atomicAdd(&m.w,q);
        if(p.y<0.f)atomicAdd(&m.y,q);
    };
    const int id=j*N+i;
    splat(id,(1-u)*(1-v));splat(id+1,u*(1-v));
    splat(id+N,(1-u)*v);splat(id+N+1,u*v);
}

// Publish a sharper surface film from the existing parcels. No second
// simulation, extra checkpoint or history copy is required. Bilinear
// splats integrate the short streak traced by a fast moving parcel.
constexpr size_t filmPixels=size_t(FilmSize)*FilmSize;
static __global__ void depositFilm(const Particle* drops,unsigned* bins,FlowField field) {
    const auto p=drops[blockIdx.x*blockDim.x+threadIdx.x];
    if(p.life<=0.f || p.y<0.f || p.y>.035f)return;
    const float scale=field.scale*FilmScale;
    const float u=(p.x-field.x)*scale,v=(p.z-field.z)*scale;
    // A breaking front contains several layers of wet foam. As the
    // crest releases its parcels (negative vy counts down to zero), the
    // draining film lets the underlying bubble cloud show through.
    const float breaker=__saturatef(-p.vy*2.f);
    const float thickness=.58f+1.12f*breaker*breaker*(3.f-2.f*breaker);
    const float mass=512.f*fminf(6.f,p.weight)*thickness*__saturatef(p.life)*__saturatef(1.f-p.y*28.f);
    const float dt=fminf(.023f*scale,.78f*rsqrtf(.01f+p.vx*p.vx+p.vz*p.vz));
    #pragma unroll
    for(int sign=-3;sign<=3;sign+=2) {
        const float x=u+sign*dt*p.vx,y=v+sign*dt*p.vz;
        if(!(x>=0.f && x<FilmSize-1 && y>=0.f && y<FilmSize-1))continue;
        const int i=int(x),j=int(y),id=j*FilmSize+i;
        const float a=x-i,b=y-j;
        atomicAdd(bins+id,__float2uint_rn(mass*(1.f-a)*(1.f-b)));
        atomicAdd(bins+id+1,__float2uint_rn(mass*a*(1.f-b)));
        atomicAdd(bins+id+FilmSize,__float2uint_rn(mass*(1.f-a)*b));
        atomicAdd(bins+id+FilmSize+1,__float2uint_rn(mass*a*b));
    }
}
static_assert(capacity*2048ull*6*2<0xffffffffull);

static __global__ void filterFilm(const unsigned* bins,unsigned char* coverage,float scale) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int id=j*FilmSize+i;
    if(i<1 || j<1 || i>=FilmSize-1 || j>=FilmSize-1){coverage[id]=0;return;}
    auto row=[](const unsigned* p){return float(p[-1])+2.f*p[0]+p[1];};
    const auto* p=bins+id;
    const float mass=row(p-FilmSize)+2.f*row(p)+row(p+FilmSize);
    const int edge=min(min(i,j),min(FilmSize-1-i,FilmSize-1-j));
    const float fade=__saturatef((float(edge)/FilmScale-2.f)/32.f);
    const float depth=mass*(.00034f*2.68f/(16.f*2048.f))*scale*scale;
    coverage[id]=static_cast<unsigned char>(__float2uint_rn(255.f*fade*(1.f-__expf(-depth))));
}

// Reconstruct depths only when publishing a render bank. Keeping these
// moments out of the timeline also handles a rewind with zero integration steps.
static_assert(BubbleLayers==8);
constexpr size_t profileBytes=2*pixels*sizeof(unsigned);
static __global__ void depositBubbles(const Particle* particles,unsigned* bins,FlowField field) {
    const auto p=particles[blockIdx.x*blockDim.x+threadIdx.x];
    if(p.life<=0.f || p.y>=0.f)return;
    const float x=(p.x-field.x)*field.scale,z=(p.z-field.z)*field.scale;
    if(!(x>=0.f && z>=0.f && x<N-1 && z<N-1))return;
    const int i=int(x),j=int(z);
    const float u=x-i,v=z-j;
    const float y=fminf(BubbleLayers-1.f,fmaxf(0.f,-p.y/BubbleStep-.5f));
    const int k=int(y);
    const float amount=4096.f*__saturatef(p.life)*fminf(6.f,p.weight);
    auto add=[&](int cell,float weight) {
        const unsigned mass=__float2uint_rn(amount*weight);
        const unsigned upper=__float2uint_rn(mass*(y-k));
        if(mass>upper)atomicAdd(bins+cell+k*pixels,mass-upper);
        if(upper)atomicAdd(bins+cell+(k+1)*pixels,upper);
    };
    const int id=j*N+i;
    add(id,(1-u)*(1-v));add(id+1,u*(1-v));add(id+N,(1-u)*v);add(id+N+1,u*v);
}

static __global__ void bubbleProfile(const float4* field,const unsigned* bins,unsigned* layers) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const float d=float(__float_as_uint(field[id].w)>>16)*(1.f/65535.f);
    if(d==0.f || id%N==0 || id%N==N-1 || id<N || id>=pixels-N) {
        layers[id]=layers[id+pixels]=0;return;
    }
    float weights[BubbleLayers],total=0.f;
    #pragma unroll
    for(int k=0;k<BubbleLayers;++k) {
        const auto* b=bins+id+k*pixels;
        const float w=4.f*b[0]+2.f*(b[1]+b[-1]+b[N]+b[-N])+b[N+1]+b[N-1]+b[-N+1]+b[-N-1];
        weights[k]=w;total+=w;
    }
    // Conserve normal-incidence optical depth. Sparse parcels transition
    // continuously into the background of unresolved entrained air.
    const float h=.075f+.52f*d;
    const float tau=d*h*(1.f-__expf(-.84f/h));
    const float decay=__expf(-BubbleStep/h);
    float base=4096.f*(1.f-decay)/(1.f-__expf(-(BubbleLayers*BubbleStep)/h));
    const float scale=tau/(BubbleStep*(total+4096.f));
    unsigned lo=0,hi=0;
    #pragma unroll
    for(int k=0;k<BubbleLayers;++k) {
        const float extinction=scale*(weights[k]+base);
        const unsigned code=__float2uint_rn(255.f*sqrtf(__saturatef(.25f*extinction)));
        if(k<4)lo|=code<<(8*k);
        else hi|=code<<(8*(k-4));
        base*=decay;
    }
    layers[id]=lo;layers[id+pixels]=hi;
}

__device__ inline float2 guideFoam(Particle& p,const int4* grid,float u,float v,float cell,float dt) {
    // Compact kernels with distinct radii for contact and capillary attraction.
    // Continuous weights keep a moving patch from snapping at cell boundaries.
    float mx=0.f,mz=0.f,weight=0.f,foam=0.f,air=0.f;
    float px=0.f,pz=0.f,cx=0.f,cz=0.f,crowd=0.f;
    #pragma unroll
    for(int j=-1;j<=2;++j) {
        #pragma unroll
        for(int i=-1;i<=2;++i) {
            const auto q=grid[j*N+i];
            const float x=i-u,z=j-v,r2=x*x+z*z;
            const float a=fmaxf(0.f,1.f-.58f*r2);
            const float b=fmaxf(0.f,1.f-.25f*r2);
            const float w=a*a,wide=b*b;
            const float surface=float(q.w-q.y);
            mx+=w*q.x;mz+=w*q.z;weight+=w*q.w;
            foam+=w*surface;air+=w*q.y;
            px+=x*w*surface;pz+=z*w*surface;
            cx+=x*wide*surface;cz+=z*wide*surface;crowd+=wide*surface;
        }
    }
    // Local compression opposes clumping. In less crowded regions cohesive
    // attraction retains rafts. Relative viscosity damps converging parcels.
    const float inv=1.f/(weight+1.f);
    const float dvx=(mx-weight*p.vx)*inv,dvz=(mz-weight*p.vz)*inv;
    const float converging=__saturatef((dvx*px+dvz*pz)*inv*8.f);
    const float viscosity=dt*(2.f+6.f*converging);
    p.vx+=viscosity*dvx;p.vz+=viscosity*dvz;
    const float density=foam*(.00034f/(256.f*1.8f*cell*cell));
    if(p.y==0.f) {
        const float pressure=.52f*__saturatef((density-.13f)*5.f)/(foam+1.f);
        const float cohesion=.105f*__saturatef(1.f-density*3.f)/(crowd+64.f);
        p.vx+=dt*bounded((cohesion*cx-pressure*px)/cell,2.5f);
        p.vz+=dt*bounded((cohesion*cz-pressure*pz)/cell,2.5f);
    }
    return {__saturatef(density*4.f),air*inv};
}

__device__ inline float3 guideParcel(Particle& p,unsigned id,float ux,float uz,float slopeX,float slopeZ,
                                   const int4* grid,float u,float v,const Forces& f) {
    const float dt=f.dt;
    const float aging=dt*(p.y<0.f?f.rates.bubbleDecay:f.rates.surfaceDecay);
    float3 reaction{};
    if(p.y==0.f && p.vy<0.f) {
        // Preserve the propagation direction at emission through turns.
        // Dissipate on steeper opposing slopes and hand off to normal
        // foam transport once this part of the crest has broken.
        const float face=__saturatef(p.vx*slopeX+p.vz*slopeZ);
        p.vy=fminf(0.f,p.vy+dt*(1.f+.65f*face));
        p.vx+=dt*(.13f*ux-.19f*slopeX);
        p.vz+=dt*(.13f*uz-.19f*slopeZ);
        p.weight*=1.f-aging*(.24f+.46f*face);
    } else if(p.y>0.f || (p.y==0.f && p.vy>0.f)) {
        p.vx+=dt*.9f*(ux-p.vx);p.vz+=dt*.9f*(uz-p.vz);
        p.vy-=9.81f*dt;
        p.y=fmaxf(0.f,p.y+dt*p.vy);
        if(p.y==0.f)p.vy=0.f;
    } else {
        const auto packing=guideFoam(p,grid,u,v,f.cell,dt);
        if(p.y<0.f) {
            // Solve linear + quadratic drag implicitly for the slip velocity
            // of a buoyant bubble relative to the local guide water. Effective
            // inertia includes displaced water. Radius stays fixed per slot.
            unsigned seed=id^0xb87463f5u;
            const float radius=.00022f*f.rates.radius*__expf(2.84f*rand01(seed));
            const float a=1.f+dt*4.5e-6f/(radius*radius),b=dt*.375f/radius;
            const float dx=p.vx-ux,dz=p.vz-uz,dy=p.vy+dt*9.81f*(1.f-.36f*packing.y);
            const float speed=sqrtf(dx*dx+dy*dy+dz*dz);
            const float slip=2.f/(a+sqrtf(a*a+4.f*b*speed));
            // Equal and opposite drag acts on the carrier fluid. Keep
            // particle cohesion and surface collisions out of the impulse.
            reaction=make_float3(dx*(1.f-slip),dy*(1.f-slip),dz*(1.f-slip));
            p.vx=ux+dx*slip;p.vz=uz+dz*slip;p.vy=dy*slip;
            p.y=fminf(0.f,p.y+dt*p.vy);
            if(p.y==0.f)p.vy=0.f;
        } else {
            // y is relative to the animated surface. A constrained parcel
            // slides down steep faces and drains faster in isolation.
            const float drag=dt*3.2f/(1.f+dt*3.2f);
            const float slide=dt*3.4f/(1.f+slopeX*slopeX+slopeZ*slopeZ);
            p.vx+=(ux-p.vx)*drag-slide*slopeX;
            p.vz+=(uz-p.vz)*drag-slide*slopeZ;
        }
        p.weight*=1.f-aging*(.42f-.23f*packing.x);
    }
    p.x+=dt*p.vx;p.z+=dt*p.vz;p.life-=aging;
    return reaction;
}

// Each parcel represents a small volume of entrained air. Deposit impulse
// with the same bilinear footprint used to gather liquid velocity. Fixed
// point keeps history replay independent of GPU warp scheduling.
constexpr float impulseScale=2048.f;
static_assert(capacity*int(impulseScale)*6<2147483647);
__device__ inline void scatterDrag(int4* cells,int id,float u,float v,float mass,float3 dv) {
    auto deposit=[&](int j,float w) {
        const float k=w*impulseScale;
        auto& q=cells[j];
        atomicAdd(&q.x,__float2int_rn(k*bounded(mass*dv.x,6.f)));
        atomicAdd(&q.y,__float2int_rn(k*bounded(mass*dv.y,6.f)));
        atomicAdd(&q.z,__float2int_rn(k*bounded(mass*dv.z,6.f)));
        atomicAdd(&q.w,__float2int_rn(k*mass));
    };
    deposit(id,(1-u)*(1-v));deposit(id+1,u*(1-v));
    deposit(id+N,(1-u)*v);deposit(id+N+1,u*v);
}
static __global__ void applyDrag(const int4* impulse,float4* flow,float2* wave,float cell,float gain) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=id%N,j=id/N;
    if(i<2 || i>=N-2 || j<2 || j>=N-2)return;
    const auto* q=impulse+id;
    const auto c=q[0],l=q[-1],r=q[1],b=q[-N],t=q[N];
    if(!(c.w|l.w|r.w|b.w|t.w|q[-2].w|q[2].w|q[-2*N].w|q[2*N].w))return;
    // Column mass is the 24 cm participating liquid layer plus added
    // bubble inertia. Saturating the ratio damps very dense plumes.
    const float volume=5.e-5f;
    const float added=.5f*c.w+.125f*(float(l.w)+float(r.w)+float(t.w)+float(b.w));
    const float inv=gain/(impulseScale*(.24f*cell*cell/volume)+added);
    const float x=.5f*c.x+.125f*(float(l.x)+float(r.x)+float(t.x)+float(b.x));
    const float z=.5f*c.z+.125f*(float(l.z)+float(r.z)+float(t.z)+float(b.z));
    // A rising plume displaces its surroundings. The return stencil
    // removes the constant mode and avoids adding water to the domain.
    auto rise=[&](int4 a){return bounded(gain*a.y/(impulseScale*(.24f*cell*cell/volume)+a.w),.08f);};
    const float up=.5f*rise(c)+.125f*(rise(l)+rise(r)+rise(t)+rise(b));
    const float back=.25f*(rise(q[-2])+rise(q[2])+rise(q[-2*N])+rise(q[2*N]));
    auto& m=flow[id];
    m.y=bounded(m.y+bounded(inv*(x+.36f*(float(l.y)-float(r.y))),.12f),1.6f);
    m.z=bounded(m.z+bounded(inv*(z+.36f*(float(b.y)-float(t.y))),.12f),1.6f);
    wave[id].y=bounded(wave[id].y+(up-back),3.f);
}
}
