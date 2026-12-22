#pragma once
#include <cufft.h>
#include <memory>

namespace zeno::water::flow {

// A moving pressure footprint drives a free dispersive surface.
// Subtract its equilibrium height before stepping and add it back after.
// The pressure gradient gives no impulse to the DC mode.
__device__ inline float equilibrium(float i,float j,const Forces& f) {
    float sum=0.f;
    const float x=f.x+i*f.cell,z=f.z+j*f.cell;
    for(int n=0;n<f.count;++n) {
        const auto& w=f.hulls[n];
        const float dx=x-w.x,dz=z-w.z;
        const float along=dx*w.fx+dz*w.fz,side=dx*w.fz-dz*w.fx;
        if(w.bow>w.stern) {
            if(along<w.stern || along>w.bow)continue;
            const auto q=envelope(w,along);
            const float width=fmaxf(1.6f*f.cell,q.z-.48f*fminf(0.f,q.y));
            const float r=(side-q.x)/width;
            if(fabsf(r)>3.f)continue;
            const float t=(along-w.stern)/(w.bow-w.stern);
            const float weight=surfaceWeight(q.y,w.beam)*__saturatef(14.f*t*(1.f-t));
            // A lateral pressure dipole changes sign on each tail stroke.
            const float slip=bounded(q.w*.32f,1.5f);
            sum+=weight*w.draft*bell(r)*((.55f+.85f*exposure(q.y,w.beam))*
                (2.f*r*r-1.f)*__saturatef(.33f*w.speed)+1.65f*r*slip);
            continue;
        }
        const bool profiled=w.shape.bow>w.shape.stern;
        const float stern=profiled?w.shape.stern:-.5f*w.length;
        const float length=profiled?w.shape.bow-stern:w.length;
        const float breadth=fmaxf(1.65f*f.cell,.27f*w.beam+.07f*fminf(w.wavelength,3.f*w.beam));
        const float t=along-stern;
        if(t< -4.f*breadth || t>length+4.f*breadth)continue;
        const auto edge=section(w,along);
        if(side<edge.x-5.f*breadth || side>edge.y+5.f*breadth)continue;
        const float mid=.5f*(edge.x+edge.y);
        const float dist=fminf(fminf(side-edge.x,edge.y-side),fminf(t,length-t));
        const float q=__saturatef(.5f+.5f*dist/fmaxf(1.55f*f.cell,.12f*w.beam));
        const float wet=q*q*(3.f-2.f*q);
        // Arc Blanc's lateral V and longitudinal trim, used as pressure
        // instead of stamping a new height into the liquid every step.
        const float froude=fminf(2.f,w.speed*rsqrtf(9.81f*w.beam));
        // A tapered displacement footprint evolves into a shorter,
        // aft-loaded pressure patch. The free surface carries the waves
        // away at the local dispersion speed, independent of the foam.
        const float station=t/length;
        const float lift=bell((station-.5f-w.pressureCenter)*(2.2f+1.65f*w.planing));
        const float target=w.draft*__saturatef(froude)*
            ((1.25f+.24f*w.planing)*fabsf(side-mid)/w.beam+
             .66f*(station-.5f)-(.86f+.39f*w.planing)*lift);

        // Near the entry and transom the displaced volume produces two
        // outgoing shoulders. Balance their pressure beneath the keel.
        const float spread=fmaxf(.23f*w.beam,.5f*(edge.y-edge.x));
        const float r=(side-mid)/breadth,offset=spread/breadth;
        const float bow=bell((t-(.82f+.50f*w.pressureCenter)*length+.23f*fabsf(side-mid))/breadth);
        const float aft=bell((t-.105f*length)/breadth);
        const float skirt=bell(r-offset)+bell(r+offset)-2.f*bell(r);
        sum+=1.56f*wet*target+1.42f*w.draft*froude*skirt*(bow-(.42f+.35f*w.planing)*aft);
    }
    return sum;
}

static __global__ void prepareGravity(const float2* src,float2* dst,float4* liquid,int sx,int sz,Forces f) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int u=i+sx,v=j+sz,id=j*N+i;
    float2 wave{};
    if(u>=0 && v>=0 && u<N && v<N) {
        const auto* p=src+v*N+u;
        wave=*p;
        if(f.breakerGain>0.f && wave.x>0.f && u>=1 && v>=1 && u<N-1 && v<N-1) {
            const float curve=(4.f*wave.x-p[1].x-p[-1].x-p[N].x-p[-N].x)/(f.cell*f.cell);
            // Require steep flanks on a rising, convex crest. Curvature
            // alone whitens the smooth face of a long travelling swell.
            const float run=fmaxf(fmaxf(wave.x-p[1].x,wave.x-p[-1].x),
                                  fmaxf(wave.x-p[N].x,wave.x-p[-N].x))/f.cell;
            const float slope=__saturatef((run-.145f)*5.4f);
            const float breaking=slope*slope*__saturatef(wave.x*curve*12.f)*__saturatef(.64f+wave.y);
            if(breaking>0.f) {
                // The wave field is shared. Attribute a breaking crest to
                // nearby wake tracks, so muting one boat works in a fleet.
                float gain=f.breakerGain;
                if(f.count>1) {
                    float total=0.f;
                    gain=0.f;
                    for(int n=0;n<f.count;++n) {
                        const auto& w=f.hulls[n];
                        const float dx=f.x+i*f.cell-w.x,dz=f.z+j*f.cell-w.z;
                        const float bow=fmaxf(0.f,dx*w.fx+dz*w.fz-.5f*w.length);
                        const float side=dx*w.fz-dz*w.fx;
                        const float width=w.beam+.22f*fmaxf(0.f,-dx*w.fx-dz*w.fz);
                        const float weight=bell(side/width)*bell(bow/w.beam);
                        gain+=weight*w.foam*w.sources.breaker;
                        total+=weight;
                    }
                    gain/=fmaxf(.05f,total);
                }
                auto& air=liquid[id].w;
                air=__saturatef(air+f.dt*2.35f*gain*breaking);
            }
        }
    }
    dst[id]={wave.x-equilibrium(i,j,f),wave.y};
}

// Complex-to-complex FFT packs two real fields. A single thread owns a
// conjugate pair, including self-conjugate Nyquist frequencies.
__device__ inline void propagate(float2* dst,int a,int b,float2 h,float2 v,float w,float dt,float gain) {
    float s,c;
    __sincosf(w*dt,&s,&c);
    const float scale=gain/pixels;
    const float hx=scale*(c*h.x+s/w*v.x),hy=scale*(c*h.y+s/w*v.y);
    const float vx=scale*(c*v.x-s*w*h.x),vy=scale*(c*v.y-s*w*h.y);
    dst[a]={hx-vy,hy+vx};
    dst[b]={hx+vy,vx-hy};
}

static __global__ void disperse(float2* bulk,float2* surface,float cell,float depth,float dt,bool split) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    const int a=j*N+i,b=((N-j)%N)*N+(N-i)%N;
    if(a>b)return;
    const float2 x=bulk[a],y=bulk[b];
    if(a==0) {
        surface[a]={x.x/pixels,0.f};
        bulk[a]={};
        return;
    }
    const float2 h={.5f*(x.x+y.x),.5f*(x.y-y.y)};
    const float2 v={.5f*(x.y+y.y),.5f*(y.x-x.x)};
    const int u=min(i,N-i),t=min(j,N-j);
    const float k=(6.283185307f/(cell*N))*sqrtf(float(u*u+t*t));
    // Uniform depth adaptation of the shallow/surface split. Correct the
    // residual before transport so the sum has exact Airy dispersion in
    // still water, even for wavelengths near the crossover k*d = 1.
    const float kd=k*depth;
    const float omega=sqrtf(9.81f*k*(split?tanhf(kd):1.f));
    propagate(surface,a,b,h,v,omega,dt,1.f);
    if(split) {
        propagate(bulk,a,b,h,v,k*sqrtf(9.81f*depth),dt,__expf(-.34657359f*kd*kd));
        surface[a].x-=bulk[a].x;surface[a].y-=bulk[a].y;
        if(a!=b){surface[b].x-=bulk[b].x;surface[b].y-=bulk[b].y;}
    }
}

__device__ inline float2 lerpGravity(float2 a,float2 b,float f) {
    return {a.x+f*(b.x-a.x),a.y+f*(b.y-a.y)};
}
static __global__ void finishGravity(const float2* surface,float2* bulk,const float4* liquid,Forces f,bool split) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,id=j*N+i;
    const int edge=min(min(i,N-1-i),min(j,N-1-j));
    if(edge==0){bulk[id]={};return;}
    const auto& m=liquid[id];
    const float dx=bounded(-m.y*f.dt/f.cell,.45f),dz=bounded(-m.z*f.dt/f.cell,.45f);
    const int x=dx>0.f?1:-1,z=dz>0.f?N:-N;
    const auto* p=surface+id;
    float2 wave=lerpGravity(lerpGravity(p[0],p[x],fabsf(dx)),
                            lerpGravity(p[z],p[z+x],fabsf(dx)),fabsf(dz));
    if(split){wave.x+=bulk[id].x;wave.y+=bulk[id].y;}
    // Backtrace the pressure offset as well. Otherwise the bulk flow
    // advects the negative footprint away from a turning hull.
    const float wall=1.f-__saturatef(edge/36.f);
    const float absorb=__expf(-f.dt*(.085f+28.f*wall*wall));
    bulk[id]={bounded(absorb*(wave.x+equilibrium(i+dx,j+dz,f)),.38f),bounded(absorb*wave.y,3.f)};
}

// Riesz transform of the current free wave. The input packs height
// and vertical velocity into a single complex FFT. Recover height first,
// then pack the two real horizontal offsets into one inverse FFT.
static __global__ void waveOffsets(float2* spectrum) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    const int i=y*N+x,j=((N-y)%N)*N+(N-x)%N;
    if(i>j)return;
    if(i==j){spectrum[i]={};return;}
    const auto a=spectrum[i],b=spectrum[j];
    const float re=.5f*(a.x+b.x),im=.5f*(a.y-b.y);
    const int k=x>N/2?x-N:x,l=y>N/2?y-N:y;
    const float inv=rsqrtf(float(k*k+l*l))/pixels;
    const float u=x==N/2?0.f:k*inv,v=y==N/2?0.f:l*inv;
    spectrum[i]={-u*im-v*re,u*re-v*im};
    spectrum[j]={ u*im+v*re,-u*re+v*im};
}

static __global__ void chopWave(const float2* offsets,const float2* input,float2* output,float amount) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    const int i=y*N+x;
    const float fade=__saturatef((min(min(x,N-1-x),min(y,N-1-y))-2)/32.f);
    if(fade==0.f){output[i]=input[i];return;}
    // Clamp the inverse map to a sub-cell excursion near breaking.
    // Quadratic interpolation avoids damping the crest on translation.
    const auto delta=offsets[i];
    const float r=amount*fade;
    const float f=-r*rsqrtf(1.f+2.f*r*r*(delta.x*delta.x+delta.y*delta.y));
    const float dx=delta.x*f,dy=delta.y*f;
    auto interp=[](float2 a,float2 b,float2 c,float t) {
        auto q=[&](float l,float m,float h){return m+.5f*t*((h-l)+t*(l+h-2.f*m));};
        return make_float2(q(a.x,b.x,c.x),q(a.y,b.y,c.y));
    };
    auto row=[&](int j){return interp(input[j-1],input[j],input[j+1],dx);};
    output[i]=interp(row(i-N),row(i),row(i+N),dy);
}

// The cuFFT plan belongs to the stream's timeline, never to a checkpoint.
// The consumed current buffer is scratch until the next integration step.
class Airy {
    cufftHandle plan{};
    static void check(cufftResult code) {
        if(code!=CUFFT_SUCCESS)throw std::runtime_error("Wake cuFFT failed with status "+std::to_string(code));
    }
public:
    Airy()=default;
    Airy(const Airy&)=delete;
    Airy& operator=(const Airy&)=delete;
    ~Airy(){if(plan)cufftDestroy(plan);}
    float2* chop(Waves* pool,unsigned phase,float cell,float amount,cudaStream_t stream) {
        auto* src=pool->gravity[phase];
        if(!plan)return src;
        auto* dst=pool->gravity[1-phase];
        auto* scratch=reinterpret_cast<float2*>(pool->state[1-phase]);
        check(cufftSetStream(plan,stream));
        check(cufftSetWorkArea(plan,scratch));
        check(cufftExecC2C(plan,src,dst,CUFFT_FORWARD));
        const dim3 block(32,8),grid(N/32,N/8);
        waveOffsets<<<grid,block,0,stream>>>(dst);
        check(cufftExecC2C(plan,dst,dst,CUFFT_INVERSE));
        chopWave<<<grid,block,0,stream>>>(dst,src,scratch,amount/cell);
        const auto err=cudaMemcpyAsync(dst,scratch,pixels*sizeof(float2),cudaMemcpyDeviceToDevice,stream);
        if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
        return dst;
    }
    void advance(Waves* pool,unsigned phase,int sx,int sz,const Forces& f,cudaStream_t stream) {
        if(!plan) {
            cufftHandle tmp{};
            check(cufftCreate(&tmp));
            try {
                size_t bytes=0;
                check(cufftSetAutoAllocation(tmp,0));
                check(cufftMakePlan2d(tmp,N,N,CUFFT_C2C,&bytes));
                if(bytes>outputBytes)throw std::runtime_error("Wake FFT workspace exceeds current buffer");
                plan=tmp;
            } catch(...) {cufftDestroy(tmp);throw;}
        }
        check(cufftSetStream(plan,stream));
        check(cufftSetWorkArea(plan,pool->state[phase]));
        auto* src=pool->gravity[phase];
        auto* dst=pool->gravity[1-phase];
        auto* liquid=pool->state[1-phase];
        const dim3 block(32,8),grid(N/32,N/8);
        const float depth=std::max(f.depth,.01f);
        const bool split=depth<N*f.cell;
        prepareGravity<<<grid,block,0,stream>>>(src,dst,liquid,sx,sz,f);
        check(cufftExecC2C(plan,dst,dst,CUFFT_FORWARD));
        disperse<<<grid,block,0,stream>>>(dst,src,f.cell,depth,f.dt,split);
        check(cufftExecC2C(plan,src,src,CUFFT_INVERSE));
        if(split)check(cufftExecC2C(plan,dst,dst,CUFFT_INVERSE));
        finishGravity<<<grid,block,0,stream>>>(src,dst,liquid,f,split);
    }
};
}
