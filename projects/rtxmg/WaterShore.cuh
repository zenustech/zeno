#pragma once
#include "WaterSettings.h"
#include "WaterDevice.h"
#include "WaterLake.h"
#include <algorithm>
#include <filesystem>
#include <fstream>

namespace zeno::water::shore {
using zeno_water_device::ShoreField;
using zeno_water_device::Patch;

inline float wavePeriod(const Settings& s) {
    return s.loopDuration>0.f?s.loopDuration/std::max(1.f,std::round(s.loopDuration/s.shore.period)):s.shore.period;
}

// Reseed a parcel only while invisible. Loop with the animation, never
// with the much shorter distortion cycle or the swash period.
inline zeno_water_device::FoamParcels filmAt(const Settings& s,float& duration,unsigned salt) {
    const int cycles=s.loopDuration>0.f?std::max(1,int(std::round(s.loopDuration/duration))):0;
    const double period=cycles?double(s.loopDuration)/cycles:duration;
    duration=float(period);
    const double t=(!s.shore.riverBlocks || s.shore.current>0.f)?s.time/period:0.;
    auto offset=[&](int64_t i,unsigned stream) {
        if(cycles)i=(i%cycles+cycles)%cycles;
        unsigned h=unsigned(i)*0x9e3779b1u+salt+stream;
        h=(h^(h>>16))*0x7feb352du;h=(h^(h>>15))*0x846ca68bu;h^=h>>16;
        return make_float2((int(h&65535u)-32768)/2048.f,(int(h>>16)-32768)/2048.f);
    };
    return {offset(int64_t(std::floor(t)),0),offset(int64_t(std::floor(t+.5)),0x85ebca77u),
            float(t-std::floor(t))};
}

// Each texel holds signed depth, first arrival (seconds), transmitted wave
// amplitude and edge blend. Solve the eikonal equation only when the depth
// map or offshore wave train changes, never as a function of camera or time.
struct Map {
    ShoreSettings key;
    std::vector<Patch> roots;
    std::vector<float4> river;
    std::vector<float4> inlet;
    std::vector<float> mix;
    float across=0,along=0;
    float period=0;
    unsigned size=0;
    bool matches(const Settings& s) const {
        const auto& a=s.shore;
        return size && period==wavePeriod(s) && key.file==a.file && key.lake==a.lake &&
               key.riverBlocks==a.riverBlocks && key.outlet==a.outlet && key.width==a.width &&
               key.direction==a.direction && key.height==a.height;
    }
    std::vector<float4> load(const Settings& s) {
        const auto& a=s.shore;
        std::ifstream in(std::filesystem::u8path(a.file),std::ios::binary);
        std::string tag;
        unsigned n=0,m=0;
        float scale=0;
        const bool channel=a.riverBlocks || a.outlet;
        if(!(in>>tag>>n>>m>>scale) || tag!=(channel?"ZRiver1":"Pf") || n!=m || n<16 || n>2048 ||
           !(scale<0 && std::isfinite(scale)))
            throw std::runtime_error(channel?"Invalid WaterRiver map: "+a.file:
                                     "WaterShore needs a 16..2048 square little-endian grayscale PFM: "+a.file);
        in.ignore(128,'\n');
        const unsigned count=n*n;
        std::vector<float> depth(count);
        if(!in.read(reinterpret_cast<char*>(depth.data()),count*sizeof(float)))
            throw std::runtime_error("Truncated WaterShore map: "+a.file);
        roots.clear();
        river.clear();
        inlet.clear();
        mix.clear();
        if(channel) {
            if(n>1025 || n<=a.riverBlocks || ((n-1)&(n-2)))
                throw std::runtime_error("Invalid WaterRiver dimensions");
            river.resize(2*n+count);
            if(!in.read(reinterpret_cast<char*>(river.data()),river.size()*sizeof(float4)))
                throw std::runtime_error("Truncated WaterRiver map: "+a.file);
        }
        if(a.riverBlocks) {
            across=along=0.f;
            for(unsigned i=0;i<n;++i) {
                const auto b=river[i];
                across=std::max(across,std::hypot(b.z-b.x,b.w-b.y)*a.riverBlocks);
                if(i) {
                    const auto prev=river[i-1];
                    const float dy=river[n+i].x-river[n+i-1].x;
                    const float run=std::max(std::hypot(prev.x-b.x,prev.y-b.y),std::hypot(prev.z-b.z,prev.w-b.w));
                    along=std::max(along,std::hypot(run,dy)*(n-1));
                }
            }
            unsigned level=0;
            for(auto m=a.riverBlocks;m>1;m>>=1)++level;
            for(unsigned i=0;i<a.riverBlocks;++i)roots.push_back({0,i,level,0,0});
            // Rivers carry a current along the guide. They have no offshore
            // breaker front, so skip the beach travel-time solve altogether.
            std::vector<float4> bed(count);
            for(unsigned i=0;i<count;++i) {
                const float h=-scale*depth[i];
                if(h!=lake::ExcludedDepth && !(std::abs(h)<1.e6f))
                    throw std::runtime_error("Invalid WaterRiver depth");
                bed[i]=make_float4(h,0.f,0.f,0.f);
            }
            return bed;
        }
        std::vector<float> cost(count);
        std::vector<float4> cells(count);
        const float step=a.width/(n-1),deep=9.81f*wavePeriod(s)/6.28318531f;
        const auto arrival=[&](int x,int z) {
            return (x*a.direction[0]+z*a.direction[1])*step/deep;
        };
        constexpr float farTime=1.e15f;
        for(unsigned z=0;z<n;++z)for(unsigned x=0;x<n;++x) {
            const unsigned k=z*n+x;
            const float h=-scale*depth[k];
            const bool excluded=(a.bounded() || a.outlet) && h==lake::ExcludedDepth;
            depth[k]=h;
            if(!excluded && !(std::abs(h)<1.e6f))throw std::runtime_error("Invalid WaterShore depth");
            // An enclosed lake feeds waves from its interior.
            const bool source=a.bounded()?h>=.9f*a.height:
                ((!x && a.direction[0]>0) || (x+1==n && a.direction[0]<0) ||
                 (!z && a.direction[1]>0) || (z+1==n && a.direction[1]<0));
            // Interpolate from sqrt(g*h) in shallow water to g*T/(2*pi).
            const float c=deep*std::tanh(std::sqrt(9.81f*std::max(.14f*a.height,h))/deep);
            cost[k]=h<-.65f*a.height || c==0.f?farTime:step/c;
            const float t=excluded?0.f:std::min(1.f,20.f*float(std::min({x,z,n-1-x,n-1-z}))/(n-1));
            cells[k]=make_float4(h,source && h>0.f?arrival(x,z):farTime,1.f,t*t*(3.f-2.f*t));
        }
        if(a.outlet) {
            // The receiver and the channel share a grid. Keep their forcing
            // separate until publication, but select geometry on their union.
            inlet.resize(count);
            mix.resize(count);
            const auto end=river[n-1];
            const float length=river[2*n-1].y;
            const float span=std::max(4.f*step,std::min(.55f*length,std::hypot(end.z-end.x,end.w-end.y)));
            const auto smooth=[](float x) {
                x=std::clamp(x,0.f,1.f);
                return x*x*(3.f-2.f*x);
            };
            for(unsigned i=0;i<count;++i) {
                auto& q=river[2*n+i];
                const float h=depth[i];
                const float edge=q.w;
                const float channelDepth=std::min(h+q.x,edge);
                inlet[i]=make_float4(channelDepth,0.f,0.f,0.f);
                // Release the current over the final section, only where
                // the receiving surface actually covers the channel bed.
                const float open=smooth(h/std::max(.12f,2.f*step));
                const float along=smooth((length-q.y)/span);
                const float across=smooth(edge/(.24f*span));
                mix[i]=smooth(edge/(2.f*step))*(1.f-open*(1.f-along*across));
                q.x*=mix[i];
                depth[i]=std::max(h,std::min(h+q.x,edge));
            }
        }
        if(a.lake)lake::cut(depth,n,a.height,[this](unsigned x,unsigned z,unsigned level) {
            roots.push_back({x,z,level,0,0});
        });
        // Four alternating sweeps per cycle carry the fronts around islands.
        for(int cycle=0;cycle<4;++cycle) {
            bool changed=false;
            for(int pass=0;pass<4;++pass)for(unsigned j=0;j<n;++j)for(unsigned i=0;i<n;++i) {
                const auto x=(pass&1)?n-1-i:i,z=(pass&2)?n-1-j:j,k=z*n+x;
                const float delta=cost[k];
                if(delta>=farTime)continue;
                float u=std::min(x?cells[k-1].y:farTime,x+1<n?cells[k+1].y:farTime);
                float v=std::min(z?cells[k-n].y:farTime,z+1<n?cells[k+n].y:farTime);
                if(v<u)std::swap(u,v);
                if(u>=cells[k].y)continue;
                const float diff=v-u;
                const float next=diff>=delta?u+delta:u+.5f*(diff+std::sqrt(2.f*delta*delta-diff*diff));
                if(next<cells[k].y) {
                    changed|=cells[k].y-next>1.e-5f;
                    cells[k].y=next;
                }
            }
            if(!changed)break;
        }
        for(unsigned z=0;z<n;++z)for(unsigned x=0;x<n;++x) {
            auto& c=cells[z*n+x];
            if(c.y>=farTime){c.y=c.z=0.f;continue;}
            c.z=std::exp(-std::max(0.f,c.y-arrival(x,z)-.65f*wavePeriod(s))/(1.3f*wavePeriod(s)));
        }
        return cells;
    }
    void uploaded(const Settings& s,unsigned n) {
        key=s.shore;period=wavePeriod(s);size=n;
    }
};

__device__ inline float ramp(float a,float b,float x) {
    const float t=__saturatef((x-a)/(b-a));
    return t*t*(3.f-2.f*t);
}
__device__ inline float hash(int i,int j) {
    unsigned h=unsigned(i)*0x9e3779b1u+unsigned(j)*0x85ebca77u;
    h=(h^(h>>16))*0x7feb352du;h=(h^(h>>15))*0x846ca68bu;
    return (h^(h>>16))*2.32830644e-10f;
}
__device__ inline float noise(float x,float y) {
    int i=int(floorf(x)),j=int(floorf(y));
    const float u=ramp(0,1,x-i),v=ramp(0,1,y-j);
    const float lower=(1-u)*hash(i,j)   +u*hash(i+1,j);
    const float upper=(1-u)*hash(i,j+1) +u*hash(i+1,j+1);
    return (1-v)*lower+v*upper;
}

// A spilling breaker steepens on its leading face. A shallower, wider
// pulse runs up the sand as the crest loses height to turbulent water.
__device__ inline float pulse(float phase,float shallow) {
    float a=6.28318531f*phase;
    a+=(.15f+.26f*shallow)*(cosf(a)-1.f);
    const float c=cosf(a);
    return .49f*c+(.14f+.07f*shallow)*(2.f*c*c-1.f)+.055f*c*(4.f*c*c-3.f);
}
__device__ inline unsigned byteCoverage(float x) { return unsigned(__saturatef(x)*255.f+.5f); }
struct Forcing {
    unsigned n;
    float step,period,train,height;
    float2 dir;
};
// Decorrelate shading motion from vertical acceleration. The last byte
// measures texture travel, independent of which bank was rendered last.
__device__ inline uint2 foamMotion(float x,float z,float speed) {
    const auto fixed=[](float v){return unsigned(__float2int_rn(4096.f*v))&65535u;};
    const unsigned rate=__float2uint_rn(fminf(255.f,64.f*speed));
    return make_uint2(rate<<24,fixed(x)|(fixed(z)<<16));
}
// Boundary values for both the offshore field and the incoming wave at
// each substep of the wet/dry solver. No render-frame interpolation.
template<bool withRate>
__device__ inline float4 incident(const Forcing& boundary,unsigned k,float4 a,float time,float foam) {
    const auto n=boundary.n;
    const float step=boundary.step,period=boundary.period,train=boundary.train,height=boundary.height;
    const auto dir=boundary.dir;
    const float depth=a.x;
    if(height==0.f)return make_float4(0.f,ramp(0.f,step,depth),0.f,0.f);
    const float mix=a.w*(1.f-ramp(3.f,8.f,depth/height));
    if(mix==0.f)return make_float4(0,1,0,0);
    float x=float(k%n)*step,z=float(k/n)*step;
    const float axis=x*dir.y-z*dir.x;
    const float phase=(time-a.y)/period;
    const float wind=6.28318531f*phase,packet=6.28318531f*(time-a.y)/train;
    // A slow envelope distinguishes successive breakers. Foam is carried
    // towards shore during the bore, then recedes with the backwash.
    const float advance=.59f*sinf(wind+.42f)+.25f*sinf(packet);
    const float u=x/height-dir.x*advance,v=z/height-dir.y*advance;
    const float across=axis/height;
    const float warp=noise(u*.57f,v*.57f)-.5f;
    const float group=noise(across*.128f+1.1f*sinf(packet),1.4f*cosf(packet)+.24f*sinf(across*.37f));
    const float H=height*a.z*(.55f+.78f*group);
    const float beach=ramp(.75f,-.12f,depth/height);
    const float shallow=ramp(3.1f,.62f,depth/height);
    const float p=phase+.036f*warp+.047f*sinf(.42f*across+.54f*cosf(packet));
    const float runup=ramp(-.63f,-.18f,depth/height);
    const float amp=mix*runup*fminf(H*(.79f+.35f*shallow),.7f*fmaxf(depth,0.f)+.42f*H);
    const float crest=pulse(p,shallow);
    const float f=noise(1.85f*u+warp*2.f,1.85f*v+warp*2.f)*.47f+noise(4.4f*u,4.4f*v)*.29f+
                  noise(9.1f*u,9.1f*v)*.24f;
    // Maximal breaking near the usual limiting height/depth ratio of .78.
    const float broken=ramp(1.91f,1.03f,depth/fmaxf(H,.05f*height)+.45f*warp);
    const float age=p+.12f-floorf(p+.12f);
    // Keep both sides of the resetting phase at zero even for extreme noise.
    const float front=age+(.062f*(f-.5f))*ramp(0.f,.05f,age);
    const float crestLine=ramp(.016f,.102f,front)*(1.f-ramp(.115f,.245f,front));
    const float decay=ramp(.015f,.093f,front)*expf(-3.5f*age)*(1.f-ramp(.72f,1.f,age));
    const float sea=amp*(crest+.20f*beach+.102f*broken*crestLine*(f-.45f));
    const float gain=1.f-mix*(.78f-.34f*ramp(.2f,4.f,depth/height));
    const float lace=ramp(.32f,.64f,f+.14f*crestLine-.23f*age+.16f*warp);
    const float coverage=mix*runup*foam*broken*ramp(.04f,.32f,a.z)*
        (lace*(.69f*crestLine+1.19f*decay+.32f*beach));
    const float rate=withRate?amp*(pulse(p+.001f,shallow)-pulse(p-.001f,shallow))/(.002f*period):0.f;
    return make_float4(sea,gain,__saturatef(coverage),rate);
}
static __global__ void evolve(const float4* map,float4* out,Forcing boundary,float time,float foam,bool render,float* depth) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=boundary.n*boundary.n)return;
    const auto cell=map[k];
    if(depth)depth[k]=cell.x;
    auto value=incident<true>(boundary,k,cell,time,foam);
    if(depth && cell.x<=0.f)value=make_float4(0.f,0.f,0.f,0.f);
    if(render)value.w=.55f*value.z;
    out[k]=value;
}
// Store the displacement of the incoming breaker pattern and its speed.
// This replaces clearing the contact buffer. Keep it separate from wave
// forcing so render and buoyancy kernels evaluate identical wave heights.
static __global__ void offshoreFlow(const float4* map,uint2* contact,Forcing wave,float time) {
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=wave.n*wave.n)return;
    const float4 cell=map[k];
    if(cell.x>=8.f*wave.height || !cell.w) {
        contact[k]={};
        return;
    }
    const float phase=6.28318531f*(time-cell.y);
    const float wind=phase/wave.period+.42f, packet=phase/wave.train;
    const float scale=fminf(wave.height,7.f);
    const float shift=scale*(.59f*sinf(wind)+.25f*sinf(packet));
    const float speed=6.28318531f*scale*(.59f*cosf(wind)/wave.period+.25f*cosf(packet)/wave.train);
    contact[k]=foamMotion(wave.dir.x*shift,wave.dir.y*shift,fabsf(speed));
}
inline ShoreField evaluate(const Settings& s,const Map& map,const float4* src,float4* out,cudaStream_t stream,
                           uint2* contact=nullptr) {
    const auto& a=s.shore;
    const float step=a.width/(map.size-1);
    const Forcing boundary{map.size,step,map.period,s.loopDuration>0.f?s.loopDuration:4.f*map.period,
                           a.height,make_float2(a.direction[0],a.direction[1])};
    const unsigned blocks=(map.size*map.size+255)/256;
    const auto count=map.size*map.size;
    // Each render bank owns its sampled depths. The solver's input can
    // change while the previous bank is still serving weather rays.
    float* depth=a.bounded()?(contact?reinterpret_cast<float*>(contact+count):reinterpret_cast<float*>(out+count)):nullptr;
    evolve<<<blocks,256,0,stream>>>(src,out,boundary,s.time,a.foam,contact!=nullptr,depth);
    if(contact)offshoreFlow<<<blocks,256,0,stream>>>(src,contact,boundary,s.time);
    const float lift=contact && a.foam>0.f ? .036f*std::min(1.f,a.height) : 0.f;
    return {out,a.center[0]-.5f*a.width,a.center[1]-.5f*a.width,1.f/step,map.size,contact,lift,depth,{},0};
}
}
