#pragma once
#include "SnowLanding.h"

namespace zeno::snow {

// Keep an event's identity in simulation time. Rendering a held pose again,
// skipping a frame or seeking backwards must reconstruct the same spray.
class Disturbance {
    static constexpr int grains=3;
    struct Step {
        int frame,lastPress;
        size_t source,first,end;
        Sweep path;
        float speed;
    };
    int now,slots;
    float dt,lifetime;
    std::vector<Sweep> stamps;
    std::vector<Step> steps;

    static glm::vec3 start(const Sweep& s) {return {s[0],s[1],s[2]};}
    static glm::vec3 finish(const Sweep& s) {return {s[3],s[4],s[5]};}

    // Merge straight level runs for the GPU, retaining the initial cap and
    // every change of tread angle, contact profile or direction of motion.
    static void coalesce(std::vector<Sweep>& path) {
        size_t n=0;
        for(const auto& s:path) {
            if(n && !(s[11]==0 && s[12])) {
                auto& a=path[n-1];
                if(finish(a)==start(s) && std::equal(s.begin()+6,s.begin()+13,a.begin()+6)) {
                    const auto x=finish(a)-start(a),v=finish(s)-start(s);
                    if(v==glm::vec3(0))continue;
                    if(x.y==0 && v.y==0 && x.x*v.x+x.z*v.z>0 && x.x*v.z==x.z*v.x) {
                        std::copy_n(s.begin()+3,3,a.begin()+3);
                        continue;
                    }
                }
            }
            path[n++]=s;
        }
        path.resize(n);
    }

public:
    glm::vec2 lower{1.e30f},upper{-1.e30f};
    Disturbance(int frame,float step):now(frame),dt(step) {
        slots=step>0.f?int(std::clamp(ceilf(.42f/step)+1.f,2.f,32.f)):2;
        lifetime=std::min(.42f,(slots-1)*dt);
    }
    int capacity(size_t n) const {
        if(n>INT_MAX/(clumpCount*(LandingSurface::fragments+1)+2*slots*grains))
            throw std::runtime_error("Too many snow contacts");
        return int(n)*slots*2*grains;
    }
    bool active() const {return lower.x<=upper.x;}
    void add(std::vector<Sweep>& path,const std::vector<int>& frames,size_t source,bool merge=true) {
        if(!frames.empty() && frames.size()!=path.size())throw std::runtime_error("Invalid snow contact history");
        for(size_t k=0;k<path.size();++k) {
            const auto& s=path[k];
            const int frame=frames.empty()?INT_MIN:frames[k];
            const int64_t age=int64_t(now)-frame;
            const size_t first=stamps.size();
            appendSweep(stamps,s);
            if(first==stamps.size()) {
                if(!merge && !steps.empty() && steps.back().source==source)
                    steps.back().lastPress=frame;
                continue;
            }
            float speed=0;
            if(k && age>=0 && age<slots && dt>0 && age*dt<lifetime && finish(path[k-1])==start(s)) {
                const auto v=finish(s)-start(s);
                const float heel=.5f*s[7]*glm::radians(fabsf(s[9]-path[k-1][9]));
                speed=std::min(6.f,(glm::length(glm::vec2(v.x,v.z))+1.6f*std::max(0.f,heel-v.y))/dt);
                if(speed>.045f) {
                    const float pad=.5f*std::max(s[6],s[7])+1.f;
                    lower=glm::min(lower,glm::vec2(s[3],s[5])-pad);
                    upper=glm::max(upper,glm::vec2(s[3],s[5])+pad);
                }
            }
            steps.push_back({frame,frame,source,first,stamps.size(),s,speed});
        }
        if(merge)coalesce(path);
    }

    // Stable ordering also accounts for a rear wheel entering an impression
    // from another interactor. Each step compares only with earlier cuts.
    template<class Clock>
    void prepare(LandingSurface& surface,Clock settled) {
        std::stable_sort(steps.begin(),steps.end(),[](const Step& a,const Step& b){return a.frame<b.frame;});
        surface.reserveContacts(stamps.size());
        size_t index=0;
        for(auto& step:steps) {
            for(size_t i=step.first;i<step.end;++i)
                surface.stamp(stamps[i],settled(i+1==step.end?step.lastPress:step.frame));
            const size_t count=step.end-step.first;
            step.first=index;
            step.end=index+=count;
        }
    }

    void emit(const LandingSurface& surface,size_t slotsUsed,unsigned seed,std::vector<Piece>& pieces) const {
        if(!active())return;
        const int base=int(slotsUsed);
        const glm::vec3 up(0,1,0);
        for(const auto& step:steps) {
            if(step.speed<=.045f)continue;
            const auto& s=step.path;
            const float yaw=glm::radians(s[8]);
            const glm::vec3 f(sinf(yaw),0,cosf(yaw)),side(f.z,0,-f.x);
            const auto point=finish(s),delta=point-start(s);
            const bool round=s[11]==1 || s[11]==2;
            const float w=.5f*s[6],h=s[11]==1?w:.5f*s[7];
            const float travel=glm::dot(delta,f);
            const float direction=travel<0.f?-1.f:1.f;
            const float age=float(int64_t(now)-step.frame)*dt;
            const int slot=(step.frame%slots+slots)%slots;
            for(int j=0;j<2;++j) {
                const auto lateral=j?side:-side;
                // Integrate positive increments on each half of the patch.
                // Reversals, held feet, air and thin deposits supply no snow.
                float sum=0,along=0;
                constexpr int nx=2,nz=5;
                for(int i=0;i<nx;++i)for(int k=0;k<nz;++k) {
                    const float z=h*(2.f*(k+.5f)/nz-1.f);
                    const auto q=point+z*f+(w*(i+.5f)/nx)*lateral;
                    const auto support=surface.sample(q.x,q.z,point.y+.04f,false);
                    if(support.deposit<=.002f)continue;
                    const float y=support.y-support.deposit;
                    const float depth=surface.cut(q.x,q.z,y,support.deposit,step.first,step.end);
                    if(depth<=.001f)continue;
                    const float old=surface.cut(q.x,q.z,y,support.deposit,0,step.first);
                    const float fresh=std::max(0.f,depth-std::max(0.f,old));
                    sum+=fresh;along+=fresh*z;
                }
                if(sum<.002f)continue;
                const float volume=sum*(2.f*w*h/(nx*nz));
                const float energy=field::smooth(step.speed/2.6f);
                const float radius=std::min(.043f,cbrtf(volume*(.003f+.022f*energy)));
                if(radius<.003f)continue;
                const int first=base+int((step.source*slots+slot)*2+j)*grains;
                const unsigned salt=seed+unsigned(step.source)*0x85ebca6bu+unsigned(step.frame)*113u+j*89u;
                const float offset=round?w+.018f:w*(s[12]?.78f:1.f);
                const auto lip=point+offset*lateral+f*(along/sum);
                const auto bed=surface.sample(lip.x,lip.z,point.y+.08f,false);
                if(bed.y<-1.e19f || bed.y-point.y>.30f)continue;
                for(int i=0;i<grains;++i) {
                    auto random=[&](unsigned n){return random01(salt+unsigned(i)*281u+n);};
                    const float t=age+std::min(.042f,dt)*random(0);
                    const float life=lifetime*(.86f+.14f*random(1));
                    if(t>=life)continue;
                    const float spread=random(2)-.5f;
                    auto o=lip+f*(spread*std::min(.14f,h));
                    o.y=bed.y+radius*.65f;
                    const float impulse=.37f+(round?1.04f:.78f)*sqrtf(energy);
                    const auto velocity=impulse*((.26f+.66f*random(3))*lateral+
                        (1.43f*spread-(round?.47f*direction:0.f))*f+(.43f+.91f*random(4))*up);
                    const float size=radius*(i?.41f+.51f*random(5):1.14f);
                    const float fade=field::smooth((life-t)/.12f);
                    if(i==0) {
                        // The largest piece tumbles and settles into the lip.
                        const size_t before=pieces.size();
                        surface.trace({o,velocity,lateral,t,size,first},pieces);
                        if(pieces.size()!=before)pieces.back().basis*=fade;
                    } else {
                        const auto pos=o+t*velocity-(4.905f*t*t)*up;
                        const auto floor=surface.sample(pos.x,pos.z,o.y+.20f);
                        const float clear=field::smooth((pos.y-floor.y)/std::max(.001f,size));
                        LandingSurface::stream(pieces,first+i,pos,velocity-9.81f*t*up,size*fade*clear,
                                               6.283185f*random(6),.007f/radius);
                    }
                }
            }
        }
    }
};

} // namespace zeno::snow
