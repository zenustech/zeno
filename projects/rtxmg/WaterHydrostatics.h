#pragma once
#include "WaterQuery.h"
#include <algorithm>
#include <array>
#include <deque>
#include <limits>

namespace zeno::water::boat {
// Approximate the lower, wetted hull by vertical columns. One set of
// probes supplies both the hydrostatic quadrature and the bow spray.
struct Hull {
    static constexpr int rows=16,cols=8;
    float beam,length,area;
    struct Column {float x,z,keel;};
    std::array<Column,rows*cols> cells;
    Hull(float width,float span,float center):beam(width),length(span),area(width*span/(rows*cols)) {
        for(int j=0;j<rows;++j)for(int i=0;i<cols;++i)
            cells[j*cols+i]={beam*((i+.5f)/cols-.5f),center+length*((j+.5f)/rows-.5f),
                              std::numeric_limits<float>::infinity()};
    }
    // Rasterize in local XZ. The lowest hit is the bottom even for an
    // open deck, overlapping trim or a double-sided control mesh.
    template<class V> void triangle(const V& a,const V& b,const V& c) {
        const float x=b[0]-a[0],z=b[2]-a[2],u=c[0]-a[0],v=c[2]-a[2];
        const float det=x*v-z*u;
        if(std::abs(det)<1.e-10f)return;
        const float z0=std::min({a[2],b[2],c[2]}),z1=std::max({a[2],b[2],c[2]});
        for(int j=0;j<rows;++j) {
            float dz=cells[j*cols].z;
            if(dz<z0 || dz>z1)continue;
            dz-=a[2];
            for(int i=0;i<cols;++i) {
                auto& q=cells[j*cols+i];
                const float dx=q.x-a[0],r=(dx*v-dz*u)/det,s=(dz*x-dx*z)/det;
                if(r>=-1.e-5f && s>=-1.e-5f && r+s<=1.00001f)
                    q.keel=std::min(q.keel,a[1]+r*(b[1]-a[1])+s*(c[1]-a[1]));
            }
        }
    }
    float displacement(float line) const {
        float sum=0;
        for(auto q:cells)sum+=std::max(0.f,line-q.keel);
        return 1000.f*area*sum;
    }
};

struct Body {
    float mass,rollInertia,pitchInertia,cx,cz,height,drag,line;
    Body(const Hull& hull,float draft,float kg,float roll,float pitch,float x,float y,float z,float resistance) {
        if(!(kg>=0 && roll>=0 && pitch>=0 && resistance>=0 && resistance<=4 &&
            std::isfinite(kg+roll+pitch+x+y+z+resistance+draft)))
            throw std::runtime_error("Invalid FloatOnWater body parameters");
        mass=hull.displacement(draft);
        if(!(mass>.01f && std::isfinite(mass)))throw std::runtime_error("FloatOnWater hull has no volume below the draft line");
        line=draft;drag=resistance;
        if(kg>0) {
            float low=draft-hull.length,high=draft+hull.beam;
            if(kg>hull.displacement(high) || kg<hull.displacement(low))
                throw std::runtime_error("FloatOnWater mass is outside the hull's displacement range");
            for(int i=0;i<22;++i) {
                line=.5f*(low+high);
                if(hull.displacement(line)<kg)low=line;else high=line;
            }
            mass=kg;
        }
        cx=x;cz=z;height=y;
        for(auto q:hull.cells) {
            float weight=1000.f*hull.area*std::max(0.f,line-q.keel)/mass;
            cx+=q.x*weight;cz+=q.z*weight;
        }
        rollInertia=roll>0?roll:.16f*mass*hull.beam*hull.beam;
        pitchInertia=pitch>0?pitch:.0833f*mass*hull.length*hull.length;
    }
};

struct Pose {
    float heave=0,roll=0,pitch=0,v=0,dr=0,dp=0;
};
struct Input {
    float time,speed,heading,water;
    float x,z;
    uint64_t key;
};
class Response {
    struct Frame {Input input;Pose pose;};
    std::deque<Frame> frames;
public:
    void clear(){frames.clear();}
    // Horizontal position and yaw belong to the artist. Integrate heave
    // and angular rates about the mass centre at a bounded timestep.
    Pose advance(const Hull& hull,const Body& b,const Input& now,const Contact* contacts) {
        auto it=std::lower_bound(frames.begin(),frames.end(),now.time,
            [](const Frame& v,float t){return v.input.time<t;});
        if(it!=frames.end() && it->input.time==now.time && it->input.key==now.key)return it->pose;
        frames.erase(it,frames.end());
        const float elapsed=frames.empty()?0.f:now.time-frames.back().input.time;
        const bool resume=elapsed>0.f && elapsed<=.25f &&
            std::hypot(now.x-frames.back().input.x,now.z-frames.back().input.z)<
                hull.length+.5f+elapsed*(now.speed+frames.back().input.speed);
        Pose p{};
        float yaw=0,accel=0;
        if(resume) {
            p=frames.back().pose;
            const auto& before=frames.back().input;
            yaw=std::clamp(std::sin(now.heading-before.heading)/elapsed,-1.6f,1.6f);
            accel=std::clamp((now.speed-before.speed)/elapsed,-9.81f,9.81f);
        } else p.heave=now.water-b.line;
        const float dt=resume?elapsed:.5f;
        const int steps=int(std::ceil(dt*120.f));
        const float h=dt/steps;
        constexpr float g=9.81f;
        const float sn=std::sin(now.heading),cs=std::cos(now.heading);
        const float weight=b.mass*g;
        for(int j=0;j<steps;++j) {
            float force=-weight,roll=0,pitch=0,lift=0;
            for(size_t i=0;i<hull.cells.size();++i) {
                const auto& q=hull.cells[i];const auto& c=contacts[i];
                const float x=q.x-b.cx,z=q.z-b.cz;
                const float depth=c.y-q.keel-p.heave-p.roll*x-p.pitch*z;
                if(depth<=0)continue;
                const float u=std::clamp(now.speed-(sn*c.vx+cs*c.vz),0.f,35.f);
                const float rise=-u*(c.nx*sn+c.nz*cs)/std::max(.4f,c.ny);
                const float slip=c.vy+rise-(p.v+p.dr*x+p.dp*z);
                const float wet=std::min(1.f,depth/(.08f*hull.beam));
                const float bow=std::clamp(2.f*z/hull.length,0.f,1.f);
                // Ram pressure acts only during water entry. Suppress it
                // smoothly at dry cells so the bow cannot kick on contact.
                const float slam=.68f*bow*std::pow(std::clamp(slip,0.f,4.f),2.f);
                const float drag=b.drag*slip*(1.02f+.36f*std::abs(slip));
                const float planing=.024f*u*u*(.22f+bow);
                const float df=1000.f*hull.area*std::max(0.f,g*depth+wet*(drag+slam+planing));
                force+=df;roll+=x*df;pitch+=z*df;lift+=wet*1000.f*hull.area*planing;
            }
            const float arm=std::clamp(.14f*hull.beam+b.height,0.f,.45f*hull.beam);
            roll-=b.mass*arm*now.speed*yaw*.36f;
            pitch+=b.mass*arm*accel*.32f;
            pitch-=arm*b.drag*lift*.24f;
            p.v+=h*std::clamp(force/b.mass,-g,3.f*g);
            p.dr+=h*std::clamp(roll/b.rollInertia,-16.f,16.f);
            p.dp+=h*std::clamp(pitch/b.pitchInertia,-9.f,9.f);
            p.dr/=1.f+h*b.drag*2.1f;p.dp/=1.f+h*b.drag*1.35f;
            p.heave+=h*p.v;
            auto tilt=[&](float& a,float& rate,float limit) {
                a+=h*rate;
                if(std::abs(a)>limit){a=std::copysign(limit,a);rate=0.f;}
            };
            tilt(p.roll,p.dr,.55f);tilt(p.pitch,p.dp,.36f);
        }
        frames.push_back({now,p});
        if(frames.size()>512)frames.pop_front();
        return p;
    }
};
} // namespace zeno::water::boat
