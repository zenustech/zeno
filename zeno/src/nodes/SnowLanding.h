#pragma once

#include "SnowShedding.h"
#include "../../../projects/rtxmg/SnowContact.h"
#include "../../../projects/rtxmg/SnowAccumulation.h"
#include <array>
#include <climits>
#include <vector>
#include <stdexcept>

namespace zeno::snow {
namespace field=zeno_water_device::accumulation;
struct Piece {
    glm::vec3 center;
    glm::mat3 basis;
    int id;
};

// The scene graph runs before the camera-dependent CLAS cut exists. Query the
// receiver cage locally, using the same deposition and stamp functions as the
// CUDA layer. No readback or dependence on the frame last drawn by the viewer.
class LandingSurface {
    struct Face {
        glm::vec3 a,e,g,n;
        float inv;
        bool operator==(const Face& f) const {return a==f.a && e==f.e && g==f.g;}
    };
    struct Impact {
        glm::vec3 origin,velocity;
        float size,time;
        glm::vec3 normal;
    };
public:
    struct Climate { float windX,windZ,snowCover; unsigned snowSeed; };
    struct History {
        Climate field{};
        float depth=0,scale=0;
        std::vector<Face> receiver;
        std::vector<Impact> hits;
    };
    LandingSurface(Climate c,float depth,unsigned settled=0,float lost=0.f):
        climate(c),depthScale(depth),refill(settled),melt(lost) {}

    void addProfile(const std::string& bytes) {
        profiles.push_back(Profile::decode(bytes));
    }
    void stamp(const Sweep& s,unsigned pressed=0) {
        const glm::vec3 p(s[0],s[1],s[2]),d=glm::vec3(s[3],s[4],s[5])-p;
        const float len2=d.x*d.x+d.z*d.z,a=glm::radians(s[8]);
        contacts.push_back({p,d,len2>1.e-12f?1.f/len2:0.f,.5f*s[6],.5f*s[7],
                            sinf(a),cosf(a),tanf(glm::radians(s[9])),s[10],int(s[11])});
        contacts.back().pressed=pressed;
        if(s[12]>0.f) {
            const auto& m=profiles.at(size_t(s[12])-1);
            contacts.back().relief={m.heights.data(),m.columns,m.rows};
            contacts.back().roll=s[13];
        }
    }

    template<class Vertices,class Faces>
    void project(const Vertices& points,const Faces& triangles,const std::vector<Launch>& launches,
                 glm::vec2 lower=glm::vec2(1.e30f),glm::vec2 upper=glm::vec2(-1.e30f)) {
        auto point=[&](int i) {
            if(size_t(i)>=points.size())throw std::runtime_error("Invalid snow receiver vertex");
            const auto& v=points[i];
            return glm::vec3(v[0],v[1],v[2]);
        };
        glm::vec2 lo(1.e30f),hi(-1.e30f);
        for(const auto& p:points) {
            const glm::vec2 xz(p[0],p[2]);
            lo=glm::min(lo,xz);
            hi=glm::max(hi,xz);
        }
        const float span=std::max(hi.x-lo.x,hi.y-lo.y);
        coarse=std::min(16.f,1500.f/std::max(span,1.f));
        fine=coarse*4.f;
        while(fine>coarse && (span*16.f+35.f)*(fine/coarse)>1536.f)fine*=.5f;
        // Bin only near potential landings. The margins include sliding and
        // upwind samples for shelter, including at low field resolutions.
        for(const auto& l:launches) {
            const glm::vec2 o(l.origin.x,l.origin.z),d(l.velocity.x,l.velocity.z);
            lower=glm::min(lower,glm::min(o,o+2.f*d));
            upper=glm::max(upper,glm::max(o,o+2.f*d));
        }
        const float pad=.65f+5.f/coarse;
        corner=lower-pad;
        width=upper+pad-corner;
        // A spray samples only the nearby portion of the path. Keep each
        // cell in time order so a new excavation can stop at its own stamp.
        for(size_t i=0;i<contacts.size();++i) {
            const auto& c=contacts[i];
            const float r=c.halfWidth+c.halfLength+field::BankReach+
                          (c.shape==1?.12f:field::wheelShoulder(c.halfWidth));
            const glm::vec2 a(c.start.x,c.start.z),b=a+glm::vec2(c.step.x,c.step.z);
            const auto lo=glm::min(a,b)-r,hi=glm::max(a,b)+r;
            const auto first=cell(lo.x,lo.y),last=cell(hi.x,hi.y);
            for(int z=first.y;z<=last.y;++z)for(int x=first.x;x<=last.x;++x)
                local[z*side+x].push_back(i);
        }
        for(const auto& tri:triangles) {
            const auto a=point(tri[0]),b=point(tri[1]),c=point(tri[2]);
            const auto mn=glm::min(a,glm::min(b,c)),mx=glm::max(a,glm::max(b,c));
            if(mx.x<corner.x || mx.z<corner.y || mn.x>corner.x+width.x || mn.z>corner.y+width.y)continue;
            const auto n=glm::cross(b-a,c-a);
            if(n.y<1.e-12f)continue;
            const auto first=cell(mn.x,mn.z),last=cell(mx.x,mx.z);
            for(int z=first.y;z<=last.y;++z)for(int x=first.x;x<=last.x;++x)
                buckets[z*side+x].push_back(faces.size());
            faces.push_back({a,b-a,c-a,glm::normalize(n),-1.f/n.y});
        }
    }

    // Only first contact is reusable. The current impression still decides
    // where a settled piece sits. Compare the local geometry by value since
    // graph nodes can mutate their input without changing its address.
    void reuse(History& h) {
        if(melt>0.f)return;
        if(faces.size()>4096)return;
        if(h.scale!=fine || h.depth!=depthScale || h.field.windX!=climate.windX ||
           h.field.windZ!=climate.windZ || h.field.snowCover!=climate.snowCover ||
           h.field.snowSeed!=climate.snowSeed || h.receiver!=faces) {
            h.receiver=faces;
            h.field=climate;
            h.depth=depthScale;
            h.scale=fine;
            h.hits.clear();
        }
        history=&h;
    }

    struct Support {
        float y=-1.e20f;
        glm::vec3 normal{0,1,0};
        float cut=0,deposit=0;
    };
    // Both airborne impacts and new displacement use the same sweep relief
    // as the CUDA track map. Ranges allow an earlier contact to be compared
    // with a new one without re-evaluating the terrain and wind shelter.
    float cut(float x,float z,float ground,float rise,size_t first,size_t end) const {
        float result=0.f,room=field::BankReach;
        field::TimedRelief timed;
        const auto bin=cell(x,z);
        const auto& indices=local[bin.y*side+bin.x];
        auto it=first?std::lower_bound(indices.begin(),indices.end(),first):indices.begin();
        for(;it!=indices.end() && *it<end;++it) {
            const auto i=*it;
            const auto& c=contacts[i];
            const float raw=field::impression(c,x,z,ground,rise,
                1.5f/(c.relief.samples?512.f:128.f),&room);
            if(refill)timed.add(raw,c.pressed);
            else result=field::combine(result,raw);
        }
        return refill?timed.at(refill,room):fmaxf(result,-room);
    }
    void reserveContacts(size_t n) {contacts.reserve(n);}
    Support sample(float x,float z,float ceiling,bool compacted=true) const {
        auto s=ground(x,z,ceiling);
        if(s.y<-1.e19f || s.normal.y<=.22f || !depthScale)return s;
        const auto n=s.normal;
        const float inv=1.f/sqrtf(.32f+climate.windX*climate.windX+climate.windZ*climate.windZ);
        const float wx=climate.windX*inv,wz=climate.windZ*inv;
        // The wind-dependent shelter stencil is just 25 taps. Place it
        // on the CUDA lattice, including when the source is off-centre.
        float h[81];
        const float ix=floorf((x-.19f*wx)*coarse+.5f)-4.f;
        const float iz=floorf((z-.19f*wz)*coarse+.5f)-4.f;
        const float left=ix/coarse,back=iz/coarse;
        for(int j=0;j<9;j+=2)for(int i=0;i<9;i+=2) {
            // Adjacent launches share most shelter taps. Tag every tap
            // with its exact lattice coordinate, even on a hash collision.
            const float u=ix+i,v=iz+j;
            const unsigned key=unsigned(int(u))*0x85ebca6bu+unsigned(int(v))*0xc2b2ae35u;
            auto& tap=taps[key%taps.size()];
            if(tap.x!=u || tap.z!=v)tap={u,v,ground(u/coarse,v/coarse,1.e30f).y};
            h[j*9+i]=tap.y;
        }
        struct Stencil { float* heights; float left,back,scale; int side; };
        auto shelter=field::terrain(Stencil{h,left,back,coarse,9},x,s.y,z,n.x,n.y,n.z,wx,wz);
        const float supply=field::depth(climate,x,z,n.x,n.y,n.z,shelter);
        const float initial=field::layerRise(supply,depthScale,fine,1.f,true);
        const float fraction=field::remaining(supply,melt);
        const float rise=field::thaw(initial,fraction);
        if(rise>.002f) {
            if(compacted)s.cut=cut(x,z,s.y,initial,0,contacts.size())*field::reliefFraction(initial,rise);
            s.deposit=rise-s.cut;
            s.y+=s.deposit;
        }
        return s;
    }

    // Integrate the original coat over the patch that just detached. The
    // two shears in Cap::patch preserve area. The stereographic projection
    // has length scale 2R/(1+r^2) in both directions. Use the material's
    // depth here. depthScale controls the separate terrain layer.
    float shedVolume(const Launch& a) const {
        const int site=a.id%clumpCount;
        float volume=0.f;
        for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i) {
            const auto uv=Cap::patch(site%8+i/3.f,site/8+j/3.f);
            const auto n=a.coating.direction(uv);
            const float d=field::depth(climate,.30f*uv.x,.30f*uv.y,n.x,n.y,n.z,{1.f,0.f});
            const float edge=a.size*(1.f+n.y)*(snow_breakup::pitch/3.f);
            // Average the shader's subpixel fringe. A thin, translucent
            // dusting should not emit the same amount as a solid coating.
            const float cover=field::smooth(.5f+(d-.0045f)/.006f)*field::smooth(d/.0025f);
            volume+=cover*d*edge*edge;
        }
        return volume;
    }

    // All contacts share the same instance array. Reserve the same stride
    // after the cores for wheels and spheres, including mixed scenes.
    static constexpr int fragments=7;
    static void stream(std::vector<Piece>& pieces,int id,glm::vec3 pos,
                       glm::vec3 flow,float size,float angle,float exposure) {
        if(size<.00025f)return;
        auto basis=glm::mat3_cast(glm::angleAxis(angle,glm::vec3(0,1,0)))*size;
        const float speed=glm::length(flow);
        if(speed>.01f) {
            const auto dir=flow/speed;
            const float stretch=fminf(2.1f,exposure*speed);
            for(int j=0;j<3;++j)basis[j]+=dir*glm::dot(basis[j],dir)*stretch;
        }
        pieces.push_back({pos,basis,id});
    }

    void crumble(Launch a,int first,std::vector<Piece>& pieces) const {
        // Partition the equivalent bulk volume before the packet opens.
        constexpr float lobe=.12f,trail=.045f;
        constexpr float core=1.f-3*lobe-4*trail;
        const float radius=cbrtf((3.f/(4.f*3.14159265f))*shedVolume(a));
        if(radius<.0002f)return;
        // Bound the tail by the time needed to fall one diameter plus
        // terrain clearance. Use the same two-second horizon as trace().
        const float fall=2.f*a.size+.65f;
        const float vy=a.velocity.y;
        const float lifetime=std::min(2.f,.13f+(vy+sqrtf(vy*vy+19.62f*fall))/9.81f);
        a.size=cbrtf(core)*radius;
        trace(a,pieces);
        if(a.age>=lifetime)return;
        const auto random=[&](unsigned k){return random01(541u*unsigned(a.id)+k+719u);};
        const glm::vec3 up(0,1,0);
        const auto across=glm::normalize(glm::cross(a.outward,fabsf(a.outward.y)>.999f?a.side:up));
        const auto down=glm::cross(a.outward,across);
        for(int i=0;i<fragments;++i) {
            const unsigned k=unsigned(i)*9+1;
            const bool fine=i>=3;
            const float lag=(fine?.012f*(i-2):.004f*i)+.009f*random(k);
            const float t=a.age-lag;
            if(t<=0.f)continue;
            const float r=radius*cbrtf(fine?trail:lobe);
            const float phi=6.283185f*random(0)+i*2.399963f;
            const auto tangent=across*cosf(phi)+down*sinf(phi);
            // Hold the lobes at the lip until they start to separate.
            // Give fine powder a longer, more diffuse trail.
            const float detach=field::smooth(t/(.084f+.041f*random(k+1)));
            const auto drift=(fine?.15f:.09f)*tangent+(.016f+.053f*random(k+2))*a.outward;
            const auto v=a.velocity+detach*drift;
            const auto pos=a.origin+radius*((fine?.62f:.14f)*tangent+.36f*a.outward)
                           +v*t-up*(4.905f*t*t)+.41f*a.velocity*lag;
            const auto s=sample(pos.x,pos.z,a.origin.y+.5f*radius);
            const float size=r*(1.31f+.33f*detach)*field::smooth(t/.017f)*
                field::smooth((pos.y-s.y)/(1.5f*r))*field::smooth((lifetime-a.age)/.055f);
            stream(pieces,first+i,pos,v-9.81f*t*up,size,6.283185f*random(k+5),.012f/r);
        }
    }

    // Keep the heavier pieces in the cut. Smaller grains separate in flight
    // and disappear into the deposit. Reserve their slots after all cores.
    void scatter(Launch a,size_t slots,std::vector<Piece>& pieces) const {
        if(slots>INT_MAX/(fragments+1))throw std::runtime_error("Too many snow clumps");
        const int first=int(slots)+fragments*a.id;
        if(glm::dot(a.outward,a.outward)>.5f)return crumble(a,first,pieces);
        constexpr int grains=3;
        const auto random=[&](unsigned k){return random01(541u*unsigned(a.id)+k+719u);};
        const float radius=a.size;
        a.size*=.83f+.28f*random(0);
        trace(a,pieces);
        if(a.age>=.43f || radius<.001f)return;
        const glm::vec3 up(0,1,0),forward=glm::cross(a.side,up);
        for(int i=0;i<grains;++i) {
            const unsigned k=unsigned(i)*9+1;
            const float life=.19f+.17f*random(k);
            const float lag=.027f*i+.014f*random(k+6);
            const float dt=a.age-lag;
            if(dt<=0.f || dt>=life)continue;
            const float u=random(k+1);
            const float r=radius*(.57f+.27f*u);
            const float phi=6.283185f*random(k+2);
            const auto side=a.side*cosf(phi)+forward*sinf(phi);
            const auto v=a.velocity+(.05f+.10f*random(k+3))*side+
                         (.09f*random(k+4)-.045f)*up;
            // Small grains leave over a short interval. Place the trailing
            // end back towards the release site, then shear into the fall.
            const auto pos=a.origin+radius*side+v*dt-up*(4.905f*dt*dt)+.26f*a.velocity*lag;
            if(pos.y<a.origin.y-.65f)continue;
            const auto s=sample(pos.x,pos.z,a.origin.y+.5f*radius);
            const float size=r*field::smooth((life-dt)/.055f)*field::smooth((pos.y-s.y)/(1.8f*r))*field::smooth(dt/.027f);
            stream(pieces,first+i,pos,v-9.81f*dt*up,size,6.283185f*random(k+5),.013f/r);
        }
    }

    void trace(const Launch& a,std::vector<Piece>& pieces) const {
        const auto rnd=[&](unsigned k){return random01(13u*unsigned(a.id)+k);};
        const glm::vec3 up(0,1,0);
        auto position=[&](float t){return a.origin+a.velocity*t-up*(4.905f*t*t);};
        const float horizon=std::min(a.age,2.f);
        auto impact=firstContact(a,horizon,position);
        auto center=position(horizon);
        float scale=a.size,squash=1.f,t=impact.time;
        if(t<=horizon) {
            const float age=a.age-t;
            const auto v=a.velocity-9.81f*t*up;
            const float speed=std::min(0.f,glm::dot(v,impact.normal));
            const auto slip=.34f*(v-speed*impact.normal);
            const float dt=std::min(.18f,age);
            center=position(t)+slip*(dt*(1.f-dt/.36f));
            const auto floor=sample(center.x,center.z,a.origin.y+.5f*a.size);
            if(floor.y<-1.e19f)return;
            const float lift=std::max(0.f,dt*(-.095f*speed-4.905f*dt));
            const float settle=glm::smoothstep(.035f,.18f,age);
            // Loose powder disappears into the compacted skin when the
            // sphere rolls over it. Don't leave subpixel shadow casters.
            const float pressed=field::smooth(floor.cut/std::max(.004f,1.35f*a.size));
            if(pressed>=1.f)return;
            scale*=(1.f+.15f*settle)*(1.f-pressed);
            squash=(1.f-.71f*settle)*(1.f-.63f*pressed);
            center.y=floor.y+(.41f-.56f*settle)*scale*squash+lift-.002f*pressed;
            if(glm::dot(a.outward,a.outward)>.5f && floor.deposit>0.f) {
                // Embed loose grains in a soft bed, without sinking into a
                // bare receiver. Preserve the impact before consolidation.
                const float sink=glm::smoothstep(.045f,.24f,age);
                center.y-=sink*std::min(.68f*floor.deposit,.56f*scale);
            }
            t+=dt;
        } else {
            if(a.age>horizon)return;
            t=a.age;
        }
        if(scale<.00015f)return;
        auto basis=glm::mat3_cast(glm::angleAxis(6.283185f*rnd(7)+t*(7.f+18.f*rnd(8)),a.side)*
                                  glm::angleAxis(6.283185f*rnd(9),up));
        basis[0]*=scale*(1.f+.55f*rnd(10));
        basis[1]*=scale*(.55f+.40f*rnd(11));
        basis[2]*=scale;
        if(glm::dot(a.outward,a.outward)>.5f) {
            // An initially thin piece stretches down the surface, opens as
            // it falls, then spreads across the landing spot.
            const auto outward=glm::normalize(a.outward);
            const auto across=glm::normalize(glm::cross(outward,fabsf(outward.y)>.999f?a.side:up));
            const auto down=glm::cross(outward,across);
            const float open=field::smooth(t/.14f);
            const auto turn=glm::angleAxis((rnd(7)-.5f)*t*5.f,across);
            basis[0]=turn*across*scale*(1.35f+.33f*rnd(10));
            basis[1]=turn*down*scale*(1.14f+.93f*open);
            basis[2]=turn*outward*scale*(.54f+.76f*open);
        }
        for(int i=0;i<3;++i)basis[i].y*=squash;
        pieces.push_back({center,basis,a.id});
    }

private:
    // Solve against the undisturbed snow. Later stamps must not move the
    // original impact in XZ. Fixed steps give the same result after seeking.
    template<class Position>
    Impact firstContact(const Launch& a,float horizon,Position position) const {
        Impact* slot=nullptr;
        if(history && unsigned(a.id)<1024u) {
            auto& hits=history->hits;
            if(hits.size()<=size_t(a.id))hits.resize(a.id+1);
            slot=&hits[a.id];
            if(slot->size==a.size && slot->origin==a.origin && slot->velocity==a.velocity)
                return *slot;
        }
        auto support=[&](float t) {
            const auto p=position(t);
            return sample(p.x,p.z,a.origin.y+.5f*a.size,false);
        };
        float t=0.f,last=0.f;
        auto s=support(t);
        const float clearance=.45f*a.size;
        float previous=s.y;
        while(t<horizon && position(t).y>s.y+clearance) {
            last=t;
            previous=s.y;
            t=std::min(2.f,t+.05f);
            s=support(t);
        }
        if(position(t).y<=s.y+clearance) {
            for(int i=0;i<6 && t-last>.0004f;++i) {
                const float above=position(last).y-previous-clearance;
                const float below=s.y+clearance-position(t).y;
                if(below<.00015f)break;
                const float mid=last+(t-last)*std::clamp(above/(above+below),.1f,.9f);
                auto m=support(mid);
                if(position(mid).y>m.y+clearance){last=mid;previous=m.y;}
                else {s=m;t=mid;}
            }
            Impact hit{a.origin,a.velocity,a.size,t,s.normal};
            if(slot)*slot=hit;
            return hit;
        }
        return {a.origin,a.velocity,a.size,3.f,{0,1,0}};
    }

    History* history=nullptr;
    static constexpr int side=24;
    glm::ivec2 cell(float x,float z) const {
        return glm::ivec2(glm::clamp((glm::vec2(x,z)-corner)/width*float(side),0.f,float(side-1)));
    }
    Support ground(float x,float z,float ceiling) const {
        const auto bin=cell(x,z);
        Support s;
        for(const auto i:buckets[bin.y*side+bin.x]) {
            const auto& f=faces[i];
            const float dx=x-f.a.x,dz=z-f.a.z;
            const float u=(dx*f.g.z-dz*f.g.x)*f.inv;
            const float v=(dz*f.e.x-dx*f.e.z)*f.inv;
            if(u<-.00001f || v<-.00001f || u+v>1.00001f)continue;
            const float y=f.a.y+u*f.e.y+v*f.g.y;
            if(y<=ceiling && y>s.y)s={y,f.n};
        }
        return s;
    }
    Climate climate;
    float depthScale,coarse=16.f,fine=64.f;
    unsigned refill;
    float melt;
    glm::vec2 corner{},width{1};
    std::vector<field::Contact<glm::vec3>> contacts;
    std::vector<Profile> profiles;
    std::vector<Face> faces;
    std::array<std::vector<size_t>,side*side> buckets,local;
    struct Tap {float x=1.e30f,z=1.e30f,y=0.f;};
    mutable std::vector<Tap> taps=std::vector<Tap>(4093);
};

} // namespace zeno::snow
