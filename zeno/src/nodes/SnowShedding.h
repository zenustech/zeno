#pragma once

#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include "SnowBreakup.h"

namespace zeno::snow {

// A fixed set of releases along the first roll. Reconstruct from the path
// instead of advancing an emitter each time the viewport draws a frame.
constexpr int clumpCount=64;
constexpr float beginSlip=.32f,endSlip=1.65f;

using snow_breakup::random01;

// Use the first direction of roll in object space to orient the breakup.
// Decode the same quantized vector on the CPU and in the material.
struct Cap {
    unsigned x=128,z=255;
    void orient(glm::vec3 forward) {
        const float len=std::hypot(forward.x,forward.z);
        if(len<1.e-6f)return;
        x=unsigned(128+std::round(127*forward.x/len));
        z=unsigned(128+std::round(127*forward.z/len));
    }
    unsigned state(float arc) const {
        const float phase=std::clamp((arc-beginSlip)/(endSlip-beginSlip),0.f,1.f);
        return phase==1.f?1u:snow_breakup::Marker|(x<<15)|(z<<23)|unsigned(phase*32767.f+.5f);
    }
    static glm::vec2 patch(float i,float j) {
        const float v=j-3.5f-snow_breakup::bend(i);
        const float u=i-3.5f-snow_breakup::bend(v);
        return glm::vec2(u,v)*snow_breakup::pitch;
    }
    glm::vec3 direction(glm::vec2 p) const {
        const float r2=glm::dot(p,p);
        const auto f=glm::normalize(glm::vec2(float(x)-128.f,float(z)-128.f));
        return glm::vec3(2*(p.x*f.y+p.y*f.x),1-r2,2*(p.y*f.y-p.x*f.x))/(1+r2);
    }
    bool site(int id,float phase,glm::vec3& normal) const {
        auto p=patch(float(id%8),float(id/8));
        if(glm::dot(p,p)>.47f)return false;
        p.y+=snow_breakup::slide(phase);
        normal=direction(p);
        return true;
    }
};

inline float slide(float arc) {
    const float t=glm::smoothstep(beginSlip,endSlip,arc);
    return t*(.35f+.65f*t);
}

struct Launch {
    glm::vec3 origin,velocity,side;
    // For a sphere, size is its radius until the receiving snow field
    // supplies a depth. Wheels pass their piece size directly.
    float age,size;
    int id;
    glm::vec3 outward{0};
    Cap coating{};
};

// p is the bottom of the rolling object, in the snow receiver's space.
// Emit only at the crossing, interpolating the birth pose within the step.
template<class Emit>
inline void release(float from,float to,glm::vec3 p,glm::vec3 step,
                    glm::vec3 axis,glm::quat rotation,float radius,float halfWidth,
                    float dt,float elapsed,const Cap& coating,Emit emit) {
    if(to<=beginSlip || from>=endSlip || to<=from || !(dt>0.f) || elapsed<0.f)return;
    const glm::vec3 up(0,1,0);
    const bool ball=halfWidth==0.f;
    const int slots=ball?clumpCount:48;
    for(int i=0;i<slots;++i) {
        const auto rnd=[i](unsigned k){return random01(13u*unsigned(i)+k);};
        const float u=(float(i)+rnd(1))/slots;
        const float phase=ball?snow_breakup::releaseTime(i%8,i/8):.55f*std::sqrt(u)+.45f*u;
        const float arc=beginSlip+(endSlip-beginSlip)*phase;
        if(arc<=from || arc>to)continue;
        const float f=(arc-from)/(to-from);
        const float t=elapsed+dt*(1-f);
        const auto pose=glm::angleAxis(arc-from,axis)*rotation;
        glm::vec3 radial,side;
        if(ball) {
            glm::vec3 normal;
            if(!coating.site(i,phase,normal))continue;
            radial=pose*normal;
            side=axis;
        } else {
            const auto cap=pose*up;
            const auto downhill=cap.y*cap-up;
            const float slope=glm::length(downhill);
            if(slope<1.e-5f)continue;
            const auto tangent=downhill/slope;
            side=glm::cross(cap,tangent);
            const float angle=std::atan(.85f*slide(arc)*slope)+(.40f+.48f*rnd(2))*(1.f-.72f*u);
            radial=cap*std::cos(angle)+tangent*std::sin(angle);
        }
        const float spread=1.66f*rnd(3)-.83f;
        const float grain=rnd(4);
        const float size=ball?radius:std::min(radius,.32f)*(.014f+.061f*grain*grain);
        const auto arm=radius*radial+side*(halfWidth*spread);
        const float speed=std::sqrt(9.81f*radius);
        auto velocity=(step+(to-from)*glm::cross(axis,arm))/dt+
            speed*((.15f+.23f*rnd(5))*radial+(.22f*spread+.16f*(rnd(6)-.5f))*side);
        if(ball) {
            // Release along the moving surface. Use the outward component
            // of gravity to estimate the slip speed needed to clear it.
            const auto down=radial.y*radial-up;
            const auto tangent=down/glm::max(glm::length(down),1.e-5f);
            auto drift=(to-from)/dt*glm::cross(axis,arm)+speed*
                       ((.13f+.19f*rnd(5))*tangent+.064f*spread*glm::cross(radial,tangent));
            const float exitSpeed=speed*sqrtf(fmaxf(0.f,radial.y));
            drift+=fmaxf(0.f,exitSpeed-glm::dot(drift,tangent))*tangent;
            velocity=step/dt+drift+speed*(.011f+.027f*rnd(6))*radial;
        }
        emit(Launch{p+f*step+up*radius+arm+(ball?.004f:-.55f)*size*radial,
                    velocity,side,t,size,i,ball?radial:glm::vec3(0),coating});
    }
}

} // namespace zeno::snow
