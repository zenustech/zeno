#pragma once

// A level lip sampled at uniform horizontal arc length. Each station stores
// X,Z followed by the outward normal in the same local space. The receiving
// pool carries a distance map to the landing curve instead of the lip.
namespace zeno_water_device {
constexpr unsigned FallMapSize=512;
struct FallField {
    const float4* stations;
    const float* impact;
    unsigned count;
    float length,level,height,speed,thickness,approach;
    float turbulence,breakup,aeration,mist,spray,foam;
    float time,flight,travel,scale;
    float inletAngle,inletTurn;
    float freeze,iceDepth;
    float mapX,mapZ,mapScale;
    float worldToLocal[12];
};

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
__device__ __forceinline__ float fallSat(float v) {return fminf(1.f,fmaxf(0.f,v));}
__device__ __forceinline__ float fallRamp(float v) {v=fallSat(v);return v*v*(3.f-2.f*v);}
__device__ __forceinline__ float fallMix(float a,float b,float t) {return fmaf(t,b-a,a);}
__device__ __forceinline__ float4 fallStation(const FallField& f,float u) {
    float a=fallSat(u)*(f.count-1);
    unsigned i=unsigned(fminf(a,float(f.count-2)));
    a-=i;
    const auto p=f.stations[i],q=f.stations[i+1];
    float x=fallMix(p.z,q.z,a),z=fallMix(p.w,q.w,a);
    const float inv=rsqrtf(fmaxf(1.e-6f,x*x+z*z));
    return make_float4(fallMix(p.x,q.x,a),fallMix(p.y,q.y,a),x*inv,z*inv);
}
__device__ __forceinline__ float fallHash(unsigned a) {
    a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;
    return (float(a>>8)*(1.f/8388608.f))-1.f;
}
__device__ __forceinline__ float fallNoise(float u,float v) {
    const float i=floorf(u),j=floorf(v);
    const unsigned key=unsigned(int(i))*1597334677u+unsigned(int(j))*3812015801u;
    const float x=fallRamp(u-i),y=fallRamp(v-j);
    return fallMix(fallMix(fallHash(key),fallHash(key+1597334677u),x),
                   fallMix(fallHash(key+3812015801u),fallHash(key+3812015801u+1597334677u),x),y);
}
// V folds under the waterline, joining the two sides of the fluid ribbon.
// The signed travel time is negative upstream and zero at the lip.
// Keep fine longitudinal sampling around the lip even on a long reach.
// The quadratic extension has unit slope at the join. Motion uses its
// analytic inverse so a parcel crossing it keeps the same velocity.
__device__ __forceinline__ float fallReach(const FallField& f) {
    return fminf(f.approach,96.f*f.scale);
}
__device__ __forceinline__ float fallAge(const FallField& f,float v) {
    const float reach=fallReach(f);
    const float age=(1.f-fabsf(2.f*v-1.f))*f.travel-reach/f.speed;
    const float t=fmaxf(0.f,(-age*f.speed-32.f*f.scale)/(64.f*f.scale));
    return age-(f.approach-reach)*t*t/f.speed;
}
__device__ __forceinline__ float fallRow(const FallField& f,float age) {
    const float reach=fallReach(f);
    const float x=-age*f.speed-32.f*f.scale;
    if(x>0.f && f.approach>reach) {
        const float h=64.f*f.scale;
        const float t=2.f*x/(h+sqrtf(h*h+4.f*(f.approach-reach)*x));
        return fmaxf(0.f,1.f-t)*h/(2.f*f.speed*f.travel);
    }
    return fallSat((age+reach/f.speed)/(2.f*f.travel));
}
__device__ __forceinline__ float fallInlet(const FallField& f) {
    return fallRamp((f.approach/f.scale-64.f)/32.f);
}
__device__ __forceinline__ float fallToeRadius(const FallField& f) {
    return fminf(.23f*f.height,3.4f*f.scale+.8f*f.thickness);
}
__device__ __forceinline__ float fallToe(const FallField& f,float height) {
    return fallRamp(1.f-height/fallToeRadius(f))*f.breakup;
}
// Ramp the crest detail into the incoming river. The uninterrupted
// approach shares the same envelope for displacement and air entrainment.
__device__ __forceinline__ float fallApproach(const FallField& f,float age) {
    if(age>=0.f || f.approach<=0.f)return 1.f;
    return fallRamp(1.f+age*f.speed/fminf(f.approach,64.f*f.scale));
}
// The last half-section is elliptical. Remap arc length near its nose
// so both halves meet with a common tangent, even at low tessellation.
struct FallSection {
    float u, width, round, radius, half;
};
__device__ __forceinline__ FallSection fallSection(const FallField& f,float u,float invSpeed) {
    const float half=.5f*f.thickness*f.speed*invSpeed;
    const float radius=fminf(.23f*f.length,fmaxf(half,.28f*f.scale));
    const float end=fminf(u,1.f-u)*f.length;
    if(end>=radius)return {u,1.f,0.f,radius,half};
    const float t=fallSat(end/radius);
    const float x=t*t*(2.f-t);
    const float s=x*radius/f.length;
    return {u<.5f?s:1.f-s,sqrtf(x*(2.f-x)),1.f-x,radius,half};
}
__device__ __forceinline__ float fallThicknessRatio(float rib,float curl,float chop,float split) {
    // Keep local bulges without allowing a turbulent trough to cut
    // through the opposite face or open a hole in the sheet.
    const float d=.43f*rib+.16f*curl+split*(.19f*chop+.28f*curl);
    return d>=0.f?1.f+d:1.f/(1.f-d*(1.f-d));
}
__device__ __forceinline__ float fallBreakup(const FallField& f,float s) {
    return fallRamp((s-.21f)*1.45f)*f.breakup;
}
// Spray freezes at the banks first. Evaluate both sides of the folded
// ribbon at the same physical station, independently of the flow clock.
__device__ inline float fallFrozen(const FallField& f,float u,float age) {
    if(f.freeze<=0.f)return 0.f;
    const float h=fallSat(age/f.flight);
    const float upstream=fminf(0.f,age*f.speed/f.scale);
    const float a=u*f.length/f.scale;
    const float side=1.f-fallRamp(4.8f*fminf(u,1.f-u));
    const float veins=.22f*fallNoise(.09f*a,1.7f*h+.08f*upstream)+
                      .12f*fallNoise(.63f*a,.9f*h+.27f*upstream);
    const float onset=fminf(.88f,fmaxf(.12f,.64f+veins-.35f*side-.09f*h+.18f*fallRamp(-.08f*upstream)));
    return fallRamp(.5f+5.f*(f.freeze-onset));
}
__device__ __forceinline__ float3 fallPoint(const FallField& f,float u,float v,bool detail=true,float elapsed=0.f) {
    const float age=fallAge(f,v),t=fmaxf(age,0.f),s=fallSat(t/f.flight);
    const float vy=9.81f*t,inv=rsqrtf(f.speed*f.speed+vy*vy);
    // The section normal rotates continuously from +Y to downstream.
    // Constant discharge gives thickness proportional to inverse speed.
    const auto section=fallSection(f,u,inv);
    const auto p=fallStation(f,detail?section.u:u);
    float half=section.half;
    float dist=f.speed*age,y=f.height-4.905f*t*t;
    float shift=0.f,stretch=0.f;
    float2 bend=make_float2(0.f,0.f);
    const float inlet=age<0.f?fallInlet(f):0.f;
    if(inlet>0.f) {
        // Local crest normals can converge and fold far upstream. Gradually
        // straighten each streamline into a common or diverging fan.
        const float run=18.f*f.scale;
        const float span=inlet*(-dist-run*(1.f-expf(dist/run)));
        const float angle=f.inletAngle+f.inletTurn*(detail?section.u:u);
        bend=make_float2(span*(p.z-cosf(angle)),span*(p.w-sinf(angle)));
    }
    if(detail) {
        const float a=section.u*f.length/f.scale,b=(age-f.time+elapsed)*f.speed/f.scale;
        const float rib=fallNoise(a*.145f,b*.09f);
        const float curl=fallNoise(a*.57f+.37f*rib,b*.32f);
        const float chop=fallNoise(a*1.85f+curl*.4f,b*1.2f);
        const float split=fallBreakup(f,s);
        // Short ripples belong to the optical normal. Displacing a thin
        // sheet by metres at those frequencies folds the surface back
        // onto itself and projects hard islands of shadow onto the face.
        shift=f.scale*f.turbulence*((.19f+.29f*s)*rib+.085f*curl+.018f*chop);
        shift+=split*f.scale*(.79f*rib+.125f*curl+.018f*chop);
        stretch=split*f.scale*(.38f*rib+.054f*curl);
        // Allow the free edge to curl laterally without offsetting the
        // front and back independently. Preserve the submerged closure.
        const float edge=1.f-fallRamp(fminf(u,1.f-u)*f.length/(3.f*section.radius));
        stretch+=edge*f.turbulence*section.radius*(.26f*curl+.058f*chop+.56f*s*rib);
        half*=fallThicknessRatio(rib,curl,chop,split);
        half*=section.width;
        const float envelope=fallApproach(f,age);
        half*=envelope;
        shift*=envelope;
        stretch*=envelope;
        if(inlet>0.f) {
            // The approach and falling water share one interface. Keep the
            // return face below the bed until the water leaves the shelf.
            const float upstream=inlet*fallRamp(-dist/(8.f*f.scale));
            const float closure=fallRamp((f.approach+dist)/(5.f*f.scale));
            const float depth=upstream*closure*section.width;
            const float bed=depth*(2.2f*f.scale+1.8f*f.thickness);
            half+=.5f*bed;
            shift+=depth*f.turbulence*f.scale*(.22f*rib+.054f*curl)-.5f*bed;
        }
        // Curl both sides into a widening roll of water before submerging.
        // Use the same influence radius as the pool's impact response.
        const float toe=fallToe(f,y);
        // Limit the actual flare to the incoming thickness. A broad lip
        // rolling back underneath itself can shade the pool like a ledge.
        shift*=1.f-.6f*toe;
        half+=section.width*toe*fminf(f.thickness,.32f*fallToeRadius(f))*
              (.64f+.16f*curl+.14f*rib);
        const float submerged=f.travel-fallReach(f)/f.speed-f.flight;
        half*=fallRamp(fabsf(2.f*v-1.f)*f.travel/fmaxf(.001f,submerged));
        if(f.freeze>0.f) {
            const float ice=fallFrozen(f,u,age);
            const float facets=fallNoise(.46f*a,2.5f*s)+.38f*fallNoise(.97f*a,5.f*s);
            const float coat=f.iceDepth*(.62f+.25f*facets)*section.width;
            const float close=fallRamp(fabsf(2.f*v-1.f)*f.travel/fmaxf(.001f,submerged));
            const float shell=section.half*section.width*envelope*close;
            // Preserve the inlet closure and suppress travelling ripples
            // wherever the exposed face has locked.
            const float blend=ice*fallRamp(1.f+age*f.speed/(6.f*f.scale));
            shift=fallMix(shift,.33f*facets*coat*envelope,blend);
            half=fallMix(half,shell+coat*envelope*close,blend);
            stretch*=1.f-blend;
        }
    }
    const float h=shift+(v<=.5f?half:-half);
    dist+=h*vy*inv;
    y+=h*f.speed*inv;
    return make_float3(p.x+p.z*dist-p.w*stretch+bend.x,y+f.level,p.y+p.w*dist+p.z*stretch+bend.y);
}
// Isolated structured grids behind the sheet. Each source has a short
// tube followed by pairs of moving packets. Integer gaps in UV keep
// adjacent rings unambiguous at the seam and retain a stable motion ID.
constexpr unsigned FallTubePatches=4, FallPacketPatches=8;
constexpr unsigned FallTrailPatches=FallTubePatches+FallPacketPatches;
__device__ __forceinline__ unsigned fallTrailCount(const FallField& f,unsigned capacity) {
    if(!f.stations || f.impact || !(f.breakup>0.f || f.freeze>0.f) || f.height<2.f*f.thickness)return 0;
    const unsigned desired=unsigned(fminf(256.f,ceilf(.5f*f.length/f.scale)));
    // Spend at most one eighth of the original selection budget.
    const unsigned limit=capacity/(8*FallTrailPatches);
    return desired<limit?desired:limit;
}
__device__ __forceinline__ bool fallTrailUV(float u) {return u>1.5f;}
__device__ __forceinline__ unsigned fallSource(float u) {return unsigned(.5f*(u-1.5f));}
__device__ __forceinline__ float fallLaunch(const FallField& f,unsigned id) {
    // Sample the entire crest, concentrating secondary streams at
    // exposed ends where falling spray is seen against the cliff.
    const float h=.5f+.5f*fallHash(875u*id+123u);
    const float band=fminf(.5f,6.5f*f.scale/f.length);
    return id%4>=2?h:((id&1)?1.f-band*h*h:band*h*h);
}
__device__ __forceinline__ float fallTubeTime(const FallField& f,unsigned id) {
    return f.flight*(.27f+.10f*fallHash(3587u*id+18u));
}
__device__ __forceinline__ float fallPhase(float a) {return a-floorf(a);}
__device__ __forceinline__ float packetAge(const FallField& f,unsigned id,float v,float time) {
    const unsigned pair=unsigned(floorf(.5f*(v-FallTubePatches-.5f)));
    const unsigned parcel=2*pair+unsigned(v>float(FallTubePatches+2*pair)+1.5f);
    const float start=fallTubeTime(f,id)*.58f;
    const float span=f.flight-start;
    const float salt=.5f+.5f*fallHash(617u*id+parcel*97u);
    return start+span*fallPhase(time/span+(float(parcel)+salt)/(2*FallPacketPatches));
}
__device__ __forceinline__ float previousFallV(const FallField& f,float u,float v,float dt) {
    if(fallTrailUV(u)) {
        if(fallFrozen(f,fallLaunch(f,fallSource(u)),0.f)>.5f)return v;
        if(v>FallTubePatches)return v; // Packet phase is reevaluated at the old time.
        return fminf(float(FallTubePatches),fmaxf(0.f,v-dt*FallTubePatches/fallTubeTime(f,fallSource(u))));
    }
    const float old=fminf(.5f,fallRow(f,fallAge(f,v)-dt*(1.f-fallFrozen(f,u,fallAge(f,v)))));
    return v<.5f?old:1.f-old;
}
__device__ __forceinline__ float2 fallRing(float u,unsigned id) {
    const float theta=6.2831853f*fallPhase(u-float(2*id+2));
    return make_float2(cosf(theta),sinf(theta));
}
__device__ __forceinline__ float fallJetSpeed(const FallField& f,unsigned id) {
    return f.speed*(.53f+.29f*fallHash(23u*id+91u));
}
__device__ __forceinline__ float fallReleaseTime(const FallField& f,unsigned id) {
    return fminf(.12f*f.flight,.78f*f.thickness/f.speed)*(.9f+.65f*fallHash(id+50u));
}
__device__ __forceinline__ float3 fallTrailPoint(const FallField& f,float u,float v) {
    const unsigned id=fallSource(u);
    const float launch=fallLaunch(f,id);
    const float4 p=fallStation(f,launch);
    const bool packet=v>FallTubePatches;
    const float age=packet?packetAge(f,id,v,f.time):v*fallTubeTime(f,id)/FallTubePatches;
    const float speed=fallJetSpeed(f,id);
    const float release=fallReleaseTime(f,id);
    // Sample the underside at the instant the parcel separated. This
    // keeps the stream attached as the crest travels past the source.
    const float startV=1.f-fallRow(f,release);
    const float locked=fallFrozen(f,launch,0.f);
    if(locked>.5f) {
        // Reuse a stream's tube for a solid pendant, including when
        // waterfall breakup is disabled. Collapse its detached packets.
        const auto root=fallPoint(f,launch,startV);
        const auto ring=fallRing(u,id);
        const float h=fallSat(v/FallTubePatches);
        const float a=fallHash(id+781u);
        const float width=fminf(.45f*f.scale,f.iceDepth)*(.64f+.34f*a)*fallRamp(2.f*locked-1.f);
        const float length=fminf(.84f*f.height,(8.f+5.f*fallHash(37u*id))*width);
        const float r=width*(1.f-h)*(.91f+.09f*fallNoise(id,11.f*h));
        const float forward=width*(.31f-h*.42f)-r*ring.y;
        return make_float3(root.x+forward*p.z-r*ring.x*p.w,
            root.y+.54f*width-h*length,root.z+forward*p.w+r*ring.x*p.z);
    }
    const float3 anchor=fallPoint(f,launch,startV,true,age);
    const float t=(f.time-age)*f.speed/f.scale;
    const float eddy=fallNoise(float(id),1.37f*t);
    const float scatter=fallNoise(float(id+1201),.89f*t);
    const float r=age/f.flight;
    const float size=fminf(f.thickness,f.scale);
    float dx=speed*age+size*r*(.48f*eddy+.62f*scatter);
    float dy=-9.81f*age*(release+.5f*age);
    float offset=size*r*(1.45f*eddy+.86f*fallHash(id*33u));
    const float vy=9.81f*(age+release);
    const float inv=rsqrtf(speed*speed+vy*vy);
    float radius=size*f.breakup*(.045f+.032f*fallHash(id*77u));
    if(packet) {
        const float ring=fallPhase(.5f*(v-FallTubePatches-1.f))*2.f;
        const float h=fallSat((ring>.5f?ring-.625f:ring)/.375f);
        // Two collapsed ends per packet. The connecting triangles have
        // zero area, leaving real gaps with no alpha or shadow cards.
        const float alpha=fallRamp((age/fallTubeTime(f,id)-.58f)*3.f)*fallRamp((1.f-r)*7.f);
        // Stretch along the trajectory as successive portions accelerate.
        // Narrow the section to conserve packet volume. Cap its scale so
        // tall falls never turn the spray into fist-sized globules.
        const float elongation=1.f+.34f*vy;
        const float width=fminf(.014f,radius*.39f)*alpha*(.86f+.35f*eddy);
        const float extent=width*elongation*(2.f*h-1.f);
        radius=width*rsqrtf(elongation);
        dx+=speed*extent*inv;
        dy-=vy*extent*inv;
        radius*=4.f*h*(1.f-h);
    } else {
        const float a=v/FallTubePatches;
        const float pulse=fallNoise(float(id+791),.36f*t);
        radius*=fallRamp(5.f*(1.f-a))*(1.f-.72f*a)*fallRamp(.76f+.58f*pulse+.76f*eddy-.58f*a);
        // Bury the first ring in the underside along the inward normal.
        if(v==0.f) {
            const float along=1.1f*radius*rsqrtf(f.speed*f.speed+vy*vy);
            dy+=along*f.speed;
            dx+=along*vy;
        }
    }
    const auto ring=fallRing(u,id);
    const float h=radius*ring.y*inv;
    offset+=radius*ring.x;
    dx-=vy*h;
    dy-=speed*h;
    return make_float3(anchor.x+p.z*dx-p.w*offset,anchor.y+dy,anchor.z+p.w*dx+p.z*offset);
}
__device__ __forceinline__ float fallDistance(const FallField& f,float x,float z) {
    const float u=(x-f.mapX)*f.mapScale,v=(z-f.mapZ)*f.mapScale;
    if(!(u>=0.f && v>=0.f && u<FallMapSize-1 && v<FallMapSize-1))
        return 1.e10f;
    const int i=int(u),j=int(v);
    const float* m=f.impact+j*FallMapSize+i;
    auto a=m[0],b=m[1],c=m[FallMapSize],d=m[FallMapSize+1];
    return fallMix(fallMix(a,b,u-i),fallMix(c,d,u-i),v-j);
}
// Spread surface energy away from the toe. The returning component and
// slower lateral drift break up bands without storing a simulation history.
__device__ __forceinline__ float plunge(const FallField& f,float x,float z,float* foam=nullptr,
                                      float* bubbles=nullptr) {
    const float distance=fallDistance(f,x,z);
    const float radius=fmaxf(1.f,.31f*f.height+2.f*f.thickness);
    if(distance>5.f*radius)return 0.f;
    const float a=x/f.scale,b=z/f.scale,t=f.time;
    const float drift=fallNoise(.17f*a+.26f*t,.19f*b-.17f*t);
    const float r=distance/radius;
    const float tail=fallRamp(1.f-r*.2f)*expf(-r*.67f);
    const float phase=distance/f.scale-3.8f*t+drift;
    // Keep recirculation in local coordinates. Interpolating the closest
    // station across a medial axis can otherwise introduce narrow streaks.
    const float roll=fallNoise(.29f*a+.16f*b+.23f*t,.51f*phase+.15f*b);
    const float chop=fallNoise(a*1.3f+drift*2.f,b*1.3f-1.6f*t+roll);
    if(foam) {
        const float fine=fallNoise(4.2f*a+roll,4.2f*b+drift-2.1f*t);
        const float white=fallSat(f.foam*tail*(2.02f+1.6f*roll+.95f*chop+.8f*fine+.72f*drift));
        *foam+=white*(1.f-*foam);
        if(bubbles)*bubbles=fallSat(*bubbles+tail*f.aeration*(1.1f+.48f*chop));
    }
    const float gain=fminf(1.6f,sqrtf(f.thickness*f.speed*.16f));
    const float toe=fallToe(f,distance*.65f);
    return f.scale*gain*tail*(.37f*sinf(1.55f*phase+roll)+.66f*roll+.27f*chop+.35f*drift+
                               toe*(1.28f+.58f*roll+.32f*chop));
}
#endif
}
