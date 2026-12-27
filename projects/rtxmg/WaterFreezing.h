#pragma once

// Included by WaterSampling after the wave and noise primitives. All distances
// are in the undisplaced surface frame, including for animated instances.
namespace zeno_water_device {
struct IceSample {
    float solid,slush,frost;
    float thickness,margin;
    float2 point;
    float snowDepth; // Optical depth in metres, including the grounded fringe.
    float stress;    // Fresh, air-filled fractures at an interaction front.
    bool enclosed;   // A closed shard has its own exit, separate from the water.
    bool brash;      // Slush from broken chips too small for the plate mesh.
};
struct IceScalar { float value,dx,dz; };
// Compact radial kernels on a triangular lattice. Differentiate the same
// field for the CLAS transition and reflected rays, including on the diagonal.
__device__ __forceinline__ float iceNoise(float x,float z,float2* slope=nullptr) {
    constexpr float skew=.366025404f,unskew=.211324865f;
    const float a=x+(x+z)*skew,b=z+(x+z)*skew;
    const float u=a-floorf(a),v=b-floorf(b);
    const float px=u-(u+v)*unskew,pz=v-(u+v)*unskew;
    float value=0.f,dx=0.f,dz=0.f;
    #pragma unroll
    for(unsigned n=0;n<3;++n) {
        const unsigned i=n==2 || (n==1 && u>v),j=n==2 || (n==1 && u<=v);
        const unsigned seed=foamHash(unsigned(int(floorf(a)))+i,unsigned(int(floorf(b)))+j);
        const float gx=copysignf(seed&4?.9238795f:.3826834f,seed&1?-1.f:1.f);
        const float gz=copysignf(seed&4?.3826834f:.9238795f,seed&2?-1.f:1.f);
        const float r=px-i+n*unskew,s=pz-j+n*unskew;
        const float t=fmaxf(0.f,.5f-r*r-s*s),t3=t*t*t,h=gx*r+gz*s;
        value+=t3*t*h;
        dx+=t3*(t*gx-8.f*r*h);
        dz+=t3*(t*gz-8.f*s*h);
    }
    if(slope)*slope=make_float2(47.f*dx,47.f*dz);
    return 47.f*value;
}
__device__ __forceinline__ IceScalar iceBilinear(float l,float r,float b,float t,
                                                float u,float v,float sx,float sz) {
    const float a=l+u*(r-l),c=b+u*(t-b);
    return {a+v*(c-a),sx*((1.f-v)*(r-l)+v*(t-b)),sz*(c-a)};
}

// Wind stretches the large drifts, while shorter ridges cross them. Evaluate
// in rest coordinates so a change of tessellation never moves a deposit.
// Carry the exact spatial derivatives through the wind stretch and the
// rounded toe of the drift. The supply scale matches MakePrecipitation.
__device__ __forceinline__ IceScalar iceDrift(const IceField& ice,float x,float z) {
    const auto key=foamHash(ice.snowSeed,159u);
    const auto w=ice.snowWind;
    const float along=.72f*(w.x*x+w.y*z);
    const float X=x-w.x*along+float(key&65535)*.00037f;
    const float Z=z-w.y*along+float(key>>16)*.00037f;
    float2 a,b,c,g;
    const float bend=iceNoise(.137f*x-.081f*z,.137f*z+.081f*x,&g);
    const float u=X+.74f*bend,v=Z-.56f*bend;
    const float bank=iceNoise(.41f*u+.27f*v,.41f*v-.27f*u,&a);
    const float roll=iceNoise(1.16f*u-.83f*v,1.16f*v+.83f*u,&b);
    const float fold=iceNoise(2.03f*x+2.69f*z+bank,2.03f*z-2.69f*x,&c);
    const float supply=ice.snowCover-.34f+.34f*bank+.14f*roll+.044f*fold;
    if(supply<=0.f)return {};
    const float m=.34f+.044f*c.x;
    const float du=m*(.41f*a.x-.27f*a.y)+.14f*(1.16f*b.x+.83f*b.y);
    const float dv=m*(.41f*a.y+.27f*a.x)+.14f*(1.16f*b.y-.83f*b.x);
    const float stretch=.72f*(w.x*du+w.y*dv);
    const float turn=.74f*du-.56f*dv;
    const float dx=du-w.x*stretch+.044f*(2.03f*c.x-2.69f*c.y)+turn*(.137f*g.x+.081f*g.y);
    const float dz=dv-w.y*stretch+.044f*(2.03f*c.y+2.69f*c.x)+turn*(.137f*g.y-.081f*g.x);
    const float scale=.064f*wakeRamp(6.f*ice.snowCover);
    const float r=fminf(1.f,supply/.14f);
    if(supply>=1.07f)return {scale};
    return {scale*(supply-.07f*r*(2.f-r)),scale*r*dx,scale*r*dz};
}

// Smooth the maximum over a narrow band, including its gradient.
__device__ __forceinline__ IceScalar iceUnion(IceScalar a,IceScalar b,float width) {
    const float w=__saturatef(.5f+.5f*(b.value-a.value)/width);
    return {a.value+w*(b.value-a.value+width*(1.f-w)),a.dx+w*(b.dx-a.dx),a.dz+w*(b.dz-a.dz)};
}

// Signed distance to a chipped, rotating plate, with its spatial gradient.
// The maximum over the faces cuts the sides flat without a texture atlas.
__device__ __forceinline__ IceScalar icePlate(const IcePlate& p,float x,float z) {
    const float u=p.c*x+p.s*z,v=p.c*z-p.s*x;
    const float a=fabsf(u)-p.radius,b=fabsf(v)-.76f*p.radius;
    const float c=fabsf(.8f*u+.6f*v)-.89f*p.radius;
    const float e=fabsf(.6f*u-.8f*v)-.98f*p.radius;
    const float w=.035f*p.radius;
    const float i=copysignf(1.f,.8f*u+.6f*v),j=copysignf(1.f,.6f*u-.8f*v);
    const auto box=iceUnion({a,copysignf(1.f,u),0.f},{b,0.f,copysignf(1.f,v)},w);
    const auto bevel=iceUnion({c,.8f*i,.6f*i},{e,.6f*j,-.8f*j},w);
    const auto d=iceUnion(box,bevel,w);
    return {d.value,p.c*d.dx-p.s*d.dz,p.s*d.dx+p.c*d.dz};
}

// The same half planes bound the intact sheet and clip its loose cells.
// Their two closest faces meet on the continuation of a radial fissure.
__device__ __forceinline__ IceScalar iceRim(const IceBreak& b,float x,float z,float* gap=nullptr) {
    IceScalar rim{-1.e30f};
    float next=rim.value;
    #pragma unroll
    for(unsigned i=0;i<ImpactFacets;++i) {
        const auto n=b.facets[i];
        const float h=x*n.x+z*n.z;
        next=fmaxf(next,fminf(h,rim.value));
        if(h>rim.value)rim={h,n.x,n.z};
    }
    if(gap)*gap=rim.value-next;
    return rim;
}

// Keep openings and plate silhouettes in the same implicit field as the
// freeze front. Gradients include the feathered transition to moving water.
__device__ __forceinline__ float breakIce(const Surface& s,float x,float z,bool optical,
                                         float& t,float& tx,float& tz,IceScalar& grade,float& brash) {
    float stress=0.f;
    IceScalar tilt{},support{};
    #pragma unroll 1
    for(unsigned k=0;k<s.wakeCount;++k) {
        const auto& b=s.ice.breaks[k];
        if(b.life<=0.f)continue;
        const auto& w=s.wakes[k].wake;
        const float X=x-w.x,Z=z-w.z,R=b.radius;
        const bool impact=w.impulseDuration>0.f;
        const float axis=X*w.fx+Z*w.fz;
        const float bow=fmaxf(.5f*w.hullLength,w.width)-.81f*R;
        float age,life=b.life,rx,rz,projectionSlope=0.f;
        if(impact) {
            age=w.phase;
            // Round the two ends of the swept path. For an angular rim
            // the gradient need not be perpendicular to the path there.
            const float d=fmaxf(.000001f,b.dx*b.dx+b.dz*b.dz);
            const float u=(X*b.dx+Z*b.dz)/d;
            const float a=__saturatef(.5f+6.25f*fminf(u,1.f-u));
            projectionSlope=a/d;
            const float f=a==1.f?u:(u<.5f?.08f*a*a:1.f-.08f*a*a);
            rx=X-f*b.dx;rz=Z-f*b.dz;
        } else {
            if(axis>bow+R*2.f || axis< -w.length-2.f*R)continue;
            const float f=fminf(bow,fmaxf(-w.length,axis));
            rx=X-f*w.fx;rz=Z-f*w.fz;
            age=fmaxf(0.f,(bow-axis)/w.speed);
            if(s.ice.refreeze>0.f)life=1.f-wakeRamp((age/s.ice.refreeze-.45f)/.55f);
        }
        if(rx*rx+rz*rz>4.f*R*R || life<=0.f)continue;
        const float dist=sqrtf(rx*rx+rz*rz+.0000001f);
        IceScalar rim{dist,rx/dist,rz/dist};
        if(impact) {
            rim=iceRim(b,rx,rz);
            // Differentiate through the projection onto the current path.
            const float g=(rim.dx*b.dx+rim.dz*b.dz)*projectionSlope;
            rim.dx-=g*b.dx;rim.dz-=g*b.dz;
        }
        float2 grad;
        const float freq=impact?7.3f:3.1f,amplitude=impact?.029f:.078f;
        const float noise=iceNoise(freq*x/R,freq*z/R,&grad);
        const float r=rim.value+amplitude*R*noise;
        if(optical && impact) {
            // Fissures propagate ahead of the opening, then branch.
            const float len=sqrtf(X*X+Z*Z);
            const float reach=fminf(1.8f,w.iceLoad*1.86f)*R;
            if(len<reach) {
                const float split=iceNoise(2.4f*x/R,2.4f*z/R);
                const float bend=.052f*split+.012f*noise;
                float ray;
                iceRim(b,X-bend*Z,Z+bend*X,&ray);
                const float grain=iceNoise(X/R+.34f,Z/R-.72f);
                const float fork=fabsf(ray-(.086f*grain+.05f*split)*len);
                const float lenMax=reach*(.79f+.30f*grain+.15f*split+.075f*noise);
                const float front=wakeRamp((fminf(age*11.f*R,lenMax)-len)/(.21f*R));
                const float width=(.0036f*R+.0016f)*(1.f+.48f*split);
                const float line=1.f-wakeRamp(ray/width);
                const float branch=(1.f-wakeRamp(fork/width))*wakeRamp(3.f*grain);
                stress=fmaxf(stress,life*front*(line+.47f*branch));
            }
        }
        if(w.iceLoad<1.f)continue;
        const float spread=impact?wakeRamp(age/.19f):1.f;
        const float radius=R*spread*life;
        const float width=fminf(.36f,fmaxf(.04f,.106f*R));
        if(r>=radius+width || radius<=0.f)continue;
        if(optical && s.ice.slush>0.f && r<radius) {
            // Leave the strike and propeller path relatively clear. Fines
            // collect on the shoulders, and travel with a river impact.
            const float u=impact?x-.77f*b.dx:x;
            const float v=impact?z-.77f*b.dz:z;
            const float clump=iceNoise(3.9f*u/R,3.9f*v/R);
            const float band=wakeRamp(1.9f*r/R+.41f*clump-.36f);
            const float edge=wakeRamp((radius-r)/width);
            brash=fmaxf(brash,s.ice.slush*life*edge*band*(.72f+.28f*clump));
        }
        const float inv=.23f/width;
        float dr=0.f;
        if(!impact && axis<bow && axis> -w.length && s.ice.refreeze>0.f) {
            const float a=__saturatef((age/s.ice.refreeze-.45f)/.55f);
            dr=R*6.f*a*(1.f-a)/(.55f*s.ice.refreeze*w.speed);
        }
        const float q=__saturatef(radius/width);
        const float open=q*q*(3.f-2.f*q),dw=dr*6.f*q*(1.f-q)/width;
        const float edge=(r-radius)*inv;
        const float nx=rim.dx+freq*amplitude*grad.x-dr*w.fx,nz=rim.dz+freq*amplitude*grad.y-dr*w.fz;
        IceScalar cut{edge*open+.23f*(1.f-open),nx*inv*open+(edge-.23f)*dw*w.fx,
                     nz*inv*open+(edge-.23f)*dw*w.fz};
        IceScalar plane{},total{};
        const float along=x*w.fx+z*w.fz;
        const int row=int(floorf(along/b.rowLength)-b.firstRow);
        const int first=impact?0:max(0,2*(row-1));
        const int end=impact?int(PlateCount):min(int(PlateCount),2*(row+2));
        #pragma unroll 1
        for(int i=first;!s.ice.detached && i<end;++i) {
            const auto& p=b.plates[i];
            if(!p.radius)continue;
            const float a=X-p.x,c=Z-p.z;
            const float bound=1.3f*(p.radius+width);
            if(a*a+c*c>bound*bound)continue;
            const auto face=icePlate(p,a,c);
            const float v=-face.value*inv;
            cut=iceUnion(cut,{v,-face.dx*inv,-face.dz*inv},.026f);
            if(v<=-.17f)continue;
            // Smoothly transfer the plane height when two floes touch.
            const float h=p.lift+a*p.dx+c*p.dz;
            const float u=__saturatef((v+.17f)/.215f);
            const float weight=u*u*(3.f-2.f*u);
            const float scale=-inv*6.f*u*(1.f-u)/.215f;
            total.value+=weight;total.dx+=scale*face.dx;total.dz+=scale*face.dz;
            plane.value+=weight*h;
            plane.dx+=weight*p.dx+h*scale*face.dx;
            plane.dz+=weight*p.dz+h*scale*face.dz;
        }
        // Join crossing cuts with a smooth minimum. Never swap between two
        // unrelated plate heights on the bisector of overlapping wakes.
        const float blend=__saturatef(.5f+(t-cut.value)*10.f);
        t+=blend*(cut.value-t-.05f*(1.f-blend));
        tx+=blend*(cut.dx-tx);tz+=blend*(cut.dz-tz);
        if(total.value<=0.f)continue;
        const float u=__saturatef((radius-r)/width);
        const float fade=u*u*(3.f-2.f*u),slope=6.f*u*(1.f-u)/width;
        const float sx=fade*dw*w.fx-open*slope*nx,sz=fade*dw*w.fz-open*slope*nz;
        auto accumulate=[&](IceScalar& a,const IceScalar& b) {
            a.value+=fade*open*b.value;
            a.dx+=fade*open*b.dx+b.value*sx;
            a.dz+=fade*open*b.dz+b.value*sz;
        };
        accumulate(tilt,plane);
        accumulate(support,total);
    }
    if(support.value>.96f) {
        support=iceUnion(support,{1.f,0.f,0.f},.04f);
        tilt.value/=support.value;
        tilt.dx=(tilt.dx-tilt.value*support.dx)/support.value;
        tilt.dz=(tilt.dz-tilt.value*support.dz)/support.value;
    }
    grade.value+=tilt.value;grade.dx+=tilt.dx;grade.dz+=tilt.dz;
    return stress*(1.f-__saturatef(support.value));
}

// In the drifting frame, the bisector of adjacent nuclei is a lead.
// Derivatives are returned in metres, shared by displacement and shading.
__device__ inline IceScalar iceLead(const IceField& field,float x,float z) {
    const float scale=1.f/field.patchSize;
    const float a=x*scale,b=z*scale;
    const int ix=int(floorf(a)),iz=int(floorf(b));
    float m=100.f,n=100.f;
    float2 first{},second{};
    #pragma unroll 1
    for(int i=0;i<9;++i) {
        const int u=ix+i%3-1,v=iz+i/3-1;
        const unsigned h=foamHash(unsigned(u)+field.seed,unsigned(v));
        const float2 p=make_float2(a-u-.14f-.72f*float(h&65535u)/65535.f,
                                   b-v-.14f-.72f*float(h>>16)/65535.f);
        const float d=p.x*p.x+p.y*p.y;
        if(d<m) {n=m;second=first;m=d;first=p;}
        else if(d<n) {n=d;second=p;}
    }
    // The difference of squared distances stays continuous even at
    // junctions where the second nearest neighbour changes.
    return {.5f*(n-m),(second.x-first.x)*scale,(second.y-first.y)*scale};
}
// Smooth the mechanical transition over a wider band than the visible edge.
// The grade is the river's authored rest height, never the animated swash.
__device__ __forceinline__ float freezeWater(const Surface& s,float x,float z,Sample& wave,
        Horizontal* d,float* foam,SlopeFilter* guide,float* bubbles,IceSample* optical) {
    const auto& ice=s.ice;
    if(ice.amount<=0.f)return 1.f;
    float X=x-s.center[0],Z=z-s.center[2];
    IceScalar amount{ice.amount},bias{},grade{},bed{4.f};
    if(ice.mask) {
        const float sx=(ice.width-1)/s.size[0],sz=(ice.height-1)/s.size[1];
        const float a=X/s.size[0]+.5f,b=Z/s.size[1]+.5f;
        const float u=__saturatef(a)*(ice.width-1),v=__saturatef(b)*(ice.height-1);
        const unsigned i=unsigned(u),j=unsigned(v);
        const auto* p=ice.mask+j*ice.width+i;
        const unsigned k=i+1<ice.width,h=j+1<ice.height?ice.width:0;
        const auto m=iceBilinear(p[0],p[k],p[h],p[h+k],u-i,v-j,
                                 a>0 && a<1?sx:0,b>0 && b<1?sz:0);
        const float scale=ice.amount*(1.f/255.f);
        amount={scale*m.value,scale*m.dx,scale*m.dz};
        if(amount.value<=0.f)return 1.f;
    }
    if(ice.bed) {
        const auto& g=s.shore;
        const float u=(x-g.x)*g.scale,v=(z-g.z)*g.scale;
        if(u>=0 && v>=0 && u<g.size-1 && v<g.size-1) {
            const unsigned i=unsigned(u),j=unsigned(v);
            const auto* p=ice.bed+j*g.size+i;
            const auto a=p[0],b=p[1],c=p[g.size],e=p[g.size+1];
            bias=iceBilinear(a.x,b.x,c.x,e.x,u-i,v-j,g.scale,g.scale);
            grade=iceBilinear(a.y,b.y,c.y,e.y,u-i,v-j,g.scale,g.scale);
            bed=iceBilinear(a.z,b.z,c.z,e.z,u-i,v-j,g.scale,g.scale);
        }
    } else if(!isOcean(s)) {
        const float u=2.f*X/s.size[0],v=2.f*Z/s.size[1];
        const float r=s.ellipse?sqrtf(u*u+v*v):fmaxf(fabsf(u),fabsf(v));
        const float w=ice.shore*.32f*r*r;
        const float du=s.ellipse || fabsf(u)>fabsf(v)?u:0.f;
        const float dv=s.ellipse || fabsf(u)<=fabsf(v)?v:0.f;
        bias={w*r*r-.06f*ice.shore,8.f*w*du/s.size[0],8.f*w*dv/s.size[1]};
    }
    // Rotated octaves break up the front without following the FFT phase.
    X-=ice.drift.x;Z-=ice.drift.y;
    const unsigned hash=foamHash(ice.seed,97);
    const float scale=.47f/ice.patchSize;
    const float u=X*scale+float(hash&65535)*.00037f,v=Z*scale+float(hash>>16)*.00037f;
    float2 g,h;
    const float broad=iceNoise(.8f*u-.6f*v,.6f*u+.8f*v,&g);
    const float fine=iceNoise(2.7f*u+1.3f*v,2.7f*v-1.3f*u,&h);
    const float raw=.5f-bias.value+.26f*broad+.092f*fine;
    const float onset=fmaxf(.17f,fminf(.82f,raw));
    float t=amount.value-onset;
    if(t<=-.17f)return 1.f;
    const float active=raw==onset?1.f:0.f;
    float tx=amount.dx+active*(bias.dx-scale*(.26f*(.8f*g.x+.6f*g.y)+.092f*(2.7f*h.x-1.3f*h.y)));
    float tz=amount.dz+active*(bias.dz-scale*(.26f*(.8f*g.y-.6f*g.x)+.092f*(1.3f*h.x+2.7f*h.y)));
    float stress=0.f,brash=0.f;
    IceScalar ridge{};
    if(ice.pack) {
        const auto line=iceLead(ice,X,Z);
        // Let the colder bands fuse across cell boundaries and open up
        // broad, irregular channels between groups of floes. Keep the
        // gradient of the same field for the geometric wave normal.
        float2 chips,shards;
        const float chipped=iceNoise(8.f*u-4.f*v,8.f*v+4.f*u,&chips);
        const float jagged=iceNoise(37.f*u+19.f*v,37.f*v-19.f*u,&shards);
        const float r=line.value+.008f-.20f*(1.f-amount.value)-.105f*broad+.064f*fine+
                      .025f*chipped+.007f*jagged;
        const float rx=line.dx+.20f*amount.dx+scale*(-.105f*(.8f*g.x+.6f*g.y)+.064f*(2.7f*h.x-1.3f*h.y)
            +.025f*(8.f*chips.x+4.f*chips.y)+.007f*(37.f*shards.x-19.f*shards.y));
        const float rz=line.dz+.20f*amount.dz+scale*(-.105f*(.8f*g.y-.6f*g.x)+.064f*(1.3f*h.x+2.7f*h.y)
            +.025f*(8.f*chips.y-4.f*chips.x)+.007f*(37.f*shards.y+19.f*shards.x));
        const auto cover=iceUnion({-t,-tx,-tz},{-6.f*r,-6.f*rx,-6.f*rz},.06f);
        t=-cover.value;tx=-cover.dx;tz=-cover.dz;
        if(t<=-.17f)return 1.f;
        // Ridges on the solid side of compressed margins. Round both
        // shoulders so the displacement and its normal vanish together.
        if(r>0.f && r<.128f && ice.ridgeHeight>0.f) {
            float2 d;
            const float rubble=iceNoise(27.f*u,27.f*v,&d);
            const float compression=__saturatef(.21f+.73f*fine+.46f*chipped);
            const float strength=compression*compression*(3.f-2.f*compression);
            const float fragment=.64f+.36f*rubble;
            const float base=strength*fragment;
            const float ds=6.f*compression*(1.f-compression)*fragment;
            const float l=r/.128f,w=4.f*l*(1.f-l);
            const float f=ice.ridgeHeight*w*w;
            const float k=ice.ridgeHeight*8.f*w*(1.f-2.f*l)*base/.128f;
            ridge={f*base,k*rx+f*scale*(ds*(.73f*(2.7f*h.x-1.3f*h.y)+.46f*(8.f*chips.x+4.f*chips.y))+.36f*27.f*strength*d.x),
                k*rz+f*scale*(ds*(.73f*(1.3f*h.x+2.7f*h.y)+.46f*(8.f*chips.y-4.f*chips.x))+.36f*27.f*strength*d.y)};
        }
    }
#ifndef ZENO_WATER_NO_WAKE
    if(ice.breaks) {
        stress=breakIce(s,x,z,optical!=nullptr,t,tx,tz,grade,brash);
        if(t<=-.17f) {
            // Meet the sheet's own slushy rim at zero coverage.
            brash*=wakeRamp((-t-.17f)/.065f);
            if(optical && brash>0.f)*optical={0.f,brash,0.f,0.f,0.f,make_float2(X,Z),0.f,0.f,false,true};
            return 1.f;
        }
    }
#endif
    const float liquid=__saturatef((.045f-t)/.215f);
    const float gain=liquid*liquid*(3.f-2.f*liquid);
    const float change=-6.f*liquid*(1.f-liquid)/.215f;
    // Ground the sheet where its submerged portion reaches the bed. A smooth
    // minimum keeps the top, its gradient and motion continuous as it grows.
    const float depth=__saturatef((t+.05f)/.22f);
    const float full=ice.thickness*depth*depth*(3.f-2.f*depth);
    float thickness=full;
    float rate=ice.thickness*6.f*depth*(1.f-depth)/.22f;
    float2 bank{};
    if(ice.bed && bed.value<1.81f*full) {
        // The 90.5% draft never exceeds the available depth. At the
        // crossover both height derivatives match the free sheet.
        const float q=full>0.f?__saturatef(bed.value/(1.81f*full)):0.f;
        thickness=full*q*(2.f-q);
        rate*=q*q;
        const float slope=bed.value>0.f?(.095f/.905f)*(1.f-q):0.f;
        bank=make_float2(slope*bed.dx,slope*bed.dz);
    }
    float rise=.095f*thickness;
    const float slope=change*(wave.height-grade.value)+.095f*rate;
    float dx=slope*tx+(1.f-gain)*grade.dx+bank.x,dz=slope*tz+(1.f-gain)*grade.dz+bank.y;
    float snow=0.f;
    if(ridge.value>0.f) {
        const float q=__saturatef(thickness/.07f),support=q*q*(3.f-2.f*q);
        const float grad=6.f*q*(1.f-q)*ridge.value/.07f;
        rise+=support*ridge.value;
        dx+=support*ridge.dx+grad*(rate*tx+bank.x/.095f);
        dz+=support*ridge.dz+grad*(rate*tz+bank.y/.095f);
        stress+=support*ridge.value/ice.ridgeHeight;
    }
    if(ice.snowCover>0.f && t>.045f && (thickness>0.f || (optical && bed.value>-.04f))) {
        // A stationary sheet supports powder. Fade its load as the sheet
        // thins at the bank or the freeze front retreats into slush.
        const auto drift=iceDrift(ice,X,Z);
        const float a=__saturatef((t-.045f)/.125f),b=__saturatef(thickness/.06f);
        const float firm=a*a*(3.f-2.f*a),thick=b*b*(3.f-2.f*b);
        const float support=firm*thick;
        const float da=drift.value*thick*6.f*a*(1.f-a)/.125f;
        const float db=drift.value*firm*6.f*b*(1.f-b)/.06f;
        rise+=drift.value*support;
        dx+=drift.dx*support+(da+db*rate)*tx+db*bank.x/.095f;
        dz+=drift.dz*support+(da+db*rate)*tz+db*bank.y/.095f;
        // The raised layer tapers to zero at the bed, but the exposed
        // ground supports the same dusting up to the actual mesh contact.
        // Use the undrafted thickness here so no bare ring outlines land.
        if(optical)snow=drift.value*firm*wakeRamp(full/.06f)*wakeRamp(1.f+bed.value/.04f);
    }
    wave={grade.value+gain*(wave.height-grade.value)+rise,gain*wave.dx+dx,gain*wave.dz+dz};
    auto damp=[&](Horizontal& a) {
        a.xx=gain*a.xx+a.x*change*tx;a.xz=gain*a.xz+a.x*change*tz;
        a.zx=gain*a.zx+a.z*change*tx;a.zz=gain*a.zz+a.z*change*tz;
        a.x*=gain;a.z*=gain;
    };
    if(d)damp(*d);
    if(guide) {
        damp(guide->horizontal);
        guide->dx=gain*guide->dx+dx;guide->dz=gain*guide->dz+dz;
        guide->variance*=gain*gain;
        guide->direction.x*=gain*gain;guide->direction.y*=gain*gain;
        guide->foamSlope.x*=gain;guide->foamSlope.y*=gain;
    }
    if(foam)*foam*=gain;
    if(bubbles)*bubbles*=gain;
    if(optical) {
        // Use undeformed, rotated octaves. Domain warping every octave
        // by the last one produces broad swirling bands on flat ice.
        const float grain=iceNoise(8.f*u-4.f*v,8.f*v+4.f*u);
        const float chip=iceNoise(37.f*u+19.f*v,37.f*v-19.f*u);
        const float edge=t+.055f*grain+.028f*chip;
        const float solid=wakeRamp((edge+.016f)/.036f);
        const float rim=1.f-wakeRamp(fabsf(edge+.006f)*24.f);
        const float pieces=wakeRamp((edge+.082f)/.06f)*wakeRamp((chip+.44f*grain+.06f)*2.5f);
        const float slush=ice.slush*(.48f*rim+(1.f-.48f*rim)*pieces*(1.f-wakeRamp((edge+.01f)/.046f)));
        const float frost=__saturatef(.45f+.27f*fine+.46f*grain+.32f*chip+.19f*rim);
        const float margin=ice.bed?1.f-wakeRamp(bed.value/(.10f+.75f*ice.thickness)):0.f;
        *optical={solid,slush,frost,thickness,margin,make_float2(X,Z),snow,stress};
    }
    return gain;
}
}
