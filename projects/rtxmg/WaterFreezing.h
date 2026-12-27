#pragma once

// Included by WaterSampling after the wave and noise primitives. All distances
// are in the undisplaced surface frame, including for animated instances.
namespace zeno_water_device {
struct IceSample {
    float solid,slush,frost;
    float thickness,margin;
    float2 point;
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

// Smooth the mechanical transition over a wider band than the visible edge.
// The grade is the river's authored rest height, never the animated swash.
__device__ __forceinline__ float freezeWater(const Surface& s,float x,float z,Sample& wave,
        Horizontal* d,float* foam,SlopeFilter* guide,float* bubbles,IceSample* optical) {
    const auto& ice=s.ice;
    if(ice.amount<=0.f)return 1.f;
    const float X=x-s.center[0],Z=z-s.center[2];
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
    const unsigned hash=foamHash(ice.seed,97);
    const float scale=.47f/ice.patchSize;
    const float u=X*scale+float(hash&65535)*.00037f,v=Z*scale+float(hash>>16)*.00037f;
    float2 g,h;
    const float broad=iceNoise(.8f*u-.6f*v,.6f*u+.8f*v,&g);
    const float fine=iceNoise(2.7f*u+1.3f*v,2.7f*v-1.3f*u,&h);
    const float raw=.5f-bias.value+.26f*broad+.092f*fine;
    const float onset=fmaxf(.17f,fminf(.82f,raw));
    const float t=amount.value-onset;
    if(t<=-.17f)return 1.f;
    const float liquid=__saturatef((.045f-t)/.215f);
    const float gain=liquid*liquid*(3.f-2.f*liquid);
    const float active=raw==onset?1.f:0.f;
    const float tx=amount.dx+active*(bias.dx-scale*(.26f*(.8f*g.x+.6f*g.y)+.092f*(2.7f*h.x-1.3f*h.y)));
    const float tz=amount.dz+active*(bias.dz-scale*(.26f*(.8f*g.y-.6f*g.x)+.092f*(1.3f*h.x+2.7f*h.y)));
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
    const float rise=.095f*thickness;
    const float slope=change*(wave.height-grade.value)+.095f*rate;
    const float dx=slope*tx+(1.f-gain)*grade.dx+bank.x,dz=slope*tz+(1.f-gain)*grade.dz+bank.y;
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
        *optical={solid,slush,frost,thickness,margin,make_float2(X,Z)};
    }
    return gain;
}
}
