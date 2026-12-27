#pragma once
#include "WaterSampling.h"

namespace zeno_water_device {

// Integrate a finite ice layer at the water interface. The parallel lower
// interface restores the water ray's direction by Snell's law. Keep the
// original water medium on the path stack and trace the contents of the
// slab analytically, so shallow geometry can still intercept the ray.
struct IceOptics {
    float scatter, roughness, absorption, clearMargin;
    float2 slope;
    float powder;
};

// One layer of flattened air lenses. Jitter and maximum radius are bounded
// so a lens cannot be cut off at its cell edge. Fade to average coverage
// before the lens is smaller than a pixel.
__device__ __forceinline__ float iceLenses(float x,float z,float pixel,float density) {
    const unsigned h=foamHash(unsigned(int(floorf(x))),unsigned(int(floorf(z))));
    const float u=x-floorf(x)-.5f+.52f*(float(h&1023u)/1024.f-.5f);
    const float v=z-floorf(z)-.5f+.52f*(float((h>>10)&1023u)/1024.f-.5f);
    const float size=float((h>>20)&63u)/63.f;
    const float r=.032f+.126f*size*size;
    const float d=sqrtf(u*u+v*v);
    const float w=fminf(.08f,.014f+.52f*pixel);
    const float edge=d-r;
    const float light=__saturatef(.5f+(.52f*v-.35f*u)/r);
    const float lens=(.10f+.34f*light)*wakeRamp(.5f-edge/w)+
        (.44f+.50f*light)*wakeRamp(1.f-fabsf(edge)/w);
    const float presence=wakeRamp((density-float(h>>26)/64.f)*8.f);
    return presence*lens*(r/fmaxf(r,w))*(1.f-wakeRamp(pixel*2.5f));
}

// Linear interpolation of a random stress field on equilateral triangles.
// Adjacent faces agree on the two endpoints, so the zero contour can turn
// and branch without drawing the grid itself. Return signed metres and
// the projected part of the in-ice ray perpendicular to the fracture.
__device__ __forceinline__ float2 iceStress(float x,float z,float2 travel,float scale,unsigned seed) {
    const float a=scale*(x-.57735027f*z),b=scale*1.15470054f*z;
    const float u=a-floorf(a),v=b-floorf(b);
    const bool flip=u+v>1.f;
    const unsigned i=unsigned(int(floorf(a)))+flip,j=unsigned(int(floorf(b)))+flip;
    const int step=flip?-1:1;
    auto value=[&](unsigned l,unsigned r) {
        const unsigned h=foamHash(l+seed,r);
        return copysignf(.15f+float(h>>9)*(.85f/8388608.f),h&1u?1.f:-1.f);
    };
    const float base=value(i,j),du=value(i+step,j)-base,dv=value(i,j+step)-base;
    const float stress=base+du*(flip?1.f-u:u)+dv*(flip?1.f-v:v);
    const float dx=step*du,dz=step*(2.f*dv-du)*.57735027f;
    const float inv=rsqrtf(fmaxf(.04f,dx*dx+dz*dz));
    return make_float2(stress*inv/scale,(dx*travel.x+dz*travel.y)*inv);
}

// Thin top glint and the widening face underneath it.
__device__ __forceinline__ float iceSeam(float2 stress,float pixel,float width,float& lip) {
    const float aa=width+.65f*pixel;
    const float hair=wakeRamp(1.f-fabsf(stress.x)/aa)*(width/aa);
    lip=fmaxf(lip,hair);
    const float sweep=.24f*stress.y;
    const float extent=.5f*fabsf(sweep);
    const float wall=fabsf(stress.x+.5f*sweep);
    const float softness=aa+.36f*extent;
    const float side=wakeRamp((extent+softness-wall)/(2.f*softness));
    const float inner=side*__saturatef(extent/aa);
    return hair+.35f*inner*(1.f-wakeRamp(wall/(extent+aa)));
}

template<bool shadow>
__device__ __forceinline__ IceOptics bareIce(const IceField& field,const IceSample& ice,
                                              float3 incident,float pixel) {
    // incident is in the sheet's local tangent frame, +Y above the water.
    const float eta=incident.y<0.f?1.f/1.31f:1.333f/1.31f;
    const float cosine=sqrtf(fmaxf(.001f,1.f-eta*eta*(1.f-incident.y*incident.y)));
    const float path=ice.thickness/cosine;
    const float2 travel=make_float2(incident.x*eta*path,incident.z*eta*path);
    const unsigned key=foamHash(field.seed,91u);
    const float X=ice.point.x+float(key&65535u)*.001f;
    const float Z=ice.point.y+float(key>>16)*.001f;
    const float px=fmaxf(pixel,1.1920929e-7f*fmaxf(fabsf(X),fabsf(Z)));
    const float large=iceNoise(1.3f*X+.84f*Z,1.3f*Z-.84f*X);
    float2 g{},h{};
    const float small=shadow?0.f:iceNoise(4.3f*X-2.6f*Z,4.3f*Z+2.6f*X,&g);
    const float grain=shadow?0.f:iceNoise(16.f*X+11.f*Z,16.f*Z-11.f*X,&h);
    const float midFilter=1.f-wakeRamp(6.f*px);
    const float fineFilter=1.f-wakeRamp(23.f*px);
    // Elongated frost at two scales, with slowly changing orientation.
    const float shear=2.7f*X+1.61f*Z+.27f*large;
    const float along=.38f*Z-.24f*X;
    const float drift=shadow?0.f:iceNoise(shear,along);
    const float veins=shadow?0.f:iceNoise(5.f*shear+small*.28f,along*6.f);
    const float frost=__saturatef(.20f+.50f*ice.frost+.16f*large+.16f*drift+
        (.12f*small+.09f*veins)*midFilter+.095f*grain*fineFilter);
    // The thinnest rim is clear with broken strands of white, grounded ice.
    const float rim=ice.margin;
    const float locked=wakeRamp(ice.thickness*20.f);
    const float strand=__saturatef(.18f+.68f*frost+.16f*grain*fineFilter);
    const float chips=rim*(1.f-rim)*3.f*strand;
    const float haze=(1.f-field.clarity);
    // A clear skin can cover cloudy ice. Sample the buried layer along
    // the refracted ray, independently of the surface polishing below.
    const float coreX=X+.61f*travel.x,coreZ=Z+.61f*travel.y;
    const float cloud=iceNoise(.29f*coreX-.126f*coreZ,.11f*coreZ+.09f*coreX);
    const float cloudy=wakeRamp(.36f+.52f*cloud+.25f*ice.frost+.09f*large);
    const float wet=wakeRamp(.96f-.91f*ice.frost-.52f*large+.26f*drift);
    float lip=0.f,fracture=0.f,air=0.f;
    if(!shadow && field.cracks>0.f && ice.solid>0.f && locked>0.f && px<.23f) {
        const float rough=.020f*large+.009f*small+.003f*grain;
        const float scale=.46f+.43f*field.cracks;
        auto main=iceStress(X,Z,travel,scale,key);
        main.x+=rough;
        const float strength=wakeRamp(3.f*(field.cracks+.33f*large+.27f*ice.frost-.26f));
        const float width=.00086f+.0024f*frost;
        fracture=iceSeam(main,px,width,lip);
        // Shorter fissures at angles to a primary fault. Fade to both
        // sides of the parent so they stop within the same sheet.
        if(fabsf(main.x)<.39f && px<.035f) {
            auto smallFault=iceStress(.68f*X+.73f*Z,.68f*Z-.73f*X,
                make_float2(.68f*travel.x+.73f*travel.y,.68f*travel.y-.73f*travel.x),2.76f*scale,key+19u);
            smallFault.x-=rough*.53f;
            const float taper=(1.f-wakeRamp(fabsf(main.x)*2.57f))*(1.f-wakeRamp(px*29.f));
            fracture+=.67f*taper*iceSeam(smallFault,px,width*.55f,lip);
        }
        const float visible=strength*locked*(1.f-wakeRamp(px*4.35f));
        fracture*=visible;
        lip*=visible;
    }
    if(field.bubbles>0.f && locked>0.f) {
        const float pockets=wakeRamp((.48f*frost+.12f*large+.4f*cloud-.08f)*2.5f);
        const float density=field.bubbles*(.06f+1.44f*pockets*pockets);
        // Two distinct depths make bubble clusters move relative to the
        // fissures as the eye moves. Distant rays see their mean turbidity.
        if(!shadow && px<.03f) {
            const float x=X+.27f*travel.x,z=Z+.27f*travel.y;
            const float a=iceLenses(x*18.f,z*18.f,px*18.f,density);
            const float c=iceLenses((X+.39f*travel.x)*18.f,(Z+.39f*travel.y)*18.f,px*18.f,.74f*density);
            const float b=iceLenses((X+.77f*travel.x)*66.f,(Z+.77f*travel.y)*66.f,px*66.f,density);
            air=(.74f*a+.47f*b+.43f*c)*(1.f-wakeRamp(px*34.f));
            // Repeated freezing over a vent leaves a vertical stack of
            // air pockets. All levels share a site, with a slight drift.
            const float sites=.44f*density;
            const float stack=iceLenses(4.2f*x,4.2f*z,4.2f*px,sites)
                +.78f*iceLenses(4.2f*coreX+.025f,4.2f*coreZ,4.2f*px,sites)
                +.53f*iceLenses(4.2f*(X+.93f*travel.x),4.2f*(Z+.93f*travel.y)-.019f,4.2f*px,sites);
            air+=1.65f*stack*(1.f-wakeRamp(px*34.f));
        }
        air=locked*(air+path*density*(.27f+.39f*pockets));
    }
    const float frostDepth=path*(.04f+(3.1f+9.5f*cloudy)*haze*haze+
        frost*(.16f+4.f*haze)*(.44f+.79f*cloudy));
    const float tau=frostDepth+1.34f*fracture+air*1.11f+chips*.42f+.39f*ice.stress;
    const float slush=ice.slush*(.22f+.37f*strand)*(1.f-rim);
    const float scatter=1.f-(1.f-slush)*(1.f-ice.solid*(1.f-expf(-tau)));
    const float relief=((.002f+.008f*frost)*(1.f-.78f*wet)+.005f*chips+.004f*lip)*locked*ice.solid+.011f*slush;
    const float2 slope=make_float2(
        ((.857f*g.x-.518f*g.y)*midFilter+.55f*(.824f*h.x+.567f*h.y)*fineFilter)*relief,
        ((.518f*g.x+.857f*g.y)*midFilter+.55f*(-.567f*h.x+.824f*h.y)*fineFilter)*relief);
    return {scatter,.026f+locked*(.025f+.22f*frost+.066f*haze)*(1.f-.86f*wet)+.12f*lip+.33f*slush,
            path*ice.solid,rim*ice.solid,slope,0.f};
}

template<bool shadow>
__device__ __forceinline__ IceOptics iceOptics(const IceField& field,const IceSample& ice,
                                              float3 incident,float pixel) {
    if(ice.brash) {
        // Filter the fine white chips to their average coverage before
        // they fall below a pixel. A thin water film above submerged ice
        // should only contribute a fraction of the deep water tint.
        const float x=ice.point.x,z=ice.point.y;
        const float grain=iceNoise(23.f*x-14.f*z,23.f*z+14.f*x);
        const float frost=iceNoise(43.f*x+52.f*z,43.f*z-52.f*x);
        const float clusters=wakeRamp(2.1f*(grain+.42f*frost-.11f));
        const float chips=clusters+(.31f-clusters)*wakeRamp(51.f*pixel);
        const float scatter=ice.slush*(.12f+.66f*chips);
        return {scatter,.076f+.23f*chips,0.f,wakeRamp(ice.slush*2.5f)*.74f,{},0.f};
    }
    if(ice.snowDepth<=0.f)return bareIce<shadow>(field,ice,incident,pixel);
    // Loose grains break up the thin edge. Keep the subpixel mean when
    // filtering and use the same attenuation for radiance and shadow rays.
    const float x=ice.point.x,z=ice.point.y;
    const float px=fmaxf(pixel,1.1920929e-7f*fmaxf(fabsf(x),fabsf(z)));
    float2 a{},b{};
    const float mid=1.f-wakeRamp(12.f*px),fine=1.f-wakeRamp(70.f*px);
    const float ridges=mid*iceNoise(9.f*x-6.f*z,9.f*z+6.f*x,&a);
    const float grains=fine*iceNoise(34.f*x+49.f*z,34.f*z-49.f*x,&b);
    const float breakup=.005f*ridges+.003f*grains+.002f*(ice.frost-.5f);
    const float powder=ice.solid*wakeRamp(ice.snowDepth/.0025f)*
        wakeRamp(.5f+(ice.snowDepth-.0045f+breakup)/(.009f-.002f*mid-.001f*fine));
    IceOptics l{};
    if(powder<1.f)l=bareIce<shadow>(field,ice,incident,pixel);
    l.powder=powder;
    l.scatter+=powder*(1.f-l.scatter);
    l.roughness+=powder*(.805f+.10f*ridges+.07f*grains-l.roughness);
    if(!shadow) {
        const float dx=.036f*mid*(.832f*a.x+.555f*a.y)+.051f*fine*(.57f*b.x-.821f*b.y);
        const float dz=.036f*mid*(.832f*a.y-.555f*a.x)+.051f*fine*(.57f*b.y+.821f*b.x);
        l.slope.x+=powder*(dx-l.slope.x);
        l.slope.y+=powder*(dz-l.slope.y);
    }
    return l;
}
} // namespace zeno_water_device
