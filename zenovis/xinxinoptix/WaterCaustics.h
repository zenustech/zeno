#pragma once

// Sunlight crossing a structured water surface. All distances are in the
// rest frame of the water, including the footprint and the receiver depth.
namespace waterCaustics {
using namespace zeno_water_device;

__device__ __forceinline__ float ramp(float x) {
    x=fminf(1.f,fmaxf(0.f,x));
    return x*x*(3.f-2.f*x);
}

struct Probe {
    float3 surface;
    float2 miss;
};

// Return the footprint on a horizontal receiver plane, relative to where
// a flat interface would send this ray. Work near the entry point to avoid
// subtracting nearly equal world positions in the finite differences.
__device__ __forceinline__ Probe project(float2 offset,float3 wave,float3 normal,
                                        float3 light,float eta,float depth,float2 flat) {
    const float c=dot(light,normal);
    const float k=sqrtf(fmaxf(0.f,1.f-eta*eta*(1.f-c*c)))-eta*c;
    const float3 towardSurface=eta*light+k*normal;
    const float t=(depth+wave.y)/fmaxf(.02f,towardSurface.y);
    const float3 p=make_float3(offset.x+wave.x,wave.y,offset.y+wave.z);
    return {p,make_float2(p.x+depth*flat.x-t*towardSurface.x,p.z+depth*flat.y-t*towardSurface.z)};
}

// Ratio of incident projected area to refracted footprint. Parameter-space
// area alone gives false caustics on a perfectly flat, horizontally
// compressed grid. Normalize the incident area by the flat sun cosine.
__device__ __forceinline__ float concentration(const Probe& left,const Probe& right,
                                               const Probe& back,const Probe& front,float3 light) {
    const float source=dot(cross(front.surface-back.surface,right.surface-left.surface),light);
    const auto x=right.miss-left.miss,z=front.miss-back.miss;
    const float target=fabsf(x.x*z.y-x.y*z.x)*light.y;
    if(!(source>1.e-14f))return 1.f;
    return fminf(5.f,fmaxf(.12f,source/fmaxf(.16f*source,target)));
}

template<class Field>
__device__ __forceinline__ float focus(const Field& field,float2 receiver,float3 light,
                                       float eta,float depth,float limit,float radius) {
    const float b=eta*rsqrtf(fmaxf(.0004f,1.f-eta*eta*(1.f-light.y*light.y)));
    const float2 flat=make_float2(light.x*b,light.z*b);
    // Limit magnification at depth, but preserve the travel of the pattern
    // with the actual receiver height, even below the last focusing plane.
    const float2 center=receiver+depth*flat;
    const float optical=fminf(limit,depth);
    const float coverage=field.coverage(center,radius);
    if(coverage<=0.f)return 1.f;
    float2 offset=make_float2(0.f);
    Probe probes[4];
    #pragma unroll 1
    for(int i=0;i<7;++i) {
        float2 delta=offset;
        if(i>=3) {
            const float side=(i&1)?-radius:radius;
            if(i<5)delta.x+=side;else delta.y+=side;
        }
        float3 displacement,normal;
        field(center+delta,displacement,normal);
        const Probe p=project(delta,displacement,normal,light,eta,optical,flat);
        if(i<3)offset=offset-p.miss;
        else probes[i-3]=p;
    }
    const float c=concentration(probes[0],probes[1],probes[2],probes[3],light);
    // Strong breakers can fold the mapping. Suppress false pinpoints when
    // the four probes land far from the intended receiver after inversion.
    const auto error=(probes[0].miss+probes[1].miss+probes[2].miss+probes[3].miss)*.25f;
    const float residual=dot(error,error)/(radius*radius);
    const float weight=fminf(coverage,field.coverage(center+offset,radius));
    return 1.f+(c-1.f)*weight*(1.f-ramp((residual-1.f)/8.f));
}

// Bilinear FFT reads suffice here: the optical footprint deliberately
// excludes short, unresolved waves. Keep height, slope and chop in phase.
struct WaveField {
    const Surface& s;
    float variance;
    __device__ __forceinline__ float coverage(float2 q,float radius) const {
        if(isOcean(s))return 1.f;
        // A stencil straddling the pinned rim measures the artificial
        // boundary taper as a lens. Fade out before reaching that rim.
        const float hw=.5f*s.size[0],hh=.5f*s.size[1];
        const float x=fabsf(q.x-s.center[0]),z=fabsf(q.y-s.center[2]);
        const float dist=s.ellipse ? (1.f-sqrtf(x*x/(hw*hw)+z*z/(hh*hh)))*fminf(hw,hh)
                                   : fminf(hw-x,hh-z);
        return ramp((dist-s.boundaryWidth-radius)/(2.f*radius));
    }
    __device__ __forceinline__ void operator()(float2 q,float3& displacement,float3& normal) const {
        Sample wave{};
        Horizontal d{};
        const unsigned size=s.resolution,count=size*size,mask=size-1;
        const bool chop=s.choppiness>0.f;
        float u=(q.x-s.center[0])/s.period,v=(q.y-s.center[2])/s.period;
        const unsigned bands=s.field && s.amplitude>0.f?s.cascades:0;
        #pragma unroll 1
        for(unsigned band=0;band<bands;++band) {
            const float gain=1.f/(1.f+variance*s.slopeMoments[band].y);
            const float x=(u-floorf(u))*size,z=(v-floorf(v))*size;
            u=(u-floorf(u))*CascadeRatio;v=(v-floorf(v))*CascadeRatio;
            if(gain<.002f)continue;
            const unsigned ix=unsigned(x),iz=unsigned(z);
            const float fx=x-ix,fz=z-iz;
            const auto* grid=s.field+band*count;
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                const unsigned at=((iz+(j>>1))&mask)*size+((ix+(j&1))&mask);
                const float w=gain*((j&1)?fx:1.f-fx)*((j&2)?fz:1.f-fz);
                const float4 h=grid[at];
                wave.height+=w*h.x;
#ifndef ZENO_WATER_HEIGHT_ONLY
                if(chop) {
                    const auto a=grid[at+count*s.cascades];
                    const float cw=w*s.choppiness;
                    d.x+=cw*h.y;d.z+=cw*h.z;d.xz+=cw*h.w;
                    d.xx+=cw*a.z;d.zz+=cw*a.w;
                    wave.dx+=w*a.x;wave.dz+=w*a.y;
                } else
#endif
                { wave.dx+=w*h.y;wave.dz+=w*h.z; }
            }
        }
        d.zx=d.xz;
        const auto rain=sampleRain(s,q.x,q.y,variance);
        wave.height+=rain.height;wave.dx+=rain.dx;wave.dz+=rain.dz;
        applyBoundary(s,q.x,q.y,wave,chop?&d:nullptr);
        if(hasShore(s) || s.wakeCount || s.flow.cells || s.ice.amount>0.f)
            addInteraction(s,q.x,q.y,wave,&d);
        if(chop)d.slopes(wave.dx,wave.dz);
        displacement=make_float3(d.x,wave.height,d.z);
        normal=normalize(make_float3(-wave.dx,1.f,-wave.dz));
    }
};

// Two unsigned 16-bit values per word, with headroom for overlapping beams.
// Keep the four layers together to share spatial filtering at every depth.
__device__ __forceinline__ float4 unpack(uint2 v) {
    return make_float4(float(v.x&65535u),float(v.x>>16),float(v.y&65535u),float(v.y>>16))*(1.f/8192.f);
}
__device__ __forceinline__ float4 lookup(const CausticMap& map,float2 uv,unsigned lod) {
    unsigned size=CausticSize;
    const uint2* data=map.texels;
    for(unsigned i=0;i<lod;++i){data+=size*size;size>>=1;}
    const float x=uv.x*size-.5f,y=uv.y*size-.5f;
    const unsigned ix=unsigned(x),iy=unsigned(y);
    const float a=x-ix,b=y-iy;
    data+=iy*size+ix;
    return (unpack(data[0])*(1.f-a)+unpack(data[1])*a)*(1.f-b)+
           (unpack(data[size])*(1.f-a)+unpack(data[size+1])*a)*b;
}
__device__ __forceinline__ float layerValue(float4 v,float4 d,float z) {
    if(z<d.x)return 1.f+(v.x-1.f)*(z/d.x);
    if(z<d.y)return v.x+(v.y-v.x)*((z-d.x)/(d.y-d.x));
    if(z<d.z)return v.y+(v.z-v.y)*((z-d.y)/(d.z-d.y));
    return v.z+(v.w-v.z)*fminf(1.f,(z-d.z)/(d.w-d.z));
}
__device__ __forceinline__ float sampleMap(const CausticMap& map,const WaveField& field,
                                          float2 receiver,float3 light,float eta,float depth,
                                          float radius,float spacing,float& blend) {
    blend=0.f;
    // Spatially varying IORs and other sun directions need their own rays.
    if(!map.texels || fabsf(map.ior*eta-1.f)>.001f || dot(light,map.sun)<.999f)return 1.f;
    const float b=eta*rsqrtf(fmaxf(.0004f,1.f-eta*eta*(1.f-light.y*light.y)));
    const float2 q=receiver+make_float2(light.x,light.z)*(depth*b);
    const float2 uv=(q-map.origin)*(1.f/(CausticSize*map.pitch));
    const float edge=.5f-fmaxf(fabsf(uv.x-.5f),fabsf(uv.y-.5f));
    // Do not read the splat border, even at the coarsest mip.
    if(!(edge>.0625f))return 1.f;
    blend=ramp((edge-.0625f)*16.f);
    const float level=fminf(float(CausticLevels-1),log2f(fmaxf(1.f,radius/spacing)));
    const unsigned lod=unsigned(level);
    float4 v=lookup(map,uv,lod);
    if(level>lod && lod+1<CausticLevels)
        v=v+(lookup(map,uv,lod+1)-v)*(level-lod);
    return 1.f+field.coverage(q,radius)*(layerValue(v,map.depths,depth)-1.f);
}

// Snell angular magnification at a horizontal receiving plane. Combine
// independent cone, light disk and microfacet slope widths in quadrature.
__device__ __forceinline__ float filterRadius(float depth,float ci,float eta,float disk,
                                             float roughness,float cone,float spacing) {
    const float ct=sqrtf(fmaxf(.0004f,1.f-eta*eta*(1.f-ci*ci)));
    const float solar=eta*disk;
    const float material=(ct-eta*ci)*roughness*roughness;
    const float travel=depth/ct;
    return fmaxf(spacing,sqrtf(cone*cone+travel*travel*(solar*solar+material*material)));
}

// Retain linear gain at ordinary exposure. Ease extreme artist-driven
// contrast into positive transmission and a finite highlight shoulder.
__device__ __forceinline__ float limitGain(float gain) {
    if(gain<.25f)return .25f/(1.f+4.f*(.25f-gain));
    if(gain>4.f)return 8.f-16.f/gain;
    return gain;
}

#ifdef ZENO_WATER_CAUSTICS
__device__ __forceinline__ float sunlight(const WaterOptics& opts,const MatInput& attrs,
                                          const ShadowPRD& shadow,float ior,float roughness) {
    float3 key=opts.sun;
    float strength=opts.strength;
    if(dot(key,key)==0.f) {
        const auto sun=params.waveLight;
        if(sun.w<=0.f)return 1.f;
        key=make_float3(sun.x,sun.y,sun.z);
        strength*=sun.w;
        if(params.lightSelection.pmf(LightSelection::Group::Distant)==0.f) {
            const auto& r=params.sky_onitator;
            key=optix_impl::optixTransformVector(r[0],r[1],r[2],key);
        }
    }
    const auto dir=shadow.waterLeg?shadow.airDirection:optixGetWorldRayDirection();
    if(dot(dir,key)<opts.cosAngle || ior<=1.f || roughness>=.5f)return 1.f;
    const auto* s=waterGeometry::surface();
    if(!s)return 1.f;
    if((s->amplitude==0.f || !s->field) && !s->rain.density && !hasShore(*s) && !s->wakeCount && !s->flow.cells)return 1.f;
    auto from=::transformPoint(optixGetWorldRayOrigin(),attrs.worldToObject);
    auto light=::transformVector(dir,attrs.worldToObject);
    if(s->transformed) {
        from=zeno_water_device::transformPoint(s->geometryToObject,from);
        light=zeno_water_device::transformVector(s->geometryToObject,light);
    }
    const float scale=length(light);
    if(!(scale>0.f))return 1.f;
    light=light/scale;
    const float depth=s->center[1]-from.y;
    if(!(light.y>.02f && depth>.001f && depth<opts.fadeDepth))return 1.f;
    const float footprint=scale*shadow.textureConeWidth;
    const float radius=filterRadius(depth,light.y,1.f/ior,shadow.sunRadius,roughness,footprint,opts.spacing);
    const float visibility=ramp((opts.fadeDepth-depth)/(.45f*opts.fadeDepth))*
        ramp(depth/radius)*ramp((light.y-.02f)*6.f)*(1.f-ramp(roughness*2.f))*
        (1.f-ramp(attrs.waterFoam+attrs.waterBubbles));
    if(visibility<=0.f)return 1.f;
    const WaveField field{*s,radius*radius*.125f};
    const auto receiver=make_float2(from.x,from.z);
    auto id=optixGetClusterId();
    const auto& map=waterGeometry::object(id)->caustics;
    float blend;
    float c=sampleMap(map,field,receiver,light,1.f/ior,depth,radius,opts.spacing,blend);
    if(blend<1.f) {
        const float direct=focus(field,receiver,light,1.f/ior,depth,opts.focusDepth,radius);
        c=direct+(c-direct)*blend;
    }
    return limitGain(1.f+strength*visibility*(c-1.f));
}
#endif
} // namespace waterCaustics
