#pragma once
#include "WaterShore.cuh"

namespace zeno::water::shore::riverbank {

// Static, dimensionless responses. Keep these with the solver, not in the
// render banks. Animated discharge need not invalidate the terrain solve.
struct Response {
    uint8_t bank,shoal,lee,drop;
};
static_assert(sizeof(Response)==4);

inline float smooth(float t) {
    t=std::clamp(t,0.f,1.f);
    return t*t*(3.f-2.f*t);
}

// A guide gives the water level, not a volume flux. Estimate a reference
// discharge from the wetted cross sections and solve a local correction
// for the flow diverted by the bed. No frame history or camera dependence.
inline std::vector<Response> currentField(std::vector<float4>& bed,const float4* guide,
                                          unsigned n,float dx,float H) {
    const auto* sections=guide+n;
    const auto* coords=sections+n;
    const float step=sections[n-1].y/(n-1);
    if(!(step>0.f && std::isfinite(step)))throw std::runtime_error("Invalid WaterRiver length");
    const float delta=std::max(1.5f*dx,.15f);
    const unsigned size=n*n;
    std::vector<Response> result(size);
    std::vector<unsigned> wet;
    std::vector<float> area(n),span(n);
    // Bin projected cell area along the channel. Spread each bin onto both
    // adjacent stations, then filter over the bed sampling footprint.
    const auto station=[&](unsigned i){return std::clamp(coords[i].y/step,0.f,float(n-1));};
    for(unsigned z=1;z+1<n;++z)for(unsigned x=1;x+1<n;++x) {
        const unsigned i=z*n+x;
        if(bed[i].x<=0.f)continue;
        wet.push_back(i);
        const float t=station(i);
        const unsigned k=std::min(unsigned(t),n-2);
        for(unsigned j=k;j<=k+1;++j) {
            const float w=1.f-std::abs(float(j)-t);
            area[j]+=w*bed[i].x;span[j]+=w;
        }
    }
    if(wet.empty())return result;
    const auto filter=[&](std::vector<float>& v) {
        const float w=delta/(delta+step);
        for(unsigned i=1;i<n;++i)v[i]+=w*(v[i-1]-v[i]);
        for(unsigned i=n-1;i;--i)v[i-1]+=w*(v[i]-v[i-1]);
    };
    filter(area);filter(span);
    // The median ignores dry ends and isolated deep pools.
    std::vector<float> open;
    for(unsigned j=0;j<n;++j)if(area[j]>0.f)open.push_back(area[j]);
    if(open.empty())return result;
    auto median=open.begin()+open.size()/2;
    std::nth_element(open.begin(),median,open.end());
    const float reference=*median;
    std::vector<float> grade(n),meanDepth(n);
    for(unsigned j=0;j<n;++j) {
        const unsigned l=j?j-1:0,r=std::min(j+1,n-1);
        grade[j]=(sections[l].x-sections[r].x)/((r-l)*step);
        meanDepth[j]=area[j]/std::max(.001f,span[j]);
        // Limit acceleration near dry sections. The submerged guide may
        // have a closed end, and it is not an imposed inlet boundary.
        area[j]=std::clamp(std::sqrt(reference/std::max(.01f*reference,area[j])),.65f,1.85f);
    }
    filter(grade);
    const auto sample=[&](const std::vector<float>& v,float t) {
        t=std::clamp(t,0.f,float(n-1));
        const unsigned k=std::min(unsigned(t),n-2);
        return v[k]+(t-k)*(v[k+1]-v[k]);
    };
    const auto tangent=[&](float t) {
        const unsigned k=std::min(unsigned(t),n-2);
        const auto a=sections[k],b=sections[k+1];
        return make_float2(a.z+(t-k)*(b.z-a.z),a.w+(t-k)*(b.w-a.w));
    };
    for(unsigned i:wet) {
        auto& p=bed[i];
        const float t=station(i);
        const auto d=tangent(t);
        const float fall=std::clamp(sample(grade,t)-.08f,0.f,1.f);
        const float speed=sample(area,t)*(1.f+.55f*fall);
        p.y=d.x*speed;p.z=d.y*speed;
    }

    // Project the depth-weighted flux on wet faces only. A dry face has
    // zero conductance. A short stencil solve leaves the authored large
    // scale current intact, including on a channel with two closed ends.
    struct Row {float l,r,b,t,rhs;};
    std::vector<Row> rows;rows.reserve(wet.size());
    std::vector<float> phi(size),next(size);
    for(unsigned i:wet) {
        const auto p=bed[i];
        auto face=[&](unsigned j) {
            const float h=bed[j].x;
            return h>0.f?2.f*h/(p.x+h):0.f;
        };
        const float l=face(i-1),r=face(i+1),b=face(i-n),t=face(i+n);
        const float inv=1.f/std::max(.001f,l+r+b+t);
        const float div=r*(p.y+bed[i+1].y)-l*(p.y+bed[i-1].y)
                       +t*(p.z+bed[i+n].z)-b*(p.z+bed[i-n].z);
        rows.push_back({l*inv,r*inv,b*inv,t*inv,-.5f*div*inv});
    }
    for(unsigned pass=0;pass<24;++pass) {
        for(size_t j=0;j<wet.size();++j) {
            const auto i=wet[j];const auto a=rows[j];
            next[i]=a.rhs+a.l*phi[i-1]+a.r*phi[i+1]+a.b*phi[i-n]+a.t*phi[i+n];
        }
        phi.swap(next);
    }
    for(unsigned i:wet) {
        const auto value=[&](unsigned j){return bed[j].x>0.f?phi[j]:phi[i];};
        bed[i].y-=.5f*(value(i+1)-value(i-1));
        bed[i].z-=.5f*(value(i+n)-value(i-n));
    }
    // Find emergent islands in the depth field. Open banks and the dry
    // ends of the guide cannot seed paired vortices. Work in arc length
    // and signed transverse distance so the wake follows a bending river.
    std::vector<uint8_t> seen(size);
    std::vector<unsigned> island;
    for(unsigned z=1;z+1<n;++z)for(unsigned x=1;x+1<n;++x) {
        const unsigned i=z*n+x;
        if(seen[i] || bed[i].x>0.f || coords[i].w<=0.f)continue;
        seen[i]=1;island.clear();island.push_back(i);
        float lo=coords[i].z,hi=lo;
        unsigned tip=i;
        bool bank=false;
        for(size_t j=0;j<island.size();++j) {
            const auto k=island[j];
            lo=std::min(lo,coords[k].z);hi=std::max(hi,coords[k].z);
            if(coords[k].y>coords[tip].y)tip=k;
            for(auto q:{k-1,k+1,k-n,k+n}) {
                if(coords[q].w<=0.f || q<n || q>=size-n || q%n==0 || q%n==n-1){bank=true;continue;}
                if(!seen[q] && bed[q].x<=0.f){seen[q]=1;island.push_back(q);}
            }
        }
        if(bank || island.size()<3)continue;
        const float width=hi-lo+dx,center=.5f*(lo+hi),end=coords[tip].y;
        // Limit the search to a local box about the downstream tip.
        const float reach=std::min(3.4f*width,8.f);
        const int pad=int(std::min(float(n),std::ceil((reach+width)/dx)));
        const int cx=int(tip%n),cz=int(tip/n);
        for(int v=std::max(1,cz-pad);v<=std::min(int(n)-2,cz+pad);++v)
        for(int u=std::max(1,cx-pad);u<=std::min(int(n)-2,cx+pad);++u) {
            const unsigned k=v*n+u;
            auto& p=bed[k];
            const float a=(coords[k].y-end)/reach,b=(coords[k].z-center)/width;
            if(p.x<=0.f || a<=0.f || a>=1.f || std::abs(b)>1.25f)continue;
            // Curl of an antisymmetric stream function. The two return
            // currents join behind the rock and restore the outer flow.
            const float envelope=6.75f*a*(1.f-a)*(1.f-a),gauss=std::exp(-5.f*b*b);
            const float closure=6.75f*(1.f-a)*(1.f-3.f*a)*width/reach;
            const auto d=tangent(station(k));
            const float strength=1.62f*sample(area,station(k))*gauss;
            const float along=-strength*envelope*(1.f-10.f*b*b),side=strength*closure*b;
            p.y+=d.x*along-d.y*side;p.z+=d.y*along+d.x*side;
            const float tail=(1.f-a)*(1.f-a)*smooth(4.f*a+.36f)*std::exp(-2.8f*b*b);
            result[k].lee=std::max(result[k].lee,uint8_t(255.f*tail));
        }
    }
    const auto pack=[](float x){return uint8_t(255.f*std::clamp(x,0.f,1.f)+.5f);};
    for(unsigned i:wet) {
        auto& p=bed[i];
        const float t=station(i);
        const float gx=(bed[i+1].x-bed[i-1].x)*(.5f/dx);
        const float gz=(bed[i+n].x-bed[i-n].x)*(.5f/dx);
        const float slope=std::hypot(gx,gz),inv=1.f/std::max(.04f,slope);
        const float nx=gx*inv,nz=gz*inv;
        const auto d=tangent(t);
        const float dot=nx*d.x+nz*d.y;
        const float h=std::max(.06f,H);
        const float lateral=(p.y*nx+p.z*nz)*(1.f-smooth(p.x/(2.6f*h)));
        const float speed=.16f+.84f*smooth(p.x/(2.85f*h));
        p.y=speed*(p.y-lateral*nx);
        p.z=speed*(p.z-lateral*nz);
        const float limit=2.4f/std::max(2.4f,std::hypot(p.y,p.z));
        p.y*=limit;p.z*=limit;
        if(H<=0.f)continue;
        const float impact=std::max(0.f,-dot);
        const float shear=smooth((slope-.065f)*3.f);
        const float shelter=1.f-.98f*smooth((dot-.02f)*1.75f);
        const float source=(.062f+.52f*shear+1.14f*impact)*shelter*smooth((p.x/H+.18f)*3.f)*
                           (1.f-smooth((p.x/H-.35f)/1.48f));
        auto& r=result[i];
        r.bank=pack(.5f*source);
        const float mean=sample(meanDepth,t);
        const float shallows=smooth((1.f-p.x/std::max(.03f,mean)-.12f)*1.7f);
        const float constriction=smooth((sample(area,t)-1.06f)*2.7f);
        const float gradeHere=sample(grade,t);
        // A rough shoal or contraction can launch a standing wave. Trace
        // the plunge pool past the toe of a steep authored drop.
        r.shoal=pack((.85f*shallows+.62f*constriction+.36f*smooth((gradeHere-.075f)*6.f))*
                      (.11f+.89f*shear)*smooth(p.x/(1.7f*H)));
        const float above=std::max(sample(grade,t-.42f/step),.45f*sample(grade,t-.87f/step));
        r.drop=pack(smooth((gradeHere-.16f)*2.f));
        r.lee=std::max(r.lee,pack(smooth((above-gradeHere-.18f)*.83f)));
    }
    if(H<=0.f)return result;
    // Give the time-dependent backtrace room to carry foam into deep
    // water. Extend the source footprint in the flow direction only,
    // never through a dry obstacle. Use two buffers to avoid scan bias.
    std::vector<float> tail(size);
    for(unsigned i:wet) {
        const auto r=result[i];
        tail[i]=std::max({.72f*r.shoal,float(r.lee),.85f*r.drop});
    }
    const float distance=std::clamp(1.45f*dx,.16f,.46f);
    for(int pass=0;pass<7;++pass) {
        for(unsigned i:wet) {
            const auto v=bed[i];
            const float ds=distance/(dx*std::max(1.f,std::hypot(v.y,v.z)));
            const float x=float(i%n)-ds*v.y,z=float(i/n)-ds*v.z;
            float mix=0.f;
            if(x>=0.f && x<n-1 && z>=0.f && z<n-1) {
                const unsigned k=unsigned(z)*n+unsigned(x);
                const float a=x-unsigned(x),b=z-unsigned(z);
                mix=(1.f-b)*((1.f-a)*tail[k]+a*tail[k+1])+b*((1.f-a)*tail[k+n]+a*tail[k+n+1]);
            }
            next[i]=std::max(tail[i],.77f*mix);
        }
        next.swap(tail);
    }
    for(unsigned i:wet) {
        auto& r=result[i];
        r.lee=std::max(r.lee,uint8_t(.29f*tail[i]));
    }
    return result;
}
} // namespace zeno::water::shore::riverbank
