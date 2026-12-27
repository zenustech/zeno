#pragma once
#include "WaterLake.h"

namespace zeno::water::river {
using lake::Point;
using Four=std::array<float,4>;
enum class Outlet { None, Lake, Ocean };
struct Station {
    Point center;
    float width;
    std::array<float,2> across; // Signed half-width, for an authored bank pair.
};
struct Guide {
    lake::Basin bed;
    float level=0,relief=0;
    unsigned blocks=1;
    std::vector<Four> channels;
};

inline Guide bake(const std::vector<Station>& path,bool paired,unsigned cells,
                  const std::vector<Point>& terrain,const std::vector<lake::Face>& faces,
                  Outlet outlet=Outlet::None) {
    if(cells<32 || cells>1024 || (cells&(cells-1)))
        throw std::runtime_error("WaterRiver resolution must be a power of two from 32 through 1024");
    if(path.size()<2)throw std::runtime_error("WaterRiver requires at least two cross sections");
    std::vector<float> arc(path.size());
    for(size_t i=0;i<path.size();++i) {
        const auto& a=path[i];
        for(float q:a.center)if(!std::isfinite(q))throw std::runtime_error("Nonfinite WaterRiver guide");
        if(!(a.width>0.f && a.width<=100000.f))throw std::runtime_error("Invalid WaterRiver width");
        if(!i)continue;
        const auto& b=path[i-1];
        arc[i]=arc[i-1]+std::hypot(a.center[0]-b.center[0],a.center[2]-b.center[2]);
        if(!(arc[i]>arc[i-1]+1.e-5f))throw std::runtime_error("WaterRiver needs distinct consecutive XZ locations");
    }
    const float length=arc.back();
    if(!std::isfinite(length) || length>1.e6f)throw std::runtime_error("WaterRiver guide is too long");
    Guide g;
    auto& b=g.bed;
    const unsigned n=b.size=cells+1;
    auto& atlas=g.channels;
    // Two rows of section metadata and a world-space lookup for queries,
    // precipitation, shore forcing and flow. Never search a curve per ray.
    atlas.resize(2*n+n*n);
    float minX=INFINITY,minZ=INFINITY,minY=INFINITY,maxX=-INFINITY,maxZ=-INFINITY,maxY=-INFINITY;
    float meanWidth=0.f,minWidth=INFINITY;
    size_t seg=0;
    for(unsigned i=0;i<n;++i) {
        const float s=length*(float(i)/cells);
        while(seg+2<path.size() && s>arc[seg+1])++seg;
        const auto& a=path[seg];const auto& c=path[seg+1];
        const float span=arc[seg+1]-arc[seg],u=(s-arc[seg])/span;
        auto mix=[&](float x,float y){return x+(y-x)*u;};
        // Hermite tangents in metres of arc length keep unevenly spaced
        // points smooth. Interpolate elevation linearly to avoid overshoot.
        auto coordinate=[&](int axis,float& tangent) {
            const size_t before=seg?seg-1:0,after=std::min(path.size()-1,seg+2);
            const float l=a.center[axis],r=c.center[axis],d=r-l;
            const float v=(r-path[before].center[axis])*span/(arc[seg+1]-arc[before]);
            const float w=(path[after].center[axis]-l)*span/(arc[after]-arc[seg]);
            const float f=3*d-2*v-w,h=v+w-2*d;
            tangent=v+u*(2*f+3*u*h);
            return l+u*(v+u*(f+u*h));
        };
        float tx,tz;
        const float x=coordinate(0,tx),z=coordinate(2,tz),y=mix(a.center[1],c.center[1]);
        const float norm=std::hypot(tx,tz);
        if(!(norm>1.e-6f))throw std::runtime_error("WaterRiver reverses at a guide point");
        tx/=norm;tz/=norm;
        const float radius=.5f*mix(a.width,c.width);
        float dx=paired?mix(a.across[0],c.across[0]):-tz*radius;
        float dz=paired?mix(a.across[1],c.across[1]): tx*radius;
        if(tx*dz-tz*dx<0.f){dx=-dx;dz=-dz;}
        const auto bank=atlas[i]=Four{x-dx,z-dz,x+dx,z+dz};
        atlas[n+i]={y,s,tx,tz};
        const float width=2.f*std::hypot(dx,dz);
        meanWidth+=width/n;minWidth=std::min(minWidth,width);
        minX=std::min({minX,bank[0],bank[2]});maxX=std::max({maxX,bank[0],bank[2]});
        minZ=std::min({minZ,bank[1],bank[3]});maxZ=std::max({maxZ,bank[1],bank[3]});
        minY=std::min(minY,y);maxY=std::max(maxY,y);
        if(!i)continue;
        // Both banks must advance on both end cross sections. Otherwise
        // a ruled quad can invert even before FFT displacement is applied.
        const auto& last=atlas[i-1];
        for(unsigned k:{0u,2u})for(const auto* edge:{&last,&bank}) {
            const float ex=(*edge)[2]-(*edge)[0],ez=(*edge)[3]-(*edge)[1];
            if(!((bank[k]-last[k])*ez-(bank[k+1]-last[k+1])*ex>0.f))
                throw std::runtime_error("WaterRiver bank folds at a bend. Reduce width or smooth the guide");
        }
    }
    g.level=.5f*minY+.5f*maxY;g.relief=.5f*maxY-.5f*minY;
    b.x=.5f*(minX+maxX);b.z=.5f*(minZ+maxZ);
    b.width=std::max(1.f,std::max(maxX-minX,maxZ-minZ)*cells/(cells-8));
    if(outlet!=Outlet::None) {
        // The last cross section sets both the receiving level and a wet
        // seed in the connected basin. Rasterize once in a common XZ frame.
        const auto end=path.back().center;
        g.level=end[1];
        g.relief=std::max(maxY-g.level,g.level-minY);
        const Four bounds{minX,minZ,maxX,maxZ};
        b=lake::extract(terrain,faces,g.level,end[0],end[2],cells,&bounds,outlet==Outlet::Ocean);
    }
    if(!(b.width<=100000.f && g.relief<=100000.f && std::isfinite(b.x) && std::isfinite(b.z)))
        throw std::runtime_error("WaterRiver guide exceeds the supported water extent");
    const float step=b.width/cells,x0=b.x-.5f*b.width,z0=b.z-.5f*b.width;
    if(!(minWidth>=3.f*step))throw std::runtime_error("WaterRiver width spans fewer than three cells. Increase resolution");
    while(g.blocks<cells && length>1.5f*g.blocks*meanWidth)g.blocks*=2;
    if(outlet==Outlet::None) {
        b.depth.assign(n*n,std::numeric_limits<float>::infinity());
        for(const auto& p:terrain)for(float q:p)
            if(!std::isfinite(q))throw std::runtime_error("Nonfinite WaterRiver terrain");
        for(const auto& f:faces)for(unsigned v:f)if(v>=terrain.size())
            throw std::runtime_error("WaterRiver terrain index is out of range");
        lake::raster(b,terrain,faces,g.level,[&](unsigned k,float d,const lake::Face&){b.depth[k]=std::min(b.depth[k],d);});
    }
    for(unsigned i=0;i<n;++i)atlas[n+i][0]-=g.level;

    // Rasterize the channel and a small extension beyond each bank. The
    // extension gives the height interpolation and normal stencil support.
    std::vector<float> distance(n*n,INFINITY);
    std::vector<int> owner(n*n,-1);
    auto index=[&](float v){return int(std::clamp(v/step,0.f,float(cells)));};
    for(unsigned i=0;i<cells;++i) {
        const auto& a=atlas[i];const auto& c=atlas[i+1];
        const auto& l=atlas[n+i];const auto& r=atlas[n+i+1];
        const int left=index(std::min({a[0],a[2],c[0],c[2]})-x0-4*step);
        const int right=index(std::max({a[0],a[2],c[0],c[2]})-x0+5*step);
        const int back=index(std::min({a[1],a[3],c[1],c[3]})-z0-4*step);
        const int front=index(std::max({a[1],a[3],c[1],c[3]})-z0+5*step);
        for(int iz=back;iz<=front;++iz)for(int ix=left;ix<=right;++ix) {
            const unsigned k=iz*n+ix;
            const float x=x0+step*ix,z=z0+step*iz;
            auto along=[&](const Four& v) {
                const float dx=v[2]-v[0],dz=v[3]-v[1];
                return ((x-v[0])*dz-(z-v[1])*dx)/std::hypot(dx,dz);
            };
            const float begin=along(a),end=along(c);
            if((i && begin<0.f) || (i+1<cells && end>0.f) || begin<=end)continue;
            const float t=std::clamp(begin/(begin-end),0.f,1.f);
            const auto mix=[&](float u,float v){return u+t*(v-u);};
            const float ax=mix(a[0],c[0]),az=mix(a[1],c[1]);
            const float dx=mix(a[2],c[2])-ax,dz=mix(a[3],c[3])-az,w=std::hypot(dx,dz);
            const float cross=((x-ax)*dx+(z-az)*dz)/w-.5f*w;
            const float alongEnd=std::max(-begin,end);
            const float outside=std::max(std::abs(cross)-.5f*w,alongEnd);
            if(outside>3.5f*step)continue;
            if(outside<0 && distance[k]<0 && std::abs(int(i)-owner[k])>1)
                throw std::runtime_error("WaterRiver guide intersects itself");
            if(outside>=distance[k])continue;
            distance[k]=outside;owner[k]=int(i);
            const float edge=.5f*w-std::abs(cross);
            atlas[2*n+k]={mix(l[0],r[0]),mix(l[1],r[1]),cross,edge};
            if(alongEnd>0.f)atlas[2*n+k][3]=-alongEnd;
        }
    }
    if(outlet!=Outlet::None) {
        // Keep the receiving depth intact for incoming waves and run-up.
        // The renderer reconstructs channel depth and the merged wet cut
        // from this map and the station coordinates, even on a cold seek.
        for(unsigned k=0;k<n*n;++k)if(owner[k]<0)atlas[2*n+k][3]=lake::ExcludedDepth;
        return g;
    }
    for(unsigned k=0;k<n*n;++k) {
        auto& q=atlas[2*n+k];
        if(owner[k]<0) {b.depth[k]=lake::ExcludedDepth;continue;}
        b.depth[k]=std::min(b.depth[k]+q[0],q[3]);
    }
    return g;
}
} // namespace zeno::water::river
