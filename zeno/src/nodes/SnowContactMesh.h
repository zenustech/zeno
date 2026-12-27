#pragma once

#include "../../../projects/rtxmg/SnowContact.h"
#include "../../../projects/rtxmg/SnowAccumulation.h"
#include <algorithm>
#include <cmath>

namespace zeno::snow {
constexpr float soleMargin=.04f;

// Slice in the axle direction. A triangle cuts each column in a segment.
// For soles we intersect that segment with vertical lines. For treads use
// rays from the axle, so neither the UV seams nor the rim affect the result.
template<class Vertices,class Triangles>
Profile bakeProfile(const Vertices& vertices,const Triangles& triangles,
                    float width,float length,bool wheel) {
    namespace field=zeno_water_device::accumulation;
    constexpr float tau=6.28318530718f;
    Profile map;
    const float radius=.5f*length;
    const int nx=map.columns=std::clamp(int(ceilf(width*512)),8,1024);
    const int nz=map.rows=std::clamp(int(ceilf((wheel?tau*radius:length)*512)),16,4096);
    map.heights.assign(size_t(nx)*nz,field::MissingHeight);
    for(const auto& v:vertices)
        for(int k=0;k<3;++k)if(!(std::abs(v[k])<=1.e5f))
            throw std::runtime_error("Invalid snow contact mesh position");
    const auto column=[&](float x) {
        return std::clamp(int(ceilf((x/width+.5f)*nx-.5f)),0,nx);
    };
    struct Point {float y,z;};
    for(const auto& tri:triangles) {
        for(int k=0;k<3;++k)if(size_t(tri[k])>=vertices.size())
            throw std::runtime_error("Invalid snow contact mesh index");
        const auto& a=vertices[tri[0]];
        const auto& b=vertices[tri[1]];
        const auto& c=vertices[tri[2]];
        const int first=column(std::min({a[0],b[0],c[0]}));
        const int last=column(std::max({a[0],b[0],c[0]}));
        for(int i=first;i<last;++i) {
            const float x=width*((i+.5f)/nx-.5f);
            Point ends[2];
            int n=0;
            for(int k=0;k<3;++k) {
                const auto& p=vertices[tri[k]];
                const auto& q=vertices[tri[(k+1)%3]];
                if((x<p[0])==(x<q[0]))continue;
                const float t=(x-p[0])/(q[0]-p[0]);
                ends[n++]={p[1]+t*(q[1]-p[1]),p[2]+t*(q[2]-p[2])};
            }
            if(n!=2)continue;
            const auto p=ends[0],q=ends[1];
            const auto write=[&](int j,float h) {
                auto& dst=map.heights[j*nx+i];
                const float value=std::clamp(h*field::RiseUnits,-32767.f,32766.f);
                dst=std::min(dst,short(std::round(value)));
            };
            if(!wheel) {
                if(p.z==q.z)continue;
                const auto row=[&](float z) {
                    return std::clamp(int(ceilf((z/length+.5f)*nz-.5f)),0,nz);
                };
                const int j0=row(std::min(p.z,q.z)),j1=row(std::max(p.z,q.z));
                for(int j=j0;j<j1;++j) {
                    const float z=length*((j+.5f)/nz-.5f);
                    write(j,p.y+(q.y-p.y)*((z-p.z)/(q.z-p.z)));
                }
            } else {
                // Zero angle is the initial contact at -Y. Positive roll
                // about +X brings a local +Z sample into contact next.
                const float u=atan2f(p.z,-p.y);
                const float v=u+std::remainder(atan2f(q.z,-q.y)-u,tau);
                const int j0=int(ceilf(std::min(u,v)*nz/tau-.5f));
                const int j1=int(ceilf(std::max(u,v)*nz/tau-.5f));
                for(int j=j0;j<j1;++j) {
                    const float angle=tau*(j+.5f)/nz;
                    const float denom=-cosf(angle)*(q.z-p.z)-sinf(angle)*(q.y-p.y);
                    if(fabsf(denom)<1.e-12f)continue;
                    const float r=(p.y*q.z-p.z*q.y)/denom;
                    if(r>0.f)write((j+nz)%nz,radius-r);
                }
            }
        }
    }
    if(std::all_of(map.heights.begin(),map.heights.end(),[](short h){return h==field::MissingHeight;}))
        throw std::runtime_error("Snow contact mesh misses the contact area. Check its size and local pivot.");
    {
        // A vertical ray just past the outsole can hit the upper or miss
        // entirely. Both need the same sloping snow wall. Propagate a bound
        // out from the lowest contact points, leaving the lug tips in place.
        // On a wheel only bound the transverse slope at the ends of the
        // lugs. Preserve the rolling profile and never bridge a missing ray.
        const auto step=[](float distance) {
            return std::max(1,int(std::round(2.f*field::RiseUnits*distance)));
        };
        const int sx=step(width/nx),sz=step(length/nz),diag=step(std::hypot(width/nx,length/nz));
        for(int pass=0;pass<2;++pass) {
            const int dir=pass ? -1 : 1;
            for(int k=0;k<nx*nz;++k) {
                const int i=pass?nx*nz-1-k:k;
                const int x=i%nx,y=i/nx;
                int bound=map.heights[i];
                if(wheel && bound==field::MissingHeight)continue;
                if(unsigned(x-dir)<unsigned(nx))bound=std::min(bound,map.heights[i-dir]+sx);
                if(!wheel && unsigned(y-dir)<unsigned(nz)) {
                    const int j=i-dir*nx;
                    bound=std::min(bound,map.heights[j]+sz);
                    if(x>0)bound=std::min(bound,map.heights[j-1]+diag);
                    if(x+1<nx)bound=std::min(bound,map.heights[j+1]+diag);
                }
                map.heights[i]=short(bound);
            }
        }
    }
    return map;
}
} // namespace zeno::snow
