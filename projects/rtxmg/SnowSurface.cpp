#include "MegaSurface.h"
#include "MegaSurfaceTopology.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace zeno::mega {
namespace {
// Recover grid cells split on either diagonal by the mesh importer. Keep
// unpaired triangles and UV seams as individual Catmull-Clark faces. Work in
// XZ so a steep grade doesn't bias the choice of diagonal.
std::shared_ptr<MeshSource> terrainCage(const SnowSource& input) {
    auto mesh=std::make_shared<MeshSource>();
    mesh->boundary=2;
    auto& points=mesh->frames.emplace_back(input.positions);
    const auto& triangles=input.triangles;
    if(points.empty() || triangles.empty() ||
       (!input.cornerUVs.empty() && input.cornerUVs.size()!=3*triangles.size()))
        throw std::runtime_error("Invalid smooth terrain mesh or texture coordinates");
    for(const auto& p:points)for(float x:p)
        if(!std::isfinite(x))throw std::runtime_error("Nonfinite terrain vertex");
    auto area=[&](int i,int j,int k) {
        const auto& a=points.at(i);const auto& b=points.at(j);const auto& c=points.at(k);
        return (b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]);
    };
    for(const auto& t:triangles)
        if(!(area(t[0],t[1],t[2])>0))
            throw std::runtime_error("Smooth terrain needs upward-facing heightfield triangles");
    auto uv=[&](size_t i,int k) {
        if(!input.cornerUVs.empty())return input.cornerUVs[3*i+k];
        const auto& v=points[triangles[i][k]];
        return UV{v[0],v[2]};
    };
    auto corner=[&](size_t i,int k) {
        mesh->indices.push_back(triangles[i][k]);
        mesh->uvIndices.push_back(int(mesh->uvs.size()));
        mesh->uvs.push_back(uv(i,k));
    };
    auto join=[&](size_t i) {
        const auto& t=triangles[i];
        const auto& u=triangles[i+1];
        for(int j=0;j<3;++j)for(int k=0;k<3;++k) {
            const int a=t[j],b=t[(j+1)%3],c=t[(j+2)%3],d=u[(k+2)%3];
            if(a!=u[(k+1)%3] || b!=u[k] || area(c,a,d)<=0 || area(d,b,c)<=0)continue;
            if(uv(i,j)!=uv(i+1,(k+1)%3) || uv(i,(j+1)%3)!=uv(i+1,k))continue;
            corner(i,j);corner(i+1,(k+2)%3);corner(i,(j+1)%3);corner(i,(j+2)%3);
            return true;
        }
        return false;
    };
    for(size_t i=0;i<triangles.size();++i) {
        const bool quad=i+1<triangles.size() && join(i);
        if(quad)++i;
        else for(int k=0;k<3;++k)corner(i,k);
        mesh->counts.push_back(quad?4:3);
        mesh->materials.push_back(0);
    }
    return mesh;
}
} // namespace

SourceScene snowReceivers(const SnowSource& input) {
    if(input.terrain()) {
        SourceScene scene;
        scene.instances.push_back({"Terrain",terrainCage(input)});
        return scene;
    }
    // Geometry only. UV and material splits in the input mesh must not split
    // the displaced layer. Weld exact geometric matches, never nearby ledges.
    auto mesh=std::make_shared<MeshSource>();
    auto& points=mesh->frames.emplace_back();
    std::map<Point,int> welded;
    for(const auto& tri:input.triangles) {
        const auto& a=input.positions.at(tri[0]);
        const auto& b=input.positions.at(tri[1]);
        const auto& c=input.positions.at(tri[2]);
        for(auto v:{a,b,c})for(float x:v)
            if(!std::isfinite(x))throw std::runtime_error("Nonfinite snow receiver vertex");
        const float x=(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]);
        const float y=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]);
        const float z=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        if(!(y>.22f*std::sqrt(x*x+y*y+z*z)))continue;
        for(auto v:{a,b,c}) {
            auto [it,added]=welded.emplace(v,int(points.size()));
            if(added) {
                points.push_back(v);
                mesh->uvs.push_back({v[0],v[2]});
                mesh->normals.push_back({});
            }
            auto& n=mesh->normals[it->second];
            n[0]+=x;n[1]+=y;n[2]+=z;
            mesh->indices.push_back(it->second);
        }
        mesh->materials.push_back(0);
        mesh->counts.push_back(3);
    }
    if(points.empty())throw std::runtime_error("Snow needs upward-facing receiver triangles (+Y up)");
    for(auto& n:mesh->normals) {
        const float inv=1.f/std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        for(float& x:n)x*=inv;
    }
    mesh->normalIndices=mesh->uvIndices=mesh->indices;
    SourceScene scene;
    scene.instances.push_back({"Snow",mesh});
    return scene;
}

namespace {
// Recover planar parallelograms along a shared diagonal. Regular grids
// avoid slivers near the collapsed corner of a displaced triangle and
// take half as many patches on stairs, planks and flat terrain.
void joinPlanarPairs(SurfaceTopology& result, const std::vector<Point>& points) {
    using Edge=std::pair<unsigned,unsigned>;
    std::map<Edge,Edge> diagonals;
    for(unsigned i=0;i<result.faces.size();++i) {
        auto& f=result.faces[i];
        unsigned e=0;
        float longest=0;
        for(unsigned j=0;j<3;++j) {
            const auto& a=points[f.vertices[j]];
            const auto& b=points[f.vertices[(j+1)%3]];
            float d=0;
            for(int k=0;k<3;++k)d+=(a[k]-b[k])*(a[k]-b[k]);
            if(d>longest){longest=d;e=j;}
        }
        const auto a=f.vertices[e],b=f.vertices[(e+1)%3],c=f.vertices[(e+2)%3];
        const auto [it,added]=diagonals.emplace(std::minmax(a,b),Edge{i,e});
        if(added)continue;
        const auto [j,k]=it->second;
        auto& other=result.faces[j];
        if(other.vertices[k]!=b)continue;
        const unsigned d=other.vertices[(k+2)%3];
        float error=0;
        for(int axis=0;axis<3;++axis)
            error=std::max(error,std::abs((points[a][axis]-points[c][axis])-
                                          (points[d][axis]-points[b][axis])));
        if(error>std::min(1.e-5f,1.e-5f*std::sqrt(longest)))continue;
        const auto tri=f;
        for(unsigned corner=0;corner<4;++corner) {
            const auto& src=corner<3?tri:other;
            const auto idx=corner<3?(e+1+corner)%3:(k+2)%3;
            f.vertices[corner]=src.vertices[idx];
            f.normal[corner]=src.normal[idx];
            f.uv[corner]=src.uv[idx];
        }
        other.hole=1;
        diagonals.erase(it);
    }
    auto& faces=result.faces;
    faces.erase(std::remove_if(faces.begin(),faces.end(),[](const auto& f){return f.hole;}),faces.end());
}
} // namespace

SurfaceTopology snowTopology(const MeshSource& source) {
    // Unpaired triangles keep a collapsed fourth edge. Both kinds of
    // patch use the same edge stitching and corner ownership as subd.
    auto result=makeLinearTopology(source);
    joinPlanarPairs(result,source.frames.front());
    using Edge=std::pair<unsigned,unsigned>;
    std::map<Edge,Edge> edges;
    std::vector<Edge> owner(result.controlCount,{~0u,0});
    for(unsigned i=0;i<result.faces.size();++i) {
        auto& f=result.faces[i];
        for(unsigned e=0;e<4;++e) {
            auto& o=owner[f.vertices[e]];
            if(o.first==~0u)o={i,e};
            f.cornerFace[e]=o.first;
            f.cornerUV[e]=result.faces[o.first].cornerUV[o.second];
            const unsigned a=f.vertices[e],b=f.vertices[(e+1)%4];
            if(a==b)continue;
            auto [it,inserted]=edges.emplace(std::minmax(a,b),Edge{i,e});
            if(inserted)continue;
            const auto [j,k]=it->second;
            auto& neighbor=result.faces[j];
            if(neighbor.vertices[k]!=b || neighbor.edges[2*k].neighbor>=0)continue;
            f.edges[2*e]={int(j),int(k),0,1,1,0};
            neighbor.edges[2*k]={int(i),int(e),0,1,1,0};
        }
    }
    return result;
}
} // namespace zeno::mega
