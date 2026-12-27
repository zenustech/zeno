#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace zeno::water::shore {
// Shared by the finite-volume solver and the lake mesh on both hosts.
inline bool swashCell(float depth,float height) {
    return depth>-.8f*height && depth<.75f*height;
}
}

namespace zeno::water::lake {
constexpr float ExcludedDepth=-1.e6f;

// Follow the same four-connected band that can carry run-up above the
// still waterline. Include every cell interpolating one of those samples.
// The cut stays fixed as the film advances and retreats.
template<class Emit>
unsigned cut(const std::vector<float>& depth,unsigned n,float height,Emit emit) {
    const unsigned side=n-1;
    if(side<32 || side>1024 || (side&(side-1)) || depth.size()!=n*n)
        throw std::runtime_error("WaterLake expects a dyadic cell grid");
    std::vector<unsigned char> active(n*n);
    std::vector<unsigned> pending;
    const auto reach=[&](unsigned k) {
        if(!active[k] && depth[k]<=0.f && shore::swashCell(depth[k],height)) {
            active[k]=1;
            pending.push_back(k);
        }
    };
    const auto spread=[&](unsigned k) {
        if(k%n>1)reach(k-1);
        if(k%n<side-1)reach(k+1);
        if(k>=2*n)reach(k-n);
        if(k<(side-1)*n)reach(k+n);
    };
    for(unsigned k=0;k<n*n;++k)if(depth[k]>0.f) {
        active[k]=1;
        spread(k);
    }
    for(size_t i=0;i<pending.size();++i)spread(pending[i]);

    // Even with waves disabled a bank triangle can dip below water
    // between dry samples. Extend one cell under the bank, stopping at
    // holes and other basins. Padding never seeds more run-up.
    for(unsigned k=n;k<n*side;++k)if(depth[k]>0.f && k%n && k%n<side) {
        for(unsigned row=k-n;row<=k+n;row+=n)
            active[row-1]=active[row]=active[row+1]=1;
    }
    std::vector<unsigned short> tile(side*side);
    for(unsigned j=0;j<side;++j)for(unsigned i=0;i<side;++i) {
        const auto k=(side-1-j)*n+i; // Water patch V runs towards -Z.
        if(!(active[k] || active[k+1] || active[k+n] || active[k+n+1]))continue;
        const float lo=std::min({depth[k],depth[k+1],depth[k+n],depth[k+n+1]});
        const float hi=std::max({depth[k],depth[k+1],depth[k+n],depth[k+n+1]});
        tile[j*side+i]=lo!=ExcludedDepth || hi>0.f;
    }
    // Coalesce wet siblings bottom up. A neighbor smaller than a child
    // blocks the merge, keeping all common edges within a 2:1 step.
    for(unsigned h=1;h<side;h*=2) {
        const unsigned w=h*2;
        for(unsigned j=0;j<side;j+=w)for(unsigned i=0;i<side;i+=w) {
            const auto k=j*side+i;
            if(tile[k]!=h || tile[k+h]!=h || tile[k+h*side]!=h || tile[k+h*side+h]!=h)continue;
            const auto fine=[&](unsigned p){return tile[p]!=0 && tile[p]<h;};
            bool split=false;
            for(unsigned a=0;a<w && !split;++a)
                split=(i && fine(k+a*side-1)) || (i+w<side && fine(k+a*side+w)) ||
                      (j && fine(k+a-side)) || (j+w<side && fine(k+a+w*side));
            if(!split)for(unsigned y=0;y<w;++y)std::fill_n(tile.begin()+k+y*side,w,w);
        }
    }
    unsigned count=0;
    for(unsigned j=0;j<side;++j)for(unsigned i=0;i<side;++i) {
        const unsigned w=tile[j*side+i];
        if(!w || (i%w) || (j%w))continue;
        unsigned level=0;
        for(auto m=side;m>w;m>>=1)++level;
        emit(i/w,j/w,level);
        ++count;
    }
    if(!count)throw std::runtime_error("Empty WaterLake basin");
    return count;
}

using Point=std::array<float,3>;
using Face=std::array<unsigned,3>;
struct Basin {
    float x=0,z=0,width=0;
    unsigned size=0;
    std::vector<float> depth;
};

inline float triangleDepth(const std::vector<Point>& vertices,const Face& f,float level,double x,double z) {
    const auto &a=vertices[f[0]],&b=vertices[f[1]],&c=vertices[f[2]];
    const double ux=b[0]-a[0],uz=b[2]-a[2],vx=c[0]-a[0],vz=c[2]-a[2];
    const double det=ux*vz-uz*vx;
    if(det!=0.) {
        const double u=((x-a[0])*vz-(z-a[2])*vx)/det;
        const double v=((z-a[2])*ux-(x-a[0])*uz)/det;
        if(u>=-1.e-7 && v>=-1.e-7 && u+v<=1.0000001)
            return float((level-a[1])+u*(a[1]-b[1])+v*(a[1]-c[1]));
    }
    return std::numeric_limits<float>::infinity();
}

// Height fields use the uppermost triangle in a vertical column.
template<class Visit>
void raster(const Basin& b,const std::vector<Point>& vertices,const std::vector<Face>& faces,
            float level,Visit visit) {
    const unsigned cells=b.size-1;
    const double pitch=double(b.width)/cells;
    const double left=b.x-.5*b.width,back=b.z-.5*b.width;
    const auto index=[&](double q){return int(std::clamp(q,0.,double(cells)));};
    for(const auto& f:faces) {
        const auto &a=vertices[f[0]],&v=vertices[f[1]],&c=vertices[f[2]];
        const int loX=index((std::min({a[0],v[0],c[0]})-left)/pitch);
        const int hiX=index((std::max({a[0],v[0],c[0]})-left)/pitch+1.);
        const int loZ=index((std::min({a[2],v[2],c[2]})-back)/pitch);
        const int hiZ=index((std::max({a[2],v[2],c[2]})-back)/pitch+1.);
        for(int j=loZ;j<=hiZ;++j)for(int i=loX;i<=hiX;++i) {
            const float d=triangleDepth(vertices,f,level,left+i*pitch,back+j*pitch);
            const unsigned k=j*b.size+i;
            visit(k,d,f);
        }
    }
}

// Water can cross a triangle edge iff at least one endpoint lies below
// the waterline. Resolve connectivity on the mesh before sampling depth:
// even a dam narrower than one map cell must separate its two basins.
inline Basin extract(const std::vector<Point>& vertices,const std::vector<Face>& faces,
                     float level,float seedX,float seedZ,unsigned cells,
                     const std::array<float,4>* channel=nullptr,bool ocean=false) {
    if(cells<32 || cells>1024 || (cells&(cells-1)))
        throw std::runtime_error("WaterLake resolution must be a power of two from 32 through 1024");
    if(!std::isfinite(level) || !std::isfinite(seedX) || !std::isfinite(seedZ))
        throw std::runtime_error("WaterLake needs a finite level and seed");
    struct Hash {
        size_t operator()(const Point& v) const {
            std::hash<float> h;
            return h(v[0])^(h(v[1])*0x9e3779b9u)^(h(v[2])*0x85ebca6bu);
        }
    };
    std::vector<unsigned> parent(vertices.size());
    std::iota(parent.begin(),parent.end(),0u);
    // Coincident vertices split by UV seams belong to the same terrain.
    std::unordered_map<Point,unsigned,Hash> weld;
    for(unsigned i=0;i<vertices.size();++i) {
        const auto& v=vertices[i];
        for(float x:v)if(!std::isfinite(x))throw std::runtime_error("Nonfinite WaterLake terrain");
        if(v[1]<level)parent[i]=weld.emplace(v,i).first->second;
    }
    const auto root=[&](unsigned i) {
        while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}
        return i;
    };
    float seedDepth=std::numeric_limits<float>::infinity();
    unsigned seed=~0u;
    for(const auto& f:faces) {
        unsigned wet=~0u;
        for(unsigned i:f) {
            if(i>=vertices.size())throw std::runtime_error("WaterLake terrain vertex out of range");
            if(vertices[i][1]>=level)continue;
            if(wet!=~0u)parent[root(i)]=root(wet);
            wet=i;
        }
        const float d=triangleDepth(vertices,f,level,seedX,seedZ);
        if(d<seedDepth){seedDepth=d;seed=wet;}
    }
    if(seed==~0u || !(seedDepth>0.f))
        throw std::runtime_error("WaterLake seed must lie on terrain below the selected water level");
    seed=root(seed);
    const auto selected=[&](unsigned i) {return vertices[i][1]<level && root(i)==seed;};
    float x0=seedX,x1=x0,z0=seedZ,z1=z0;
    const auto extend=[&](float x,float z) {
        x0=std::min(x0,x);x1=std::max(x1,x);z0=std::min(z0,z);z1=std::max(z1,z);
    };
    for(const auto& f:faces)for(unsigned i:f)if(selected(i)) {
        const auto& a=vertices[i];extend(a[0],a[2]);
        for(unsigned j:f)if(vertices[j][1]>=level) {
            const auto& b=vertices[j];
            const float t=(level-a[1])/(b[1]-a[1]);
            extend(a[0]+t*(b[0]-a[0]),a[2]+t*(b[2]-a[2]));
        }
    }
    Basin b;
    if(channel) {
        extend((*channel)[0],(*channel)[1]);
        extend((*channel)[2],(*channel)[3]);
    }
    b.x=.5f*(x0+x1);b.z=.5f*(z0+z1);b.size=cells+1;
    b.width=std::max(1.f,std::max(x1-x0,z1-z0)*cells/(cells-8));
    // Keep the entire outlet inside the unfaded part of the coastal map.
    if(ocean)b.width*=1.16f;
    if(!(b.width<=100000.f))throw std::runtime_error("WaterLake exceeds the shoreline map range");
    b.depth.assign(b.size*b.size,std::numeric_limits<float>::infinity());
    std::vector<bool> inside(b.depth.size());
    raster(b,vertices,faces,level,[&](unsigned k,float d,const Face& f) {
        if(d<b.depth[k]) {
            b.depth[k]=d;
            inside[k]=d>0.f && (selected(f[0]) || selected(f[1]) || selected(f[2]));
        }
    });
    unsigned wet=0;
    for(unsigned k=0;k<b.depth.size();++k)if(inside[k]) {
        ++wet;
        if(ocean)continue;
        if(k%b.size==0 || k%b.size==cells || k<b.size || k>=cells*b.size ||
           !std::isfinite(b.depth[k-1]) || !std::isfinite(b.depth[k+1]) ||
           !std::isfinite(b.depth[k-b.size]) || !std::isfinite(b.depth[k+b.size]))
            throw std::runtime_error("WaterLake reaches an open edge of the terrain. Lower the level or extend the terrain");
    }
    if(!wet)throw std::runtime_error("WaterLake basin is too narrow. Increase resolution");
    for(unsigned k=0;k<b.depth.size();++k) {
        auto& d=b.depth[k];
        if(ocean && !std::isfinite(d))d=100.f;
        else if(!std::isfinite(d) || (d>0.f && !inside[k]))d=ExcludedDepth;
    }
    return b;
}

// The graph and renderer run in separate processes. Publish a small,
// immutable depth map once; frame descriptors only carry its path.
inline std::string publish(const Basin& b,const std::vector<std::array<float,4>>& river={}) {
    namespace fs=std::filesystem;
    uint64_t key=14695981039346656037ULL;
    const auto bytes=b.depth.size()*sizeof(float);
    const auto data=reinterpret_cast<const char*>(b.depth.data());
    for(size_t i=0;i<bytes;++i)key=(key^static_cast<unsigned char>(data[i]))*1099511628211ULL;
    const size_t extra=river.size()*sizeof(river[0]);
    const auto channels=reinterpret_cast<const char*>(river.data());
    for(size_t i=0;i<extra;++i)key=(key^static_cast<unsigned char>(channels[i]))*1099511628211ULL;
    const auto folder=fs::temp_directory_path()/"zeno-water";
    fs::create_directories(folder);
    const auto path=folder/(extra?"river-"+std::to_string(key)+".bin":"lake-"+std::to_string(key)+".pfm");
    const auto header=(extra?"ZRiver1\n":"Pf\n")+std::to_string(b.size)+" "+std::to_string(b.size)+"\n-1.0\n";
    if(!fs::exists(path) || fs::file_size(path)!=header.size()+bytes+extra) {
        auto tmp=path;tmp+="."+std::to_string(std::random_device{}())+".tmp";
        std::ofstream f(tmp,std::ios::binary);
        f<<header;f.write(data,bytes);
        if(extra)f.write(channels,extra);
        f.close();
        std::error_code ec;
        if(f)fs::rename(tmp,path,ec);
        if(!f || ec) {
            fs::remove(tmp);
            if(!fs::exists(path) || fs::file_size(path)!=header.size()+bytes+extra)
                throw std::runtime_error("Could not cache water bathymetry");
        }
    }
    return path.u8string();
}
} // namespace zeno::water::lake
