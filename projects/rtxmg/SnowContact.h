#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace zeno::snow {

// Bottom centres at each end, width, length, yaw, pitch, pressure, shape,
// one-based profile index (zero for analytic stamps), signed initial roll.
using Sweep = std::array<float,14>;

// Refresh only the resting footprint, never the entire approach. Retain
// the original tangent and evaluate the tread at the end of the roll.
inline Sweep heldEndpoint(Sweep s) {
    if(s[11]==2 && s[12]) {
        const float yaw=s[8]*.01745329252f;
        s[13]+=((s[3]-s[0])*sinf(yaw)+(s[5]-s[2])*cosf(yaw))/(.5f*s[7]);
    }
    std::copy_n(s.begin()+3,3,s.begin());
    return s;
}

// Store only the path in the animation cache. Resolve the motion of a tilted
// sole before either the GPU carves the field or falling snow tests a landing.
// The previous endpoint supplies the initial angles of a connected step.
inline void appendSweep(std::vector<Sweep>& out,const Sweep& s) {
    if(!s[12] || s[11]!=0.f || out.empty() || out.back()[12]!=s[12] ||
       !std::equal(s.begin(),s.begin()+3,out.back().begin()+3)) {
        out.push_back(s);
        return;
    }
    const auto a=out.back();
    const float distance=std::hypot(s[3]-s[0],s[5]-s[2]);
    const float turn=std::remainder(s[8]-a[8],360.f);
    const int count=int(std::clamp(ceilf(distance/.004f),1.f,16.f));
    for(int j=1;j<=count;++j) {
        const float t=float(j)/count;
        auto stamp=s;
        for(int k=0;k<3;++k) {
            if(j<count)stamp[k+3]=s[k]+t*(s[k+3]-s[k]);
            // Keep continuous coverage even on long slides.
            stamp[k]=distance>.004f*count?s[k]+(float(j-1)/count)*(s[k+3]-s[k]):stamp[k+3];
        }
        if(j<count) {
            stamp[8]=a[8]+t*turn;
            stamp[9]=a[9]+t*(s[9]-a[9]);
            stamp[10]=a[10]+t*(s[10]-a[10]);
        }
        if(out.back()!=stamp)out.push_back(stamp);
    }
}

// Immutable local relief. A wheel wraps in the row direction. Keep the
// samples in a binary user-data string, outside the per-span JSON.
struct Profile {
    int columns=0, rows=0;
    std::vector<short> heights;
    bool operator==(const Profile& other) const {
        return columns==other.columns && rows==other.rows && heights==other.heights;
    }
    std::string encode() const {
        const int dims[]={columns,rows};
        std::string bytes(reinterpret_cast<const char*>(dims),sizeof(dims));
        // A tread bar often spans an entire row. Keep the raw representation
        // if run lengths would enlarge a more irregular mesh.
        const size_t raw=heights.size()*sizeof(short);
        for(size_t i=0;i<heights.size();) {
            const short height=heights[i];
            size_t end=i+1;
            while(end<heights.size() && end-i<32767 && heights[end]==height)++end;
            const short run[]={short(end-i),height};
            bytes.append(reinterpret_cast<const char*>(run),sizeof(run));
            if(bytes.size()>=sizeof(dims)+raw) {
                bytes.resize(sizeof(dims));
                bytes.append(reinterpret_cast<const char*>(heights.data()),raw);
                break;
            }
            i=end;
        }
        return bytes;
    }
    static Profile decode(const std::string& bytes) {
        int dims[2];
        if(bytes.size()<sizeof(dims))throw std::runtime_error("Missing snow contact dimensions");
        std::memcpy(dims,bytes.data(),sizeof(dims));
        if(dims[0]<2 || dims[0]>1024 || dims[1]<2 || dims[1]>4096)
            throw std::runtime_error("Invalid snow contact profile");
        Profile p;
        p.columns=dims[0];p.rows=dims[1];
        p.heights.resize(size_t(p.columns)*p.rows);
        const size_t size=bytes.size()-sizeof(dims);
        if(size==p.heights.size()*sizeof(short)) {
            std::memcpy(p.heights.data(),bytes.data()+sizeof(dims),size);
            return p;
        }
        size_t n=0;
        short run[2];
        for(size_t i=sizeof(dims);i+sizeof(run)<=bytes.size();i+=sizeof(run)) {
            std::memcpy(run,bytes.data()+i,sizeof(run));
            if(run[0]<=0 || n+run[0]>p.heights.size())throw std::runtime_error("Invalid snow profile run");
            std::fill_n(p.heights.data()+n,run[0],run[1]);
            n+=run[0];
        }
        if(size%sizeof(run) || n!=p.heights.size())throw std::runtime_error("Incomplete snow profile");
        return p;
    }
};

} // namespace zeno::snow
