#pragma once
#include "WaterSettings.h"
#include "MegaSceneSource.h"
#include "MegaSequence.h"
#include <charconv>
#include <fstream>
#include <limits>
#include <string_view>

namespace zeno::water {
// Sample the animated asset's control cage on the graph side. Only the
// small upper envelope crosses the scene boundary, never the OBJ vertices.
class HullSequence {
    using Point=mega::Point;
    struct Entry {
        HullProfile profile;
        std::filesystem::file_time_type stamp;
    };
    std::string source;
    std::vector<std::filesystem::path> paths;
    std::vector<Entry> frames;

    static HullProfile reduce(const std::filesystem::path& path) {
        std::ifstream input(path,std::ios::binary);
        if(!input)throw std::runtime_error("Cannot open wake hull "+path.u8string());
        std::vector<Point> vertices;
        float lo=std::numeric_limits<float>::max(),hi=-lo;
        auto parse=[&](std::string_view line) {
            auto i=line.find_first_not_of(" \t");
            if(i==std::string_view::npos || i+1>=line.size() || line[i]!='v' ||
               (line[i+1]!=' ' && line[i+1]!='\t'))return;
            const char *p=line.data()+i+1,*end=line.data()+line.size();
            Point v{};
            for(float& a:v) {
                while(p<end && (*p==' ' || *p=='\t'))++p;
                if(p<end && *p=='+')++p;
                const auto r=std::from_chars(p,end,a);
                if(r.ec!=std::errc{} || !std::isfinite(a))throw std::runtime_error("Invalid OBJ wake vertex");
                p=r.ptr;
            }
            vertices.push_back(v);lo=std::min(lo,v[2]);hi=std::max(hi,v[2]);
        };
        // Split blocks in memory. Per-character stream extraction dominates
        // the first visit to a sequence, especially for the unused face data.
        constexpr size_t block=256*1024;
        std::string bytes;
        while(input) {
            const size_t tail=bytes.size();
            bytes.resize(tail+block);
            input.read(bytes.data()+tail,block);
            if(input.bad())throw std::runtime_error("Cannot read wake hull "+path.u8string());
            bytes.resize(tail+size_t(input.gcount()));
            size_t start=0;
            for(auto end=bytes.find('\n',tail);end!=std::string::npos;end=bytes.find('\n',start)) {
                parse({bytes.data()+start,end-start});
                start=end+1;
            }
            bytes.erase(0,start);
        }
        if(!bytes.empty())parse(bytes);
        if(vertices.empty() || !(hi-lo>.001f) || !std::isfinite(hi-lo))
            throw std::runtime_error("Expected a wake hull with length along local Z");
        constexpr int count=HullProfile::count;
        float top[count],left[count],right[count];
        for(int j=0;j<count;++j){top[j]=right[j]=-std::numeric_limits<float>::max();left[j]=-right[j];}
        const float step=(hi-lo)/count;
        auto bin=[&](float z){return std::min(count-1,int((z-lo)/step));};
        for(const auto& v:vertices) {
            int j=bin(v[2]);top[j]=std::max(top[j],v[1]);
        }
        // Sample the upper part of each section so deep lateral appendages
        // don't widen the contact line of a thin fin.
        for(const auto& v:vertices) {
            int j=bin(v[2]);
            if(v[1]<top[j]-.45f*step)continue;
            left[j]=std::min(left[j],v[0]);right[j]=std::max(right[j],v[0]);
        }
        HullProfile result{lo,hi};
        for(int j=0;j<count;++j) {
            int l=j,r=j;
            while(left[l]>right[l])--l;
            while(left[r]>right[r])++r;
            auto sample=[&](const float* a){return l==r?a[l]:a[l]+(a[r]-a[l])*(j-l)/(r-l);};
            float x=sample(left),y=sample(right);
            result.slices[j]={.5f*(x+y),sample(top),.5f*(y-x)};
        }
        return result;
    }
    const HullProfile& get(unsigned i) {
        auto& item=frames.at(i);
        const auto stamp=std::filesystem::last_write_time(paths[i]);
        if(item.profile.bow<=item.profile.stern || item.stamp!=stamp) {
            item.profile=reduce(paths[i]);item.stamp=stamp;
        }
        return item.profile;
    }
public:
    HullProfile sample(const std::string& name,double frame,mega::Playback mode) {
        if(name!=source) {
            auto path=std::filesystem::u8path(name);
            if(path.extension()!=".obj")throw std::runtime_error("WaterWake expects an OBJ control cage or sequence");
            paths=mega::expandSequence(path);
            frames.assign(paths.size(),{});source=name;
        }
        auto f=mega::animationSample(frame,unsigned(paths.size()),mode);
        auto out=get(f.first);
        if(f.blend==0.f)return out;
        const auto& b=get(f.second);
        auto lerp=[&](float& x,float y){x+=(y-x)*f.blend;};
        lerp(out.stern,b.stern);lerp(out.bow,b.bow);
        for(int i=0;i<HullProfile::count;++i) {
            auto& a=out.slices[i];const auto& q=b.slices[i];
            lerp(a.center,q.center);lerp(a.top,q.top);lerp(a.radius,q.radius);
        }
        return out;
    }
};
} // namespace zeno::water
