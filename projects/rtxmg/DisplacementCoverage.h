#pragma once
#include "MegaSurfaceDevice.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace zeno::mega::surface {
using HeightBounds=std::array<float,4>;
// Cover all possible face hits, stitched vertices and the positive finite
// differences in displacementNormal(). This deliberately overestimates the
// union of [0,1]^2, [0,1]^2+(.01,0) and [0,1]^2+(0,.01).
inline HeightBounds heightBounds(const zeno_mega_surface::Face& face) {
  for(const auto& uv:face.uv)if(!std::isfinite(uv.x)||!std::isfinite(uv.y))
    return {-INFINITY,-INFINITY,INFINITY,INFINITY};
  HeightBounds bounds{INFINITY,INFINITY,-INFINITY,-INFINITY};
  for(float u:{0.f,1.01f})for(float v:{0.f,1.01f})for(unsigned axis=0;axis<2;++axis) {
    auto c=[&](unsigned i){return axis?face.uv[i].y:face.uv[i].x;};
    const auto value=(1-v)*((1-u)*c(0)+u*c(1))+v*((1-u)*c(3)+u*c(2));
    bounds[axis]=std::min(bounds[axis],value);bounds[axis+2]=std::max(bounds[axis+2],value);
  }
  return bounds;
}
inline std::vector<unsigned> displacementTiles(const std::vector<HeightBounds>& bounds,
    unsigned width,unsigned height,unsigned tileWidth,unsigned tileHeight) {
  const auto cols=(width+tileWidth-1)/tileWidth,rows=(height+tileHeight-1)/tileHeight;
  std::vector<unsigned char> used(size_t(cols)*rows);
  for(const auto& b:bounds) {
    std::vector<unsigned> axes[2];
    for(unsigned axis=0;axis<2;++axis) {
      const auto size=axis?height:width,tile=axis?tileHeight:tileWidth,count=axis?rows:cols;
      const double lo=std::floor(double(b[axis])*size-.5),hi=std::floor(double(b[axis+2])*size-.5)+1;
      if(!std::isfinite(lo)||!std::isfinite(hi)||hi-lo>=size||std::abs(lo)>double(INT64_MAX/2)) {
        for(unsigned i=0;i<count;++i)axes[axis].push_back(i);
      } else {
        std::vector<unsigned char> visited(count);
        for(int64_t p=int64_t(lo);p<=int64_t(hi);++p)visited[unsigned((p%size+size)%size)/tile]=1;
        for(unsigned i=0;i<count;++i)if(visited[i])axes[axis].push_back(i);
      }
    }
    for(auto x:axes[0])for(auto y:axes[1])used[size_t(y)*cols+x]=1;
  }
  std::vector<unsigned> out;for(unsigned i=0;i<used.size();++i)if(used[i])out.push_back(i);return out;
}
} // namespace zeno::mega::surface
