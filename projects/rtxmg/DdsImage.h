#pragma once
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace zeno::mega {
// The same file layout and color-space interpretation are used by dense
// displacement and streamed shading. Reading this header never loads a mip.
struct DdsImage {
  struct Level { uint64_t offset, bytes; };
  unsigned width=0,height=0,channels=4,componentBytes=1,blockBytes=0;
  CUarray_format format=CU_AD_FORMAT_UNSIGNED_INT8;
  bool srgb=false,bgra=false;
  std::vector<Level> levels;
};
inline DdsImage readDdsImage(const std::filesystem::path& path) {
  std::ifstream input(path,std::ios::binary);
  unsigned char h[148]{};input.read(reinterpret_cast<char*>(h),128);
  auto word=[&](unsigned offset){uint32_t v;std::memcpy(&v,h+offset,4);return v;};
  auto fail=[&](){throw std::runtime_error("Invalid or unsupported DDS: "+path.u8string());};
  if(!input || word(0)!=0x20534444 || word(4)!=124 || word(76)!=32)fail();
  DdsImage d;d.width=word(16);d.height=word(12);
  const unsigned mips=std::max(word(28),1u),fourcc=word(84);
  uint64_t offset=128;unsigned dxgi=0;
  if(fourcc==0x30315844){input.read(reinterpret_cast<char*>(h+128),20);if(!input||word(132)!=3||word(140)!=1||(word(136)&4))fail();dxgi=word(128);offset=148;}
  else if(fourcc==0x31545844)dxgi=71;
  else if(fourcc==0x33545844)dxgi=74;
  else if(fourcc==0x35545844)dxgi=77;
  else if(fourcc==0x31495441||fourcc==0x55344342)dxgi=80;
  else if(fourcc==0x32495441||fourcc==0x55354342)dxgi=83;
  else if(fourcc==114)dxgi=41;
  else if(fourcc==111)dxgi=54;
  else if(fourcc==113)dxgi=10;
  else if(!fourcc&&word(88)==32){dxgi=28;d.bgra=word(92)==0xff0000;}
  if(!d.width||!d.height||d.width>65536||d.height>65536||mips>17||(word(112)&0x0020fe00u))fail();
  unsigned maxMips=1;for(auto n=std::max(d.width,d.height);n>1;n>>=1)++maxMips;
  if(mips>maxMips)fail();
  d.srgb=dxgi==29||dxgi==72||dxgi==75||dxgi==78||dxgi==99;
  switch(dxgi) {
    case 71:case 72:d.format=CU_AD_FORMAT_BC1_UNORM;d.blockBytes=8;break;
    case 74:case 75:d.format=CU_AD_FORMAT_BC2_UNORM;d.blockBytes=16;break;
    case 77:case 78:d.format=CU_AD_FORMAT_BC3_UNORM;d.blockBytes=16;break;
    case 80:d.format=CU_AD_FORMAT_BC4_UNORM;d.channels=1;d.blockBytes=8;break;
    case 83:d.format=CU_AD_FORMAT_BC5_UNORM;d.channels=2;d.blockBytes=16;break;
    case 95:d.format=CU_AD_FORMAT_BC6H_UF16;d.channels=3;d.blockBytes=16;break;
    case 98:case 99:d.format=CU_AD_FORMAT_BC7_UNORM;d.blockBytes=16;break;
    case 2:d.format=CU_AD_FORMAT_FLOAT;d.componentBytes=4;break;
    case 10:d.format=CU_AD_FORMAT_HALF;d.componentBytes=2;break;
    case 41:d.format=CU_AD_FORMAT_FLOAT;d.componentBytes=4;d.channels=1;break;
    case 54:d.format=CU_AD_FORMAT_HALF;d.componentBytes=2;d.channels=1;break;
    case 56:d.format=CU_AD_FORMAT_UNSIGNED_INT16;d.componentBytes=2;d.channels=1;break;
    case 61:d.channels=1;break;
    case 28:case 29:break;
    default:fail();
  }
  const auto size=std::filesystem::file_size(path);
  for(unsigned i=0;i<mips;++i) {
    const auto w=std::max(d.width>>i,1u),hgt=std::max(d.height>>i,1u);
    const uint64_t bytes=d.blockBytes?uint64_t((w+3)/4)*((hgt+3)/4)*d.blockBytes:uint64_t(w)*hgt*d.channels*d.componentBytes;
    if(offset>size||bytes>size-offset)fail();
    d.levels.push_back({offset,bytes});offset+=bytes;
  }
  return d;
}
} // namespace zeno::mega
