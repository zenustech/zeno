#include "DdsCoarse.h"
#include "DdsImage.h"
#include <cuda_runtime.h>
#include <cmath>

namespace zeno::mega {
namespace {
void check(CUresult r){if(r!=CUDA_SUCCESS){const char* message=nullptr;cuGetErrorString(r,&message);throw std::runtime_error(message?message:"DDS fallback CUDA error");}}
struct Decode {
  CUmipmappedArray array{};CUtexObject texture{};CUdeviceptr output{};
  ~Decode(){if(output)cuMemFree(output);if(texture)cuTexObjectDestroy(texture);if(array)cuMipmappedArrayDestroy(array);}
};
__global__ void downsample(cudaTextureObject_t texture,unsigned width,unsigned height,unsigned w,unsigned h,float4* result) {
  const auto i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
  const unsigned x=i%w,y=i/w;
  const double x0=double(x)*width/w,x1=double(x+1)*width/w,y0=double(y)*height/h,y1=double(y+1)*height/h;
  double sum[4]{};
  for(unsigned sy=unsigned(floor(y0));sy<unsigned(ceil(y1));++sy)for(unsigned sx=unsigned(floor(x0));sx<unsigned(ceil(x1));++sx){
    const double weight=(fmin(x1,double(sx+1))-fmax(x0,double(sx)))*(fmin(y1,double(sy+1))-fmax(y0,double(sy)));
    const auto value=tex2DLod<float4>(texture,(float(sx)+.5f)/width,(float(sy)+.5f)/height,0.f);
    sum[0]+=weight*value.x;sum[1]+=weight*value.y;sum[2]+=weight*value.z;sum[3]+=weight*value.w;
  }
  const double area=(x1-x0)*(y1-y0);result[i]=make_float4(float(sum[0]/area),float(sum[1]/area),float(sum[2]/area),float(sum[3]/area));
}
}
std::vector<std::vector<char>> coarseDdsMips(const std::filesystem::path& path,unsigned first) {
  const auto d=readDdsImage(path);Decode gpu;
  CUDA_ARRAY3D_DESCRIPTOR desc{};desc.Width=d.width;desc.Height=d.height;desc.Format=d.format;desc.NumChannels=d.channels;
  check(cuMipmappedArrayCreate(&gpu.array,&desc,1));CUarray base;check(cuMipmappedArrayGetLevel(&base,gpu.array,0));
  std::ifstream input(path,std::ios::binary);input.seekg(d.levels[0].offset);
  std::vector<char> source(size_t(d.levels[0].bytes));input.read(source.data(),source.size());if(!input)throw std::runtime_error("DDS fallback read failed");
  if(d.bgra)for(size_t i=0;i+3<source.size();i+=4)std::swap(source[i],source[i+2]);
  CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_HOST;copy.srcHost=source.data();
  copy.srcPitch=d.blockBytes?size_t((d.width+3)/4)*d.blockBytes:size_t(d.width)*d.channels*d.componentBytes;
  copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=base;copy.WidthInBytes=copy.srcPitch;copy.Height=d.blockBytes?(d.height+3)/4:d.height;
  check(cuMemcpy2D(&copy));
  CUDA_RESOURCE_DESC resource{};resource.resType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;resource.res.mipmap.hMipmappedArray=gpu.array;
  CUDA_TEXTURE_DESC texture{};texture.flags=CU_TRSF_NORMALIZED_COORDINATES|(d.srgb?CU_TRSF_SRGB:0);texture.filterMode=CU_TR_FILTER_MODE_POINT;
  texture.addressMode[0]=texture.addressMode[1]=CU_TR_ADDRESS_MODE_CLAMP;
  check(cuTexObjectCreate(&gpu.texture,&resource,&texture,nullptr));
  unsigned w=std::max(d.width>>first,1u),h=std::max(d.height>>first,1u);
  check(cuMemAlloc(&gpu.output,size_t(w)*h*sizeof(float4)));
  downsample<<<(w*h+127)/128,128>>>(cudaTextureObject_t(gpu.texture),d.width,d.height,w,h,reinterpret_cast<float4*>(gpu.output));
  const auto launched=cudaGetLastError();if(launched!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(launched));
  std::vector<std::vector<char>> result;result.emplace_back(size_t(w)*h*sizeof(float4));
  check(cuMemcpyDtoH(result.back().data(),gpu.output,result.back().size()));
  while(w>1||h>1) {
    const auto nw=std::max(w/2,1u),nh=std::max(h/2,1u);std::vector<char> next(size_t(nw)*nh*sizeof(float4));
    const auto* src=reinterpret_cast<const float4*>(result.back().data());auto* dst=reinterpret_cast<float4*>(next.data());
    for(unsigned y=0;y<nh;++y)for(unsigned x=0;x<nw;++x){
      const double x0=double(x)*w/nw,x1=double(x+1)*w/nw,y0=double(y)*h/nh,y1=double(y+1)*h/nh;double sum[4]{};
      for(unsigned sy=unsigned(std::floor(y0));sy<unsigned(std::ceil(y1));++sy)for(unsigned sx=unsigned(std::floor(x0));sx<unsigned(std::ceil(x1));++sx){
        const double weight=(std::min(x1,double(sx+1))-std::max(x0,double(sx)))*(std::min(y1,double(sy+1))-std::max(y0,double(sy)));
        const auto v=src[size_t(sy)*w+sx];sum[0]+=weight*v.x;sum[1]+=weight*v.y;sum[2]+=weight*v.z;sum[3]+=weight*v.w;
      }
      const double area=(x1-x0)*(y1-y0);dst[size_t(y)*nw+x]=make_float4(float(sum[0]/area),float(sum[1]/area),float(sum[2]/area),float(sum[3]/area));
    }
    result.push_back(std::move(next));w=nw;h=nh;
  }
  return result;
}
}
