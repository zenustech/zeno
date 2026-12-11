#include "DdsImage.h"
#include "DisplacementCoverage.h"
#include "MegaSurfaceResources.h"
#include "RasterImage.h"
#include <cuda.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <map>
#include <set>
#include <tinygltf/stb_image.h>
#include <tuple>

namespace zeno::mega {
RasterInfo rasterInfo(const std::filesystem::path &path) {
  int w = 0, h = 0, c = 0;
  if (!stbi_info(path.u8string().c_str(), &w, &h, &c) || w <= 0 || h <= 0 ||
      w > 32768 || h > 32768)
    throw std::runtime_error("Cannot read raster image header: " +
                             path.u8string());
  return {unsigned(w), unsigned(h)};
}
std::vector<unsigned char> readRaster(const std::filesystem::path &path,
                                      RasterInfo expected) {
  int w = 0, h = 0, c = 0;
  auto *pixels = stbi_load(path.u8string().c_str(), &w, &h, &c, 4);
  if (!pixels)
    throw std::runtime_error("Cannot decode raster image: " + path.u8string());
  if (unsigned(w) != expected.width || unsigned(h) != expected.height) {
    stbi_image_free(pixels);
    throw std::runtime_error("Raster image changed while loading: " +
                             path.u8string());
  }
  std::vector<unsigned char> out(pixels, pixels + size_t(w) * h * 4);
  stbi_image_free(pixels);
  return out;
}
void downsampleRaster(const unsigned char *source, unsigned width,
                      unsigned height, unsigned char *destination, bool srgb) {
  const auto w = std::max(width / 2, 1u), h = std::max(height / 2, 1u);
  auto linear = [](float x) {
    return x <= .04045f ? x / 12.92f : std::pow((x + .055f) / 1.055f, 2.4f);
  };
  auto encoded = [](float x) {
    return x <= .0031308f ? x * 12.92f
                          : 1.055f * std::pow(x, 1.f / 2.4f) - .055f;
  };
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x)
      for (unsigned k = 0; k < 4; ++k) {
        // Area weights retain both NPOT edge texels and their correct energy.
        const float x0 = float(x) * width / w, x1 = float(x + 1) * width / w,
                    y0 = float(y) * height / h, y1 = float(y + 1) * height / h;
        float sum = 0;
        for (unsigned yy = unsigned(y0);
             yy < std::min(unsigned(std::ceil(y1)), height); ++yy)
          for (unsigned xx = unsigned(x0);
               xx < std::min(unsigned(std::ceil(x1)), width); ++xx) {
            const float v = source[(size_t(yy) * width + xx) * 4 + k] / 255.f;
            const float weight =
                (std::min(x1, float(xx + 1)) - std::max(x0, float(xx))) *
                (std::min(y1, float(yy + 1)) - std::max(y0, float(yy)));
            sum += weight * (srgb && k < 3 ? linear(v) : v);
          }
        sum /= (x1 - x0) * (y1 - y0);
        if (srgb && k < 3)
          sum = encoded(sum);
        destination[(size_t(y) * w + x) * 4 + k] =
            static_cast<unsigned char>(std::clamp(sum, 0.f, 1.f) * 255.f + .5f);
      }
}
} // namespace zeno::mega

namespace zeno::mega::surface {
namespace {
void driver(CUresult e) {
  if (e != CUDA_SUCCESS) {
    const char *text = nullptr;
    cuGetErrorString(e, &text);
    throw std::runtime_error(std::string("Mega surface texture: ") +
                             (text ? text : "CUDA driver error"));
  }
}
struct Texture {
  CUmipmappedArray array{};
  CUtexObject texture = 0;
  uint64_t bytes = 0;
  CUmemGenericAllocationHandle backing=0;
  std::vector<CUarrayMapInfo> mappings;
  bool mapped=false;
  ~Texture() {
    if (texture)
      cuTexObjectDestroy(texture);
    if(mapped) {
      for(auto& map:mappings){map.memOperationType=CU_MEM_OPERATION_TYPE_UNMAP;map.memHandle.memHandle=0;map.offset=0;}
      cuMemMapArrayAsync(mappings.data(),unsigned(mappings.size()),nullptr);
      cuStreamSynchronize(nullptr);
    }
    if (array)
      cuMipmappedArrayDestroy(array);
    if(backing)cuMemRelease(backing);
  }
};
std::unique_ptr<Texture> sparseHeight(const std::filesystem::path& path,
    const DdsImage& d,const std::vector<HeightBounds>& bounds) {
  // Compressed, UDIM and unsupported devices retain the dense exact path.
  if(d.blockBytes||bounds.empty())return {};
  CUdevice device;driver(cuCtxGetDevice(&device));int supported=0;
  driver(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED,device));
  if(!supported||device>=32)return {};
  auto result=std::make_unique<Texture>();
  CUDA_ARRAY3D_DESCRIPTOR desc{};desc.Width=d.width;desc.Height=d.height;desc.Format=d.format;
  desc.NumChannels=d.channels;desc.Flags=CUDA_ARRAY3D_SPARSE;
  driver(cuMipmappedArrayCreate(&result->array,&desc,1));
  CUDA_ARRAY_SPARSE_PROPERTIES sparse{};driver(cuMipmappedArrayGetSparseProperties(&sparse,result->array));
  if(!sparse.miptailFirstLevel||!sparse.tileExtent.width||!sparse.tileExtent.height)return {};
  const auto tw=sparse.tileExtent.width,th=sparse.tileExtent.height;
  // Keeping complete tiles avoids CUDA copy padding and wrap ambiguities.
  if(d.width%tw||d.height%th)return {};
  const auto tiles=displacementTiles(bounds,d.width,d.height,tw,th);
  const uint64_t tileBytes=uint64_t(tw)*th*d.channels*d.componentBytes;
  if(tiles.empty()||tiles.size()*tileBytes>=d.levels[0].bytes*9/10)return {};
  CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=device;prop.allocFlags.usage=CU_MEM_CREATE_USAGE_TILE_POOL;
  size_t granularity=0;driver(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  result->bytes=(tiles.size()*tileBytes+granularity-1)/granularity*granularity;
  if(result->bytes>=d.levels[0].bytes*9/10)return {};
  driver(cuMemCreate(&result->backing,size_t(result->bytes),&prop,0));
  const auto cols=d.width/tw;
  for(size_t i=0;i<tiles.size();++i) {
    CUarrayMapInfo map{};map.resourceType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;map.resource.mipmap=result->array;
    map.subresourceType=CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
    auto& region=map.subresource.sparseLevel;region.offsetX=tiles[i]%cols*tw;region.offsetY=tiles[i]/cols*th;
    region.extentWidth=tw;region.extentHeight=th;region.extentDepth=1;
    map.memOperationType=CU_MEM_OPERATION_TYPE_MAP;map.memHandleType=CU_MEM_HANDLE_TYPE_GENERIC;
    map.memHandle.memHandle=result->backing;map.offset=i*tileBytes;map.deviceBitMask=1u<<device;
    result->mappings.push_back(map);
  }
  driver(cuMemMapArrayAsync(result->mappings.data(),unsigned(result->mappings.size()),nullptr));result->mapped=true;
  driver(cuStreamSynchronize(nullptr));
  CUarray array;driver(cuMipmappedArrayGetLevel(&array,result->array,0));
  std::ifstream input(path,std::ios::binary);
  const auto pixelBytes=d.channels*d.componentBytes;
  // Read/upload contiguous mapped runs rather than one transfer per tile.
  for(size_t i=0;i<tiles.size();) {
    size_t end=i+1;while(end<tiles.size()&&tiles[end]==tiles[end-1]+1&&tiles[end]/cols==tiles[i]/cols)++end;
    const auto x=tiles[i]%cols*tw,y=tiles[i]/cols*th;const auto pitch=(end-i)*tw*pixelBytes;
    std::vector<unsigned char> bytes(pitch*th);
    for(unsigned row=0;row<th;++row){input.seekg(d.levels[0].offset+(uint64_t(y+row)*d.width+x)*pixelBytes);input.read(reinterpret_cast<char*>(bytes.data()+row*pitch),pitch);if(!input)throw std::runtime_error("Height tile read failed: "+path.u8string());}
    if(d.bgra)for(size_t k=0;k+3<bytes.size();k+=4)std::swap(bytes[k],bytes[k+2]);
    CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_HOST;copy.srcHost=bytes.data();copy.srcPitch=pitch;
    copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=array;copy.dstXInBytes=x*pixelBytes;copy.dstY=y;
    copy.WidthInBytes=pitch;copy.Height=th;driver(cuMemcpy2D(&copy));i=end;
  }
  CUDA_RESOURCE_DESC resource{};resource.resType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;resource.res.mipmap.hMipmappedArray=result->array;
  CUDA_TEXTURE_DESC texture{};texture.flags=CU_TRSF_NORMALIZED_COORDINATES|(d.srgb?CU_TRSF_SRGB:0);
  texture.addressMode[0]=texture.addressMode[1]=CU_TR_ADDRESS_MODE_WRAP;texture.filterMode=CU_TR_FILTER_MODE_LINEAR;
  driver(cuTexObjectCreate(&result->texture,&resource,&texture,nullptr));
  return result;
}
uint32_t word(const std::vector<unsigned char> &data, size_t offset) {
  if (offset + 4 > data.size())
    throw std::runtime_error("Truncated DDS header");
  uint32_t value;
  std::memcpy(&value, data.data() + offset, 4);
  return value;
}
std::unique_ptr<Texture> load(const std::filesystem::path &path, bool srgb,
                              bool clamp, bool baseOnly) {
  auto result = std::make_unique<Texture>();
  unsigned width = 0, height = 0, mips = 1, channels = 4, bytes = 1, block = 0;
  CUarray_format format = CU_AD_FORMAT_UNSIGNED_INT8;
  std::vector<unsigned char> data;
  size_t offset = 0;
  auto extension = path.extension().string();
  for (auto &c : extension)
    c = char(std::tolower(c));
  if (extension == ".dds") {
    std::ifstream f(path, std::ios::binary);
    data.resize(size_t(std::filesystem::file_size(path)));
    f.read(reinterpret_cast<char *>(data.data()), data.size());
    if (!f || word(data, 0) != 0x20534444 || word(data, 4) != 124)
      throw std::runtime_error("Invalid DDS: " + path.u8string());
    const auto dds=readDdsImage(path);
    width=dds.width;height=dds.height;mips=unsigned(dds.levels.size());
    offset=size_t(dds.levels.front().offset);format=dds.format;
    channels=dds.channels;bytes=dds.componentBytes;block=dds.blockBytes;srgb=dds.srgb;
    if(dds.bgra)for(size_t i=offset;i+3<data.size();i+=4)std::swap(data[i],data[i+2]);
  } else {
    const auto size = rasterInfo(path);
    width = size.width;
    height = size.height;
    data = readRaster(path, size);
    unsigned w0 = width, h0 = height;
    while (!baseOnly && (w0 > 1 || h0 > 1)) {
      const auto nextW = std::max(w0 / 2, 1u), nextH = std::max(h0 / 2, 1u);
      const auto previous = offset;
      offset = data.size();
      data.resize(offset + size_t(nextW) * nextH * 4);
      downsampleRaster(data.data() + previous, w0, h0, data.data() + offset,
                       srgb);
      w0 = nextW;
      h0 = nextH;
      ++mips;
    }
    offset = 0;
  }
  if (!width || !height || width > 32768 || height > 32768 || mips > 16)
    throw std::runtime_error("Invalid texture dimensions");
  // Displacement evaluates the authored height with tex2DLod(..., 0).
  // Height reads always use mip zero. Shared dense compatibility shading is
  // the only case in which this same allocation needs lower levels.
  if (baseOnly) mips = 1;
  CUDA_ARRAY3D_DESCRIPTOR descriptor{};
  descriptor.Width = width;
  descriptor.Height = height;
  descriptor.Format = format;
  descriptor.NumChannels = channels;
  try {
    driver(cuMipmappedArrayCreate(&result->array, &descriptor, mips));
  } catch (const std::exception &e) {
    throw std::runtime_error(
        path.u8string() + " array " + std::to_string(width) + "x" +
        std::to_string(height) + " format=" + std::to_string(int(format)) +
        " channels=" + std::to_string(channels) + ": " + e.what());
  }
  for (unsigned level = 0; level < mips; ++level) {
    const unsigned w = std::max(width >> level, 1u),
                   h = std::max(height >> level, 1u);
    const size_t pitch = block ? size_t((w + 3) / 4) * block
                               : size_t(w) * channels * bytes,
                 rows = block ? (h + 3) / 4 : h, n = pitch * rows;
    if (offset > data.size() || n > data.size() - offset)
      throw std::runtime_error("Truncated texture mip: " + path.u8string());
    CUarray array{};
    driver(cuMipmappedArrayGetLevel(&array, result->array, level));
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = data.data() + offset;
    copy.srcPitch = pitch;
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = array;
    copy.WidthInBytes = pitch;
    copy.Height = rows;
    try {
      driver(cuMemcpy2D(&copy));
    } catch (const std::exception &e) {
      throw std::runtime_error(path.u8string() + " mip " +
                               std::to_string(level) + " copy: " + e.what());
    }
    offset += n;
    result->bytes += n;
  }
  CUDA_RESOURCE_DESC resource{};
  resource.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
  resource.res.mipmap.hMipmappedArray = result->array;
  CUDA_TEXTURE_DESC texture{};
  texture.flags = CU_TRSF_NORMALIZED_COORDINATES | (srgb ? CU_TRSF_SRGB : 0);
  texture.addressMode[0] = texture.addressMode[1] =
      clamp ? CU_TR_ADDRESS_MODE_CLAMP : CU_TR_ADDRESS_MODE_WRAP;
  texture.filterMode = texture.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
  texture.maxMipmapLevelClamp = float(mips - 1);
  texture.maxAnisotropy = 8;
  driver(cuTexObjectCreate(&result->texture, &resource, &texture, nullptr));
  return result;
}
} // namespace
struct Textures::Impl {
  ShadingTextureLoader shadingLoader;
  std::map<std::filesystem::path,std::vector<HeightBounds>> heightCoverage;
  struct Udims {
    Buffer buffer;
    std::vector<zeno_mega_surface::TextureTile> tiles;
  };
  std::set<std::filesystem::path> shadingMaps;
  std::map<std::tuple<std::filesystem::path, bool, bool, bool>,
           std::unique_ptr<Texture>>
      textures;
  std::map<std::tuple<std::filesystem::path, bool, bool>, std::unique_ptr<Udims>>
      udims;
};
Textures::Textures(ShadingTextureLoader loader) : impl(std::make_unique<Impl>()) {
  impl->shadingLoader=std::move(loader);
}
Textures::~Textures() = default;
void Textures::prepare(const std::vector<SurfaceMaterial> &table,
                       const std::vector<zeno_mega_surface::Face>* faces) {
  if(faces)for(const auto& face:*faces)
    if(!face.hole&&face.material<table.size()&&!table[face.material].displacementMap.empty())
      impl->heightCoverage[table[face.material].displacementMap].push_back(heightBounds(face));
  for (const auto &m : table)
    for (const auto &path : {m.colorMap, m.roughnessMap, m.metallicMap, m.normalMap})
      if (!path.empty()) impl->shadingMaps.insert(path);
}
std::vector<zeno_mega_surface::Material>
Textures::load(const std::vector<SurfaceMaterial> &table) {
  prepare(table);
  std::vector<zeno_mega_surface::Material> out;
  auto tile = [&](const std::filesystem::path &path, bool srgb, bool clamp, bool baseOnly) {
    if(!baseOnly && impl->shadingLoader)
      return impl->shadingLoader(path,srgb,clamp);
    auto &t = impl->textures[{path, srgb, clamp, baseOnly}];
    if(!t&&baseOnly&&!clamp&&path.extension()==".dds") {
      const auto coverage=impl->heightCoverage.find(path);
      if(coverage!=impl->heightCoverage.end())t=sparseHeight(path,readDdsImage(path),coverage->second);
    }
    if (!t)
      t = surface::load(path, srgb, clamp, baseOnly);
    return zeno_mega_surface::TextureTile{cudaTextureObject_t(t->texture),
                                          {1, 1}};
  };
  auto texture = [&](const std::filesystem::path &path, bool srgb, bool baseOnly = false) {
    zeno_mega_surface::Texture result{};
    if (path.empty())
      return result;
    baseOnly = baseOnly && (impl->shadingLoader || !impl->shadingMaps.count(path));
    auto extension = path.extension().u8string();
    for (auto &c : extension)
      c = char(std::tolower(c));
    // The native DDS assets already carry the renderer's UV orientation.
    // Raster images still follow the importing material's V convention.
    if (extension == ".dds")
      result.flags = zeno_mega_surface::NativeDDSCoordinates;
    const auto name = path.filename().u8string();
    const auto token = name.find("<UDIM>");
    if (token == std::string::npos) {
      result.tile = tile(path, srgb, false, baseOnly);
      return result;
    }
    auto &group = impl->udims[{path, srgb, baseOnly}];
    if (!group) {
      group = std::make_unique<Impl::Udims>();
      for (const auto &file :
           std::filesystem::directory_iterator(path.parent_path())) {
        const auto candidate = file.path().filename().u8string();
        if (candidate.size() != name.size() - 2 ||
            candidate.compare(0, token, name, 0, token) ||
            candidate.compare(token + 4, std::string::npos, name, token + 6,
                              std::string::npos))
          continue;
        const auto number = candidate.substr(token, 4);
        if (number.find_first_not_of("0123456789") != std::string::npos)
          continue;
        const int udim = std::stoi(number);
        if (udim < 1001 || udim > 1999)
          throw std::runtime_error("UDIM outside 1001..1999: " +
                                   file.path().u8string());
        const unsigned index = unsigned(udim - 1001);
        if (group->tiles.size() <= index)
          group->tiles.resize(index + 1);
        // Single-tile UDIM sampling clamps at each tile edge, as in OTK's
        // tex2DGradUdim path; wrapping would mix unrelated opposite edges.
        group->tiles[index] = tile(file.path(), srgb, true, baseOnly);
      }
      if (group->tiles.empty())
        throw std::runtime_error("No textures match UDIM source: " +
                                 path.u8string());
      group->buffer.reserve(group->tiles.size() * sizeof(group->tiles[0]), 0);
      check(cudaMemcpy(ptr<void>(group->buffer.p), group->tiles.data(),
                       group->tiles.size() * sizeof(group->tiles[0]),
                       cudaMemcpyHostToDevice));
    }
    result.udim = ptr<zeno_mega_surface::TextureTile>(group->buffer.p);
    result.tileCount = unsigned(group->tiles.size());
    return result;
  };
  for (const auto &source : table) {
    zeno_mega_surface::Material m{};
    m.color = {source.color[0], source.color[1], source.color[2]};
    m.emission = {source.emission[0], source.emission[1], source.emission[2]};
    m.roughness = source.roughness;
    m.metallic = source.metallic;
    m.transmission = source.transmission;
    m.ior = source.ior;
    m.opacity = source.opacity;
    m.colorMap = texture(source.colorMap, true);
    m.roughnessMap = texture(source.roughnessMap, false);
    m.metallicMap = texture(source.metallicMap, false);
    m.normalMap = texture(source.normalMap, false);
    m.displacementMap = texture(source.displacementMap, false, true);
    m.displacementScale = source.displacementScale;
    m.displacementBias = source.displacementBias;
    m.flags = (source.flipV ? zeno_mega_surface::FlipV : 0u) |
              (source.packedMetallicRoughness
                   ? zeno_mega_surface::PackedMetallicRoughness
                   : 0u) |
              (source.wavefrontMaps ? zeno_mega_surface::WavefrontMaps : 0u);
    out.push_back(m);
  }
  return out;
}
uint64_t Textures::bytes() const {
  uint64_t n = 0;
  for (const auto &t : impl->textures)
    n += t.second->bytes;
  return n;
}
} // namespace zeno::mega::surface
