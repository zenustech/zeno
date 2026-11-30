#include "MegaSurfaceResources.h"
#include "RasterImage.h"
#include <cuda.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <cmath>
#include <cstring>
#include <fstream>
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
  ~Texture() {
    if (texture)
      cuTexObjectDestroy(texture);
    if (array)
      cuMipmappedArrayDestroy(array);
  }
};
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
    height = word(data, 12);
    width = word(data, 16);
    mips = std::max(word(data, 28), 1u);
    offset = 128;
    const auto fourcc = word(data, 84);
    unsigned dxgi = 0;
    if (fourcc == 0x30315844) {
      dxgi = word(data, 128);
      if (word(data, 132) != 3 || word(data, 140) != 1)
        throw std::runtime_error("DDS must be a single 2D texture");
      offset += 20;
    } else if (fourcc == 0x31545844)
      dxgi = 71;
    else if (fourcc == 0x33545844)
      dxgi = 74;
    else if (fourcc == 0x35545844)
      dxgi = 77;
    else if (fourcc == 0x31495441 || fourcc == 0x55344342)
      dxgi = 80;
    else if (fourcc == 0x32495441 || fourcc == 0x55354342)
      dxgi = 83;
    else if (fourcc == 114)
      dxgi = 41;
    else if (fourcc == 111)
      dxgi = 54;
    else if (fourcc == 113)
      dxgi = 10;
    else if (word(data, 88) == 32)
      dxgi = 28;
    // DDS carries its color space. In particular, the native sample's BC7
    // UNORM albedo is already linear; applying an sRGB transfer darkens it
    // twice.
    srgb = dxgi == 29 || dxgi == 72 || dxgi == 75 || dxgi == 78 || dxgi == 99;
    switch (dxgi) {
    case 71:
    case 72:
      format = CU_AD_FORMAT_BC1_UNORM;
      channels = 4;
      block = 8;
      break;
    case 74:
    case 75:
      format = CU_AD_FORMAT_BC2_UNORM;
      channels = 4;
      block = 16;
      break;
    case 77:
    case 78:
      format = CU_AD_FORMAT_BC3_UNORM;
      channels = 4;
      block = 16;
      break;
    case 80:
      format = CU_AD_FORMAT_BC4_UNORM;
      channels = 1;
      block = 8;
      srgb = false;
      break;
    case 83:
      format = CU_AD_FORMAT_BC5_UNORM;
      channels = 2;
      block = 16;
      srgb = false;
      break;
    case 95:
      format = CU_AD_FORMAT_BC6H_UF16;
      channels = 3;
      block = 16;
      srgb = false;
      break;
    case 98:
    case 99:
      format = CU_AD_FORMAT_BC7_UNORM;
      channels = 4;
      block = 16;
      break;
    case 2:
      format = CU_AD_FORMAT_FLOAT;
      channels = 4;
      bytes = 4;
      srgb = false;
      break;
    case 10:
      format = CU_AD_FORMAT_HALF;
      channels = 4;
      bytes = 2;
      srgb = false;
      break;
    case 41:
      format = CU_AD_FORMAT_FLOAT;
      channels = 1;
      bytes = 4;
      srgb = false;
      break;
    case 54:
      format = CU_AD_FORMAT_HALF;
      channels = 1;
      bytes = 2;
      srgb = false;
      break;
    case 56:
      format = CU_AD_FORMAT_UNSIGNED_INT16;
      channels = 1;
      bytes = 2;
      srgb = false;
      break;
    case 61:
      format = CU_AD_FORMAT_UNSIGNED_INT8;
      channels = 1;
      srgb = false;
      break;
    case 28:
    case 29:
      break;
    default:
      throw std::runtime_error("Unsupported DDS format " +
                               std::to_string(dxgi) + ": " + path.u8string());
    }
    if (!fourcc && dxgi == 28 && word(data, 92) == 0xff0000)
      for (size_t i = offset; i + 3 < data.size(); i += 4)
        std::swap(data[i], data[i + 2]);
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
  // Lower levels cannot contribute to either tessellation or ray shading.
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
Textures::Textures() : impl(std::make_unique<Impl>()) {}
Textures::~Textures() = default;
void Textures::prepare(const std::vector<SurfaceMaterial> &table) {
  for (const auto &m : table)
    for (const auto &path : {m.colorMap, m.roughnessMap, m.metallicMap, m.normalMap})
      if (!path.empty()) impl->shadingMaps.insert(path);
}
std::vector<zeno_mega_surface::Material>
Textures::load(const std::vector<SurfaceMaterial> &table) {
  prepare(table);
  std::vector<zeno_mega_surface::Material> out;
  auto tile = [&](const std::filesystem::path &path, bool srgb, bool clamp, bool baseOnly) {
    auto &t = impl->textures[{path, srgb, clamp, baseOnly}];
    if (!t)
      t = surface::load(path, srgb, clamp, baseOnly);
    return zeno_mega_surface::TextureTile{cudaTextureObject_t(t->texture),
                                          {1, 1}};
  };
  auto texture = [&](const std::filesystem::path &path, bool srgb, bool baseOnly = false) {
    zeno_mega_surface::Texture result{};
    if (path.empty())
      return result;
    baseOnly = baseOnly && !impl->shadingMaps.count(path);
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
