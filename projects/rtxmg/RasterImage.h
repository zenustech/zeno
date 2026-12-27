#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>
namespace zeno::mega {
struct RasterInfo {
  unsigned width, height;
};
RasterInfo rasterInfo(const std::filesystem::path &);
std::vector<unsigned char> readRaster(const std::filesystem::path &,
                                      RasterInfo expected);
void downsampleRaster(const unsigned char *source, unsigned width,
                      unsigned height, unsigned char *destination, bool srgb);
} // namespace zeno::mega
