#pragma once
#include <filesystem>
#include <vector>
namespace zeno::mega {
// Linear float RGBA fallbacks for native DDS files containing only mip zero.
// Temporary GPU decoding keeps the original BC blocks and sampling untouched.
std::vector<std::vector<char>> coarseDdsMips(const std::filesystem::path&,unsigned first);
}
