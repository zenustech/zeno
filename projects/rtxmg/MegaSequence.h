#pragma once
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <vector>

namespace zeno::mega {
// Shared by the subdivision loader and the graph's wake proxy sampler.
inline std::vector<std::filesystem::path> expandSequence(const std::filesystem::path &path) {
  namespace fs = std::filesystem;
  const auto text = path.u8string();
  std::smatch match;
  const std::regex pattern(R"(\[(\d+)-(\d+)\])");
  if (!std::regex_search(text, match, pattern))
    return {path};
  const int first = std::stoi(match[1]), last = std::stoi(match[2]);
  if(last < first || last - first >= 10000)throw std::runtime_error("Mega Geometry source: invalid animation range");
  int padding = -1;
  for (int digits : {0, 2, 3, 4, 5, 6}) {
    auto number = std::to_string(first);
    if (number.size() < size_t(digits))
      number.insert(0, digits - number.size(), '0');
    auto candidate =
        fs::u8path(match.prefix().str() + number + match.suffix().str());
    auto bin = candidate;
    bin.replace_extension(".bin");
    if (fs::is_regular_file(candidate) || fs::is_regular_file(bin)) {
      padding = digits;
      break;
    }
  }
  if(padding < 0)throw std::runtime_error("Mega Geometry source: cannot resolve first animation frame " + text);
  std::vector<fs::path> out;
  for (int frame = first; frame <= last; ++frame) {
    auto number = std::to_string(frame);
    if (number.size() < size_t(padding))
      number.insert(0, padding - number.size(), '0');
    out.push_back(
        fs::u8path(match.prefix().str() + number + match.suffix().str()));
  }
  return out;
}
} // namespace zeno::mega
