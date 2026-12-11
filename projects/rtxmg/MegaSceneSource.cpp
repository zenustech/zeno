#include "MegaSceneSource.h"
#include "ClusterSource.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <limits>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace zeno::mega {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr uint64_t MaxElements = 100000000;
void require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error("Mega Geometry source: " + std::string(message));
}
struct Binary {
  std::ifstream f;
  uint64_t left;
  explicit Binary(const fs::path &p)
      : f(p, std::ios::binary), left(fs::file_size(p)) {
    require(bool(f), "cannot open " + p.u8string());
  }
  void bytes(void *output, uint64_t n) {
    require(n <= left, "truncated binary mesh");
    f.read(static_cast<char *>(output), std::streamsize(n));
    require(bool(f), "binary read failed");
    left -= n;
  }
  template <class T> T scalar() {
    T value;
    bytes(&value, sizeof(value));
    return value;
  }
  template <class T> std::vector<T> vector() {
    const auto n = scalar<uint64_t>();
    require(n <= MaxElements && n <= left / sizeof(T),
            "invalid binary array length");
    std::vector<T> result(size_t(n), T{});
    bytes(result.data(), n * sizeof(T));
    return result;
  }
  std::string string() {
    auto data = vector<char>();
    return {data.begin(), data.end()};
  }
};
fs::path resolve(const fs::path &base, const fs::path &relative) {
  if (relative.empty())
    return {};
  if (relative.is_absolute() && fs::is_regular_file(relative))
    return relative;
  for (auto d = base; !d.empty();) {
    auto p = d / relative;
    if (fs::is_regular_file(p))
      return fs::weakly_canonical(p);
    const auto name = p.filename().u8string();
    const auto token = name.find("<UDIM>");
    if (token != std::string::npos && fs::is_directory(p.parent_path()))
      for (const auto &file : fs::directory_iterator(p.parent_path())) {
        const auto candidate = file.path().filename().u8string();
        if (candidate.size() == name.size() - 2 &&
            candidate.compare(0, token, name, 0, token) == 0 &&
            candidate.compare(token + 4, std::string::npos, name, token + 6,
                              std::string::npos) == 0)
          return fs::weakly_canonical(p);
      }
    const auto next = d.parent_path();
    if (next == d)
      break;
    d = next;
  }
  return {};
}
void tag(MeshSource &m, const std::string &name, const std::vector<int> &ints,
         const std::vector<float> &floats) {
  if (name == "crease" && ints.size() == 2 && !floats.empty())
    m.creases.push_back({ints[0], ints[1], floats[0]});
  else if (name == "corner" && ints.size() == 1 && !floats.empty())
    m.corners.push_back({ints[0], floats[0]});
  else if (name == "hole")
    m.holes.insert(m.holes.end(), ints.begin(), ints.end());
  else if (name == "interpolateboundary" && !ints.empty())
    m.boundary = ints[0];
  else if (name == "facevaryinginterpolateboundary" && !ints.empty())
    m.fvarBoundary = ints[0];
}
std::vector<SurfaceMaterial> readMaterials(const fs::path &path) {
  std::vector<SurfaceMaterial> result;
  if (path.empty())
    return result;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream in(line);
    std::string key;
    in >> key;
    if (key == "newmtl") {
      SurfaceMaterial m;
      m.color = {.8f, .8f, .8f};
      m.wavefrontMaps = true;
      in >> m.name;
      result.push_back(std::move(m));
      continue;
    }
    if (result.empty())
      continue;
    auto &m = result.back();
    if (key == "Kd")
      in >> m.color[0] >> m.color[1] >> m.color[2];
    else if (key == "Ke")
      in >> m.emission[0] >> m.emission[1] >> m.emission[2];
    else if (key == "Pr")
      in >> m.roughness;
    else if (key == "Pm")
      in >> m.metallic;
    else if (key == "Ni")
      in >> m.ior;
    else if (key == "d")
      in >> m.opacity;
    else if (key == "Tr") {
      float v;
      in >> v;
      m.opacity = 1 - v;
    } else if (key == "Ns") {
      float v;
      in >> v;
      m.roughness = std::sqrt(2.f / (std::max(v, 0.f) + 2.f));
    } else if (key == "map_Kd" || key == "map_Pr" || key == "map_Pm" ||
               key == "map_Bump" || key == "map_bump" || key == "bump" ||
               key == "norm" || key == "disp") {
      std::string token, name;
      while (in >> token) {
        if (token == "-bm")
          in >> m.displacementScale;
        else if (token == "-bb")
          in >> m.displacementBias;
        else
          name = token;
      }
      const auto image = resolve(path.parent_path(), fs::u8path(name));
      if (key == "map_Kd")
        m.colorMap = image;
      else if (key == "map_Pr")
        m.roughnessMap = image;
      else if (key == "map_Pm")
        m.metallicMap = image;
      else if (key == "norm")
        m.normalMap = image;
      else
        m.displacementMap = image;
    }
  }
  return result;
}
void validate(MeshSource &m) {
  require(!m.frames.empty() && !m.frames[0].empty() && !m.counts.empty(),
          "empty mesh " + m.source.u8string());
  size_t corners = 0;
  for (auto n : m.counts) {
    require(n >= 3 && n <= 65536, "invalid polygon size");
    corners += size_t(n);
  }
  require(corners == m.indices.size(), "polygon index count mismatch");
  for (auto i : m.indices)
    require(i >= 0 && size_t(i) < m.frames[0].size(),
            "position index out of bounds");
  for (const auto &p : m.frames[0])
    for (auto c : p)
      require(std::isfinite(c), "nonfinite position");
  if (m.uvIndices.size() != corners)
    m.uvIndices.clear();
  for (auto i : m.uvIndices)
    if (i < 0 || size_t(i) >= m.uvs.size()) {
      m.uvIndices.clear();
      break;
    }
  if (m.normalIndices.size() != corners)
    m.normalIndices.clear();
  for (auto i : m.normalIndices)
    if (i < 0 || size_t(i) >= m.normals.size()) {
      m.normalIndices.clear();
      break;
    }
  if (m.materials.size() != m.counts.size())
    m.materials.assign(m.counts.size(), 0);
  if (m.materialTable.empty())
    m.materialTable.push_back({});
  for (auto &i : m.materials)
    if (i >= m.materialTable.size())
      i = 0;
  for (const auto &c : m.creases)
    require(c.a >= 0 && c.b >= 0 && size_t(c.a) < m.frames[0].size() &&
                size_t(c.b) < m.frames[0].size() &&
                std::isfinite(c.sharpness) && c.sharpness >= 0,
            "invalid crease");
  for (const auto &c : m.corners)
    require(c.vertex >= 0 && size_t(c.vertex) < m.frames[0].size() &&
                std::isfinite(c.sharpness) && c.sharpness >= 0,
            "invalid corner");
}
MeshSource binary(const fs::path &path, bool materials = true,
                  bool siblingCache = false) {
  Binary b(path);
  b.scalar<uint64_t>(); // NVIDIA shape-cache source stamp.
  MeshSource m;
  m.source = path;
  m.frames.push_back(b.vector<Point>());
  m.normals = b.vector<Point>();
  m.uvs = b.vector<UV>();
  m.indices = b.vector<int>();
  m.uvIndices = b.vector<int>();
  m.normalIndices = b.vector<int>();
  m.counts = b.vector<int>();
  const auto tags = b.scalar<uint64_t>();
  require(tags < MaxElements, "invalid tag count");
  for (uint64_t i = 0; i < tags; ++i) {
    const auto name = b.string();
    const auto ints = b.vector<int>();
    const auto floats = b.vector<float>();
    const auto strings = b.scalar<uint64_t>();
    require(strings < MaxElements, "invalid tag strings");
    for (uint64_t s = 0; s < strings; ++s)
      b.string();
    tag(m, name, ints, floats);
  }
  const auto lib = b.string();
  const auto bindings = b.vector<uint16_t>();
  m.materials.assign(bindings.begin(), bindings.end());
  if (materials) {
    const auto library = resolve(path.parent_path(), fs::u8path(lib));
    // Bindings are cached as material indices, so a newer MTL can invalidate
    // them even when the OBJ itself has not changed.
    require(!siblingCache || library.empty() ||
                fs::last_write_time(library) <= fs::last_write_time(path),
            "material library is newer than the shape cache");
    m.materialTable = readMaterials(library);
  }
  validate(m);
  return m;
}
MeshSource obj(const fs::path &path, bool materials = true) {
  MeshSource m;
  m.source = path;
  m.frames.emplace_back();
  std::ifstream f(path);
  require(bool(f), "cannot open " + path.u8string());
  std::string line;
  std::vector<std::string> bindings;
  std::string binding;
  auto index = [](int value, size_t count) {
    return value < 0 ? int(count) + value : value - 1;
  };
  while (std::getline(f, line)) {
    // Most lines are numeric. Avoid constructing locale-aware streams
    // for every position and polygon of every animation frame.
    const char *p = line.c_str();
    while (*p == ' ' || *p == '\t')
      ++p;
    if (p[0] == 'v' &&
        (p[1] == ' ' || p[1] == '\t' || p[1] == 'n' || p[1] == 't')) {
      const char attribute = p[1];
      p += attribute == 'n' || attribute == 't' ? 2 : 1;
      auto number = [&]() {
        char *end = nullptr;
        const float value = std::strtof(p, &end);
        require(end != p, "invalid OBJ number");
        p = end;
        return value;
      };
      const float x = number(), y = number();
      if (attribute == 't')
        m.uvs.push_back({x, y});
      else {
        const float z = number();
        (attribute == 'n' ? m.normals : m.frames[0]).push_back({x, y, z});
      }
      continue;
    }
    if (p[0] == 'f' && (p[1] == ' ' || p[1] == '\t')) {
      ++p;
      int count = 0;
      const auto *end = line.c_str() + line.size();
      auto integer = [&]() {
        int value = 0;
        const auto parsed = std::from_chars(p, end, value);
        require(parsed.ec == std::errc(), "invalid OBJ index");
        p = parsed.ptr;
        return value;
      };
      while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r'))
          ++p;
        if (p == end || *p == '#')
          break;
        const int a = integer();
        int b = 0, c = 0;
        if (p < end && *p == '/') {
          ++p;
          if (p < end && *p != '/')
            b = integer();
          if (p < end && *p == '/') {
            ++p;
            if (p < end && *p != ' ' && *p != '\t' && *p != '\r')
              c = integer();
          }
        }
        m.indices.push_back(index(a, m.frames[0].size()));
        m.uvIndices.push_back(b ? index(b, m.uvs.size()) : -1);
        m.normalIndices.push_back(c ? index(c, m.normals.size()) : -1);
        ++count;
      }
      m.counts.push_back(count);
      bindings.push_back(binding);
      continue;
    }
    std::istringstream in(line);
    std::string key;
    in >> key;
    if (key == "v" || key == "vn") {
      Point p{};
      in >> p[0] >> p[1] >> p[2];
      (key == "v" ? m.frames[0] : m.normals).push_back(p);
    } else if (key == "vt") {
      UV uv{};
      in >> uv[0] >> uv[1];
      m.uvs.push_back(uv);
    } else if (key == "mtllib") {
      std::string name;
      in >> name;
      if (materials) {
        auto table =
            readMaterials(resolve(path.parent_path(), fs::u8path(name)));
        m.materialTable.insert(m.materialTable.end(), table.begin(),
                               table.end());
      }
    } else if (key == "usemtl")
      in >> binding;
    else if (key == "f") {
      std::string v;
      int count = 0;
      while (in >> v) {
        if (v[0] == '#')
          break;
        int a = 0, b = 0, c = 0;
        const auto slash = v.find('/');
        a = std::stoi(v);
        if (slash != std::string::npos) {
          const auto next = v.find('/', slash + 1);
          if (next > slash + 1)
            b = std::stoi(v.substr(slash + 1));
          if (next != std::string::npos && next + 1 < v.size())
            c = std::stoi(v.substr(next + 1));
        }
        m.indices.push_back(index(a, m.frames[0].size()));
        m.uvIndices.push_back(b ? index(b, m.uvs.size()) : -1);
        m.normalIndices.push_back(c ? index(c, m.normals.size()) : -1);
        ++count;
      }
      m.counts.push_back(count);
      bindings.push_back(binding);
    } else if (key == "t") {
      std::string name, sizes;
      in >> name >> sizes;
      int ni = 0, nf = 0, ns = 0;
      char sep;
      std::istringstream size(sizes);
      size >> ni >> sep >> nf >> sep >> ns;
      require(ni >= 0 && nf >= 0 && ns >= 0 && ni + nf + ns < 65536,
              "invalid OBJ tag");
      std::vector<int> ints(ni);
      std::vector<float> floats(nf);
      std::string ignored;
      for (auto &v : ints)
        in >> v;
      for (auto &v : floats)
        in >> v;
      for (int i = 0; i < ns; ++i)
        in >> ignored;
      tag(m, name, ints, floats);
    }
  }
  std::map<std::string, uint32_t> ids;
  for (uint32_t i = 0; i < m.materialTable.size(); ++i)
    ids[m.materialTable[i].name] = i;
  for (const auto &name : bindings)
    m.materials.push_back(ids.count(name) ? ids.at(name) : 0);
  validate(m);
  return m;
}
Matrix matrix(const glm::mat4 &m) {
  Matrix out{};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c)
      out[r * 4 + c] = m[c][r];
  return out;
}
glm::vec3 vec(const Json &j, const char *key, glm::vec3 fallback) {
  if (!j.contains(key))
    return fallback;
  const auto &v = j.at(key);
  if (v.is_number())
    return glm::vec3(v.get<float>());
  return {v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>()};
}
std::vector<SceneInstance> gltf(const fs::path &path) {
  const auto j = cluster::readJson(path);
  cluster::Source source{j, path.parent_path()};
  std::vector<SceneInstance> instances;
  std::map<int, std::shared_ptr<MeshSource>> meshes;
  std::function<void(int, glm::mat4)> visit = [&](int index, glm::mat4 parent) {
    const auto &node = j.at("nodes").at(index);
    glm::mat4 local(1);
    if (node.contains("matrix"))
      for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
          local[c][r] = node.at("matrix").at(c * 4 + r).get<float>();
    else {
      const auto t = vec(node, "translation", glm::vec3(0)),
                 s = vec(node, "scale", glm::vec3(1));
      glm::quat q(1, 0, 0, 0);
      if (node.contains("rotation")) {
        auto a = node.at("rotation");
        q = {a[3].get<float>(), a[0].get<float>(), a[1].get<float>(),
             a[2].get<float>()};
      }
      local = glm::translate(glm::mat4(1), t) * glm::mat4_cast(q) *
              glm::scale(glm::mat4(1), s);
    }
    const auto world = parent * local;
    if (node.contains("mesh")) {
      const int mi = node.at("mesh");
      auto &mesh = meshes[mi];
      if (!mesh) {
        mesh = std::make_shared<MeshSource>();
        mesh->source = path;
        mesh->bilinear = true;
        mesh->frames.emplace_back();
        for (const auto &p : j.at("meshes").at(mi).at("primitives")) {
          require(p.value("mode", 4) == 4,
                  "only triangle glTF primitives are supported");
          const auto &attr = p.at("attributes");
          auto positions = source.attributes(attr.at("POSITION"), 3);
          const int base = int(mesh->frames[0].size());
          for (const auto &p : positions)
            mesh->frames[0].push_back({p[0], p[1], p[2]});
          auto indices = p.contains("indices") ? source.indices(p.at("indices"))
                                               : std::vector<uint32_t>();
          if (indices.empty()) {
            indices.resize(positions.size());
            std::iota(indices.begin(), indices.end(), 0);
          }
          for (size_t i = 0; i < indices.size(); i += 3) {
            mesh->counts.push_back(3);
            mesh->materials.push_back(p.value("material", 0u));
            for (int k = 0; k < 3; ++k)
              mesh->indices.push_back(base + int(indices[i + k]));
          }
          auto uv = attr.contains("TEXCOORD_0")
                        ? source.attributes(attr.at("TEXCOORD_0"), 2)
                        : std::vector<std::array<float, 4>>(positions.size());
          const int ub = int(mesh->uvs.size());
          for (const auto &p : uv)
            mesh->uvs.push_back({p[0], p[1]});
          for (auto i : indices)
            mesh->uvIndices.push_back(ub + int(i));
          auto normal =
              attr.contains("NORMAL")
                  ? source.attributes(attr.at("NORMAL"), 3)
                  : std::vector<std::array<float, 4>>(positions.size());
          const int nb = int(mesh->normals.size());
          for (const auto &p : normal)
            mesh->normals.push_back({p[0], p[1], p[2]});
          for (auto i : indices)
            mesh->normalIndices.push_back(nb + int(i));
        }
        auto image = [&](const Json &binding) {
          if (!binding.contains("index"))
            return fs::path{};
          const auto &texture =
              j.at("textures").at(binding.at("index").get<size_t>());
          const auto &image =
              j.at("images").at(texture.at("source").get<size_t>());
          return resolve(path.parent_path(),
                         fs::u8path(image.at("uri").get<std::string>()));
        };
        for (const auto &m : j.value("materials", Json::array())) {
          SurfaceMaterial material;
          material.color = {1.f, 1.f, 1.f};
          material.flipV = false;
          const auto p = m.value("pbrMetallicRoughness", Json::object());
          if (p.contains("baseColorFactor")) {
            const auto c = p.at("baseColorFactor");
            material.color = {c[0], c[1], c[2]};
            material.opacity = c[3];
          }
          material.roughness = p.value("roughnessFactor", 1.f);
          material.metallic = p.value("metallicFactor", 1.f);
          material.name = m.value("name", "");
          material.colorMap =
              image(p.value("baseColorTexture", Json::object()));
          material.normalMap = image(m.value("normalTexture", Json::object()));
          material.roughnessMap = material.metallicMap =
              image(p.value("metallicRoughnessTexture", Json::object()));
          material.packedMetallicRoughness = !material.roughnessMap.empty();
          if (m.contains("emissiveFactor")) {
            const auto c = m.at("emissiveFactor");
            material.emission = {c[0], c[1], c[2]};
          }
          const auto extensions = m.value("extensions", Json::object());
          material.transmission =
              extensions.value("KHR_materials_transmission", Json::object())
                  .value("transmissionFactor", 0.f);
          material.ior = extensions.value("KHR_materials_ior", Json::object())
                             .value("ior", 1.5f);
          mesh->materialTable.push_back(material);
        }
        validate(*mesh);
      }
      instances.push_back({node.value("name", "mesh-" + std::to_string(index)),
                           mesh, matrix(world), 0});
    }
    for (const auto &child : node.value("children", Json::array()))
      visit(child.get<int>(), world);
  };
  const auto &scene = j.at("scenes").at(j.value("scene", 0));
  for (const auto &n : scene.at("nodes"))
    visit(n.get<int>(), glm::mat4(1));
  return instances;
}
MeshSource loadMesh(const fs::path &path, bool materials) {
  auto actual = path;
  if (!fs::is_regular_file(actual) && path.extension() == ".obj")
    actual.replace_extension(".bin");
  require(fs::is_regular_file(actual), "missing mesh " + path.u8string());
  if (actual.extension() == ".bin")
    return binary(actual, materials);
  auto cache = actual;
  cache.replace_extension(".bin");
  // NVIDIA shape-cache v6 stores the OBJ write-time plus its format version.
  // A sibling cache is optional: stale or damaged caches fall back to the OBJ.
  std::ifstream header(cache, std::ios::binary);
  uint64_t stamp = 0;
  if (header.read(reinterpret_cast<char *>(&stamp), sizeof(stamp)) &&
      stamp == uint64_t(fs::last_write_time(actual).time_since_epoch().count() +
                        6)) {
    try {
      auto mesh = binary(cache, materials, true);
      mesh.source = actual;
      return mesh;
    } catch (const std::exception &) {
      // The source remains authoritative, including on an incomplete cache.
    }
  }
  return obj(actual, materials);
}
} // namespace
MeshSource readMesh(const fs::path &path) { return loadMesh(path, true); }
std::vector<fs::path> sequenceFiles(const fs::path &path) {
  const auto text = path.u8string();
  std::smatch match;
  const std::regex pattern(R"(\[(\d+)-(\d+)\])");
  if (!std::regex_search(text, match, pattern))
    return {path};
  const int first = std::stoi(match[1]), last = std::stoi(match[2]);
  require(last >= first && last - first < 10000, "invalid animation range");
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
  require(padding >= 0, "cannot resolve first animation frame " + text);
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
SourceScene readScene(const fs::path &path) {
  const auto source = fs::absolute(path);
  SourceScene out;
  std::map<std::string, std::shared_ptr<MeshSource>> meshes;
  auto add = [&](const fs::path &p, const std::string &name,
                 const Matrix &transform, float offset) {
    if (p.extension() == ".gltf") {
      for (auto child : gltf(p)) {
        glm::mat4 a(1), b(1);
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 4; ++c) {
            a[c][r] = transform[r * 4 + c];
            b[c][r] = child.transform[r * 4 + c];
          }
        child.transform = matrix(a * b);
        out.instances.push_back(std::move(child));
      }
      return;
    }
    auto &mesh = meshes[p.u8string()];
    if (!mesh) {
      auto files = sequenceFiles(p);
      mesh = std::make_shared<MeshSource>(readMesh(files.front()));
      require(
          mesh->frames[0].size() * sizeof(Point) <=
              ((uint64_t(8) << 30) / files.size()),
          "animation control frames exceed the 8 GiB host preparation limit");
      for (size_t i = 1; i < files.size(); ++i) {
        // Animation imports control positions only after the first frame;
        // validate topology without repeatedly resolving the same MTL/maps.
        auto frame = loadMesh(files[i], false);
        require(frame.frames[0].size() == mesh->frames[0].size() &&
                    frame.counts == mesh->counts &&
                    frame.indices == mesh->indices,
                "animation changes topology: " + files[i].u8string());
        mesh->frames.push_back(std::move(frame.frames[0]));
      }
    }
    out.frameCount = std::max(out.frameCount, uint32_t(mesh->frames.size()));
    out.instances.push_back({name, mesh, transform, offset});
  };
  const Matrix identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  if (source.extension() == ".json") {
    std::ifstream f(source);
    Json j;
    f >> j;
    const auto settings = j.value("settings", Json::object());
    out.frameRate = settings.value("frame rate", 24.f);
    out.environment =
        resolve(source.parent_path(), fs::u8path(settings.value("envmap", "")));
    out.environmentRotation = settings.value("envmap rotation", 0.f);
    if (j.contains("view")) {
      const auto &v = j.at("view");
      out.eye = v.value("position", out.eye);
      out.target = v.value("lookat", out.target);
      out.up = v.value("up", out.up);
      out.fov = v.value("fov", 45.f);
    }
    const auto &models = j.at("models");
    for (const auto &node : j.at("graph")) {
      const int index = node.at("model");
      require(index >= 0 && size_t(index) < models.size(),
              "scene model index out of bounds");
      const auto e = glm::radians(vec(node, "euler", glm::vec3(0)));
      glm::mat4 rotation = glm::eulerAngleXYZ(e.x, e.y, e.z);
      if (node.contains("rotation")) {
        const auto &q = node.at("rotation");
        rotation = glm::mat4_cast(
            glm::quat(q.at(0).get<float>(), q.at(1).get<float>(),
                      q.at(2).get<float>(), q.at(3).get<float>()));
      }
      const auto transform =
          glm::translate(glm::mat4(1), vec(node, "translation", glm::vec3(0))) *
          rotation *
          glm::scale(glm::mat4(1), vec(node, "scaling", glm::vec3(1)));
      add(source.parent_path() /
              fs::u8path(models.at(index).get<std::string>()),
          node.value("name", "model-" + std::to_string(index)),
          matrix(transform),
          node.value("frame offset", node.value("frameoffset", 0.f)));
    }
  } else
    add(source, source.stem().u8string(), identity, 0);
  require(!out.instances.empty(), "scene contains no meshes");
  return out;
}
SourceScene instanceScene(const SourceScene &source,
                          const std::vector<InstancePlacement> &placements) {
  if (placements.empty()) return source;
  require(!source.instances.empty(), "Cannot instance an empty Mega Geometry asset");
  require(placements.size() <= 10000 / source.instances.size(),
          "Mega Geometry instance layout exceeds 10000 instances");
  SourceScene out = source;
  out.instances.clear();
  out.instances.reserve(source.instances.size() * placements.size());
  for (const auto &p : placements) {
    require(std::isfinite(p.frameOffset), "Nonfinite instance frame offset");
    for (float v : p.transform)
      require(std::isfinite(v), "Nonfinite instance transform");
    for (auto instance : source.instances) {
      Matrix m{};
      for (unsigned r = 0; r < 3; ++r) {
        for (unsigned c = 0; c < 3; ++c)
          for (unsigned k = 0; k < 3; ++k)
            m[r * 4 + c] += p.transform[r * 4 + k] * instance.transform[k * 4 + c];
        m[r * 4 + 3] = p.transform[r * 4 + 3];
        for (unsigned k = 0; k < 3; ++k)
          m[r * 4 + 3] += p.transform[r * 4 + k] * instance.transform[k * 4 + 3];
      }
      instance.transform = m;
      instance.frameOffset += p.frameOffset;
      require(std::isfinite(instance.frameOffset), "Instance frame offset overflow");
      for (float v : m) require(std::isfinite(v), "Instance transform overflow");
      out.instances.push_back(std::move(instance));
    }
  }
  return out;
}
} // namespace zeno::mega
