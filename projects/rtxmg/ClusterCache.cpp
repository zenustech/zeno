#include "ClusterCache.h"
#include "ClusterRtxmg.h"
#include <meshoptimizer.h>
#include <rapidjson/document.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <zstd.h>

namespace zeno::cluster {
namespace {
struct PackedVertex {float position[3];int16_t normal[2];};
static_assert(sizeof(PackedVertex)==16);
void packNormal(int16_t* out,const float* n){
    for(int i=0;i<3;++i)if(!std::isfinite(n[i]))throw std::runtime_error("Non-finite cluster normal");
    const float length=std::abs(n[0])+std::abs(n[1])+std::abs(n[2]);
    if(!std::isfinite(length))throw std::runtime_error("Invalid cluster normal magnitude");
    if(length==0){out[0]=out[1]=INT16_MIN;return;}
    float x=n[0]/length,y=n[1]/length;
    if(n[2]<0){const float oldX=x;x=std::copysign(1.f-std::abs(y),oldX);y=std::copysign(1.f-std::abs(oldX),y);}
    out[0]=int16_t(std::lround(std::clamp(x,-1.f,1.f)*32767.f));
    out[1]=int16_t(std::lround(std::clamp(y,-1.f,1.f)*32767.f));
}
void unpackNormal(float* out,const int16_t* n){
    if(n[0]==INT16_MIN&&n[1]==INT16_MIN){out[0]=out[1]=out[2]=0;return;}
    if(n[0]==INT16_MIN||n[1]==INT16_MIN)throw std::runtime_error("Invalid packed cluster normal");
    float x=float(n[0])/32767.f,y=float(n[1])/32767.f,z=1.f-std::abs(x)-std::abs(y);
    const float t=std::clamp(-z,0.f,1.f);x-=std::copysign(t,x);y-=std::copysign(t,y);
    const float length=std::sqrt(x*x+y*y+z*z);out[0]=x/length;out[1]=y/length;out[2]=z/length;
}
}
struct PageReadWorkspace::Decoder {
    ZSTD_DCtx* context=ZSTD_createDCtx();
    Decoder(){if(!context)throw std::bad_alloc();}
    ~Decoder(){ZSTD_freeDCtx(context);}
};
PageReadWorkspace::PageReadWorkspace()=default;
PageReadWorkspace::~PageReadWorkspace()=default;
PageReadWorkspace::PageReadWorkspace(PageReadWorkspace&&) noexcept=default;
PageReadWorkspace& PageReadWorkspace::operator=(PageReadWorkspace&&) noexcept=default;
nlohmann::json readJson(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open cluster metadata: " + path.string());
    nlohmann::json value; stream >> value; return value;
}
void writeJson(const std::filesystem::path& path, const nlohmann::json& value) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << value.dump() << '\n';
    if (!stream) throw std::runtime_error("Cannot write cluster metadata: " + path.string());
}
namespace {
// A large scene contains millions of groups and tens of millions of refinement
// indices. Use a per-mesh arena so the temporary JSON tree is freed in bulk.
Geometry loadMeshMetadata(const std::filesystem::path& path, const std::filesystem::path& directory) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("Cannot open cluster metadata: " + path.string());
    const std::streamoff size = stream.tellg();
    if (size < 0 || uint64_t(size) > std::string().max_size())
        throw std::runtime_error("Cannot size cluster metadata: " + path.string());
    std::string text(static_cast<size_t>(size), '\0');
    if (!stream.seekg(0).read(text.data(), size))
        throw std::runtime_error("Cannot read cluster metadata: " + path.string());
    rapidjson::Document mesh;
    mesh.Parse<rapidjson::kParseFullPrecisionFlag | rapidjson::kParseValidateEncodingFlag |
               rapidjson::kParseIterativeFlag>(text.data(), text.size());
    if (mesh.HasParseError() || !mesh.IsObject() || text.find('\0') != std::string::npos)
        throw std::runtime_error("Invalid cluster mesh metadata: " + path.string());
    using Value = rapidjson::Value;
    const auto field = [&](const Value& object, const char* key, auto type) -> const Value& {
        if (object.IsObject()) {
            const auto it = object.FindMember(key);
            if (it != object.MemberEnd() && (it->value.*type)()) return it->value;
        }
        throw std::runtime_error("Invalid cluster mesh field " + std::string(key) + " in " + path.string());
    };
    if (field(mesh, "version", &Value::IsUint).GetUint() != CacheVersion)
        throw std::runtime_error("Cluster mesh version mismatch");
    Geometry geometry;
    geometry.rtxmgShard = mesh.HasMember("format") && field(mesh, "format", &Value::IsString) == "rtxmg.shard.v19";
    geometry.hasAttributes = geometry.rtxmgShard ||
        (mesh.HasMember("attributes") && field(mesh, "attributes", &Value::IsBool).GetBool());
    const auto& pages = field(mesh, "pages", &Value::IsString);
    geometry.pages = directory / std::string(pages.GetString(), pages.GetStringLength());
    if (geometry.rtxmgShard)
        validateRtxmgShard(geometry.pages, field(mesh, "sourceHash", &Value::IsUint64).GetUint64(),
                           field(mesh, "configHash", &Value::IsUint64).GetUint64());
    const auto fileBytes = std::filesystem::file_size(geometry.pages);
    if (geometry.rtxmgShard && field(mesh, "pageBytes", &Value::IsUint64).GetUint64() != fileBytes)
        throw std::runtime_error("RTXMG shard size changed; regenerate the scene index");
    const auto groups = field(mesh, "groups", &Value::IsArray).GetArray();
    geometry.groups.reserve(groups.Size());
    for (const auto& group : groups) {
        Group g;
        g.offset = field(group, "offset", &Value::IsUint64).GetUint64();
        g.bytes = field(group, "bytes", &Value::IsUint64).GetUint64();
        if (g.offset > fileBytes || g.bytes > fileBytes - g.offset || g.bytes < sizeof(PageHeader))
            throw std::runtime_error("Cluster group file range is invalid");
        g.vertices = field(group, "vertices", &Value::IsUint).GetUint();
        g.triangles = field(group, "triangles", &Value::IsUint).GetUint();
        g.depth = field(group, "depth", &Value::IsUint).GetUint();
        const auto bounds = field(group, "bounds", &Value::IsArray).GetArray();
        if (bounds.Size() != g.bounds.size()) throw std::runtime_error("Invalid cluster bounds");
        for (unsigned i = 0; i < bounds.Size(); ++i) {
            if (!bounds[i].IsNumber()) throw std::runtime_error("Invalid cluster bounds");
            g.bounds[i] = static_cast<float>(bounds[i].GetDouble());
            if (!std::isfinite(g.bounds[i])) throw std::runtime_error("Invalid cluster bounds");
        }
        const auto refined = field(group, "refined", &Value::IsArray).GetArray();
        g.refined.reserve(refined.Size());
        for (const auto& child : refined) {
            if (!child.IsInt() || child.GetInt() < -1 || child.GetInt() >= int64_t(geometry.groups.size()))
                throw std::runtime_error("Invalid or cyclic LOD refinement");
            g.refined.push_back(child.GetInt());
        }
        geometry.groups.push_back(std::move(g));
    }
    for (const auto& root : field(mesh, "roots", &Value::IsArray).GetArray()) {
        if (!root.IsUint() || root.GetUint() >= geometry.groups.size()) throw std::runtime_error("Invalid LOD root");
        geometry.roots.push_back(root.GetUint());
    }
    return geometry;
}
}
Asset loadAsset(const std::filesystem::path& manifest) {
    const auto meta = readJson(manifest);
    if (meta.value("schema", "") != "zeno.rtxmg.asset" || meta.value("version", 0u) != CacheVersion)
        throw std::runtime_error("Unsupported prebaked cluster asset schema");
    Asset asset; asset.manifest = std::filesystem::absolute(manifest);
    const auto& meshes=meta.at("meshes");
    if(!meshes.is_array())throw std::runtime_error("Cluster meshes must be an array");
    asset.geometries.resize(meshes.size());
    const auto directory = asset.manifest.parent_path();
    const auto loadGeometry = [&](size_t index) {
        const auto file = meshes.at(index).at("metadata").get<std::string>();
        asset.geometries[index] = loadMeshMetadata(directory / file, directory);
    };
    // Mesh files are independent. Preserve their manifest order while parsing
    // a bounded number concurrently; all original validation stays per mesh.
    const auto workers=std::min<size_t>({meshes.size(),8,std::max(1u,std::thread::hardware_concurrency())});
    std::atomic<size_t> next{0};std::atomic<bool> failed{false};
    std::mutex errorMutex;std::exception_ptr error;
    const auto read=[&] {
        try {
            while(!failed.load(std::memory_order_relaxed)) {
                const auto index=next.fetch_add(1,std::memory_order_relaxed);
                if(index>=meshes.size())break;
                loadGeometry(index);
            }
        } catch(...) {
            std::lock_guard<std::mutex> lock(errorMutex);
            if(!error)error=std::current_exception();
            failed.store(true,std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> threads;threads.reserve(workers?workers-1:0);
    for(size_t i=1;i<workers;++i) {
        try{threads.emplace_back(read);}catch(const std::system_error&){break;}
    }
    read();for(auto& thread:threads)thread.join();if(error)std::rethrow_exception(error);
    for (const auto& node : meta.at("nodes")) {
        Placement p; p.geometry = node.at("mesh").get<uint32_t>(); p.sourceNode = node.at("sourceNode").get<uint32_t>();
        p.transform = node.at("matrix").get<std::array<float, 16>>();
        if (p.geometry >= asset.geometries.size()) throw std::runtime_error("Invalid cluster placement");
        for (float v : p.transform) if (!std::isfinite(v)) throw std::runtime_error("Invalid placement transform");
        asset.placements.push_back(p);
    }
    return asset;
}
uint64_t writePage(std::ostream& stream, const Page& page) {
    // Preserve positions exactly; store unit normals as signed 16-bit octahedral
    // coordinates rather than duplicating three full floats per cluster vertex.
    std::vector<PackedVertex> packed(page.vertices.size());
    for(size_t i=0;i<packed.size();++i){std::memcpy(packed[i].position,page.vertices[i].position,12);packNormal(packed[i].normal,page.vertices[i].normal);}
    std::vector<uint8_t> encoded(meshopt_encodeVertexBufferBound(packed.size(), sizeof(PackedVertex)));
    const auto count = meshopt_encodeVertexBuffer(encoded.data(), encoded.size(), packed.data(), packed.size(), sizeof(PackedVertex));
    if (!count || count > UINT32_MAX) throw std::runtime_error("Cluster vertex encoding failed");
    PageHeader h{PageMagic, 3, uint32_t(page.clusters.size()), uint32_t(page.vertices.size()),
                 uint32_t(page.indices.size()), uint32_t(count)};
    const size_t clusterBytes=page.clusters.size()*sizeof(Cluster);
    const bool attributes = !page.attributes.empty();
    if(attributes && (page.attributes.size()!=page.vertices.size() || page.materials.size()!=page.indices.size()/3))
        throw std::runtime_error("Cluster attribute count mismatch");
    const size_t attributeBytes=attributes?page.attributes.size()*sizeof(zeno_cluster_device::ShadingVertex):0;
    const size_t materialBytes=attributes?page.materials.size()*sizeof(uint16_t):0;
    std::vector<uint8_t> body(clusterBytes+count+page.indices.size()+attributeBytes+materialBytes);
    std::memcpy(body.data(),page.clusters.data(),clusterBytes);
    std::memcpy(body.data()+clusterBytes,encoded.data(),count);
    std::memcpy(body.data()+clusterBytes+count,page.indices.data(),page.indices.size());
    if(attributes) {
        std::memcpy(body.data()+clusterBytes+count+page.indices.size(),page.attributes.data(),attributeBytes);
        std::memcpy(body.data()+clusterBytes+count+page.indices.size()+attributeBytes,page.materials.data(),materialBytes);
    }
    std::vector<uint8_t> compressed(ZSTD_compressBound(body.size()));
    const auto compressedBytes=ZSTD_compress(compressed.data(),compressed.size(),body.data(),body.size(),1);
    if(ZSTD_isError(compressedBytes))throw std::runtime_error("Cluster page compression failed");
    // Attribute pages are always framed, including incompressible ones.
    if(attributes || compressedBytes<body.size()) {
        h.version=attributes?5:4;compressed.resize(compressedBytes);body=std::move(compressed);
    }
    stream.write(reinterpret_cast<const char*>(&h), sizeof(h));
    stream.write(reinterpret_cast<const char*>(body.data()),body.size());
    if (!stream) throw std::runtime_error("Cluster page write failed");
    return sizeof(h)+body.size();
}
Page readPage(const Geometry& geometry, uint32_t group) {
    std::ifstream stream(geometry.pages, std::ios::binary);
    return readPage(geometry,group,stream);
}
Page readPage(const Geometry& geometry,uint32_t group,std::istream& stream){
    Page page;PageReadWorkspace workspace;readPage(geometry,group,stream,page,workspace);return page;
}
void readPage(const Geometry& geometry,uint32_t group,std::istream& stream,Page& p,PageReadWorkspace& workspace){
    if(geometry.rtxmgShard){readRtxmgPage(geometry,group,stream,p,workspace.body);return;}
    p.nativeAttributes.clear();
    p.packedUVs.clear();
    const auto& meta = geometry.groups.at(group);
    stream.clear();
    stream.seekg(meta.offset);
    PageHeader h{}; stream.read(reinterpret_cast<char*>(&h), sizeof(h));
    const bool attributes=h.version==5;
    const uint64_t attributeBytes=attributes?uint64_t(h.vertexCount)*sizeof(zeno_cluster_device::ShadingVertex):0;
    const uint64_t materialBytes=attributes?uint64_t(h.indexBytes)/3*sizeof(uint16_t):0;
    const uint64_t bytes = sizeof(h) + uint64_t(h.clusterCount) * sizeof(Cluster) + h.encodedVertexBytes + h.indexBytes+attributeBytes+materialBytes;
    const bool compressed=h.version==2||h.version==4||attributes;
    if (!stream || h.magic != PageMagic || h.version<1 || h.version>5 ||
        (!compressed && bytes != meta.bytes) || bytes>4u*1024u*1024u ||
        (compressed && (meta.bytes<=sizeof(h) || (!attributes && meta.bytes>=bytes))) ||
        h.clusterCount != meta.refined.size() || h.vertexCount != meta.vertices || h.indexBytes != uint64_t(meta.triangles) * 3 ||
        !h.clusterCount || !h.vertexCount || !h.encodedVertexBytes ||
        h.clusterCount > 256 || h.vertexCount > h.clusterCount * MaxVertices)
        throw std::runtime_error("Invalid cluster page header");
    p.clusters.resize(h.clusterCount); p.vertices.resize(h.vertexCount); p.indices.resize(h.indexBytes);
    p.attributes.resize(attributes?h.vertexCount:0);p.materials.resize(attributes?h.indexBytes/3:0);
    p.normalEncoding=h.version>=3?zeno_cluster_device::OctSnorm16:zeno_cluster_device::FloatNormal;
    p.packedNormals.resize(h.version>=3?h.vertexCount:0);
    auto& body=workspace.body;body.resize(bytes-sizeof(h));
    if(compressed) {
        auto& compressed=workspace.compressed;compressed.resize(meta.bytes-sizeof(h));
        stream.read(reinterpret_cast<char*>(compressed.data()),compressed.size());
        if(!workspace.decoder)workspace.decoder=std::make_unique<PageReadWorkspace::Decoder>();
        const auto decoded=ZSTD_decompressDCtx(workspace.decoder->context,body.data(),body.size(),compressed.data(),compressed.size());
        if(ZSTD_isError(decoded)||decoded!=body.size())throw std::runtime_error("Cluster page decompression failed");
    }else stream.read(reinterpret_cast<char*>(body.data()),body.size());
    const size_t clusterBytes=p.clusters.size()*sizeof(Cluster);
    std::memcpy(p.clusters.data(),body.data(),clusterBytes);
    std::memcpy(p.indices.data(),body.data()+clusterBytes+h.encodedVertexBytes,p.indices.size());
    if(attributes) {
        const auto* data=body.data()+clusterBytes+h.encodedVertexBytes+h.indexBytes;
        std::memcpy(p.attributes.data(),data,attributeBytes);
        std::memcpy(p.materials.data(),data+attributeBytes,materialBytes);
        for(const auto& a:p.attributes) for(float uv:a.uv)
            if(!std::isfinite(uv)) throw std::runtime_error("Non-finite cluster UV");
    }
    if(h.version>=3){
        auto& packed=workspace.packed;packed.resize(size_t(h.vertexCount)*sizeof(PackedVertex));
        if(!stream||meshopt_decodeVertexBuffer(packed.data(),h.vertexCount,sizeof(PackedVertex),body.data()+clusterBytes,h.encodedVertexBytes))
            throw std::runtime_error("Cluster page decode failed");
        for(size_t i=0;i<h.vertexCount;++i){PackedVertex v;std::memcpy(&v,packed.data()+i*sizeof(v),sizeof(v));std::memcpy(p.vertices[i].position,v.position,12);unpackNormal(p.vertices[i].normal,v.normal);std::memcpy(&p.packedNormals[i],v.normal,4);}
    }else if (!stream || meshopt_decodeVertexBuffer(p.vertices.data(), p.vertices.size(), sizeof(Vertex), body.data()+clusterBytes,h.encodedVertexBytes))
        throw std::runtime_error("Cluster page decode failed");
    for (size_t i = 0; i < p.clusters.size(); ++i) {
        const auto& c = p.clusters[i];
        if (!c.vertexCount || c.vertexCount > MaxVertices || !c.triangleCount || c.triangleCount > MaxTriangles ||
            uint64_t(c.vertexOffset) + c.vertexCount > p.vertices.size() || uint64_t(c.indexOffset) + c.triangleCount * 3 > p.indices.size() ||
            c.refined != meta.refined[i]) throw std::runtime_error("Invalid cluster page geometry range");
        for (size_t j = c.indexOffset; j < c.indexOffset + c.triangleCount * 3; ++j)
            if (p.indices[j] >= c.vertexCount) throw std::runtime_error("Cluster triangle index out of range");
    }
    for (const auto& v : p.vertices) {
        for (float x : v.position) if (!std::isfinite(x)) throw std::runtime_error("Non-finite cluster vertex");
        for (float x : v.normal) if (!std::isfinite(x)) throw std::runtime_error("Non-finite cluster normal");
    }
}
}
