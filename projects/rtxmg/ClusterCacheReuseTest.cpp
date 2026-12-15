#include "ClusterCache.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>

using namespace zeno::cluster;
namespace {
unsigned checks=0;
void require(bool value){++checks;if(!value)throw std::runtime_error("Cache reuse check failed");}
template<class T>bool equal(const std::vector<T>& a,const std::vector<T>& b){return a.size()==b.size()&&(a.empty()||std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0);}
void compare(const Page& a,const Page& b){require(equal(a.clusters,b.clusters));require(equal(a.vertices,b.vertices));require(equal(a.indices,b.indices));require(equal(a.attributes,b.attributes));require(equal(a.materials,b.materials));}
Page triangleFan(unsigned count,bool attributes){
    Page p;p.clusters.push_back({0,0,uint16_t(count),uint16_t(count-2),-1});
    for(unsigned i=0;i<count;++i){
        Vertex v{};v.position[0]=std::sin(float(i));v.position[1]=std::cos(float(i));v.normal[2]=1;p.vertices.push_back(v);
        if(attributes)p.attributes.push_back({{float(i)/count,.25f},0xc0000000u+i});
    }
    for(unsigned i=1;i+1<count;++i){p.indices.insert(p.indices.end(),{0,uint8_t(i),uint8_t(i+1)});if(attributes)p.materials.push_back(uint16_t(i%7));}
    return p;
}
struct Encoded {Geometry geometry;std::string bytes;Page expected;};
Encoded encode(Page p){
    std::ostringstream stream(std::ios::binary);const auto bytes=writePage(stream,p);
    Group group;group.bytes=bytes;group.vertices=uint32_t(p.vertices.size());group.triangles=uint32_t(p.indices.size()/3);group.refined={-1};
    Geometry geometry;geometry.groups.push_back(group);geometry.hasAttributes=!p.attributes.empty();
    return {std::move(geometry),stream.str(),std::move(p)};
}
Encoded nativeTriangle(bool uv){
    const uint32_t vp=64,uvp=104,ip=uv?128:100;
    std::string bytes(ip+3,'\0');
    auto put=[&](size_t offset,const auto& value){std::memcpy(bytes.data()+offset,&value,sizeof(value));};
    put(8,1u<<16);put(32,2u<<8);put(36,uv?4u:0u);put(40,vp-32);put(44,ip-32);put(48,int32_t(-1));
    Page p;p.clusters.push_back({0,0,3,1,-1});
    for(unsigned i=0;i<3;++i){
        Vertex v{};v.position[0]=i==1?1.f:0.f;v.position[1]=i==2?1.f:0.f;v.normal[2]=1;
        for(unsigned j=0;j<3;++j)put(vp+i*12+j*4,v.position[j]);
        p.vertices.push_back(v);zeno_cluster_device::ShadingVertex a{};
        if(uv){a.uv[0]=float(i)*.5f;a.uv[1]=.25f;a.tangent=0x40000000u;put(uvp+i*8,a.uv[0]);put(uvp+i*8+4,a.uv[1]);}
        p.attributes.push_back(a);bytes[ip+i]=char(i);p.indices.push_back(uint8_t(i));
    }
    p.materials={0};Group group;group.bytes=bytes.size();group.vertices=3;group.triangles=1;group.refined={-1};
    Geometry geometry;geometry.rtxmgShard=true;geometry.groups.push_back(group);return {std::move(geometry),std::move(bytes),std::move(p)};
}
void synthetic(){
    auto large=encode(triangleFan(128,true)),small=encode(triangleFan(3,false)),medium=encode(triangleFan(16,true));
    auto nativeUv=nativeTriangle(true),nativePlain=nativeTriangle(false);
    Page p;PageReadWorkspace workspace;
    auto read=[&](const Encoded& e){std::istringstream s(e.bytes,std::ios::binary);readPage(e.geometry,0,s,p,workspace);compare(p,e.expected);};
    read(large);
    const auto* vertices=p.vertices.data();const auto* attributes=p.attributes.data();
    const auto vertexCapacity=p.vertices.capacity(),attributeCapacity=p.attributes.capacity();
    for(unsigned i=0;i<200;++i){read(small);require(p.attributes.empty()&&p.materials.empty());read(medium);read(nativeUv);read(nativePlain);read(large);
        require(p.vertices.data()==vertices&&p.attributes.data()==attributes);require(p.vertices.capacity()==vertexCapacity&&p.attributes.capacity()==attributeCapacity);}
    bool rejected=false;
    try{std::istringstream truncated(large.bytes.substr(0,large.bytes.size()-1),std::ios::binary);readPage(large.geometry,0,truncated,p,workspace);}catch(const std::exception&){rejected=true;}
    require(rejected);read(large);
    PageReadWorkspace moved=std::move(workspace);
    std::istringstream stream(large.bytes,std::ios::binary);readPage(large.geometry,0,stream,p,moved);compare(p,large.expected);
}
template<class T>void serialize(std::ostream& f,const std::vector<T>& v){uint64_t size=v.size();f.write(reinterpret_cast<const char*>(&size),8);if(size)f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));}
void references(const char* manifest,const char* directory){
    auto asset=loadAsset(manifest);std::filesystem::path root(directory);std::ifstream index(root/"index.txt");require(bool(index));
    size_t geometry,group,number,count=0;Page page;PageReadWorkspace workspace;
    while(index>>geometry>>group>>number){
        const auto& source=asset.geometries.at(geometry);std::ifstream stream(source.pages,std::ios::binary);
        readPage(source,uint32_t(group),stream,page,workspace);std::ostringstream bytes(std::ios::binary);
        serialize(bytes,page.clusters);serialize(bytes,page.vertices);serialize(bytes,page.indices);serialize(bytes,page.attributes);serialize(bytes,page.materials);
        std::ifstream file(root/(std::to_string(number)+".page"),std::ios::binary);
        std::string original((std::istreambuf_iterator<char>(file)),{});require(bool(file));require(original==bytes.str());++count;
    }
    require(count>0);std::cout<<count<<" real cache pages match pre-change decoded bytes\n";
}
}
int main(int argc,char**argv)try {
    synthetic();if(argc==3)references(argv[1],argv[2]);else require(argc==1);
    std::cout<<"Cache decode reuse: "<<checks<<" checks passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
