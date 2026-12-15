#include "DecodedGeometryCache.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace zeno::cluster;
namespace {
unsigned checks=0;
void require(bool pass,const char* message){++checks;if(!pass)throw std::runtime_error(message);}
template<class T>bool equal(const std::vector<T>& a,const std::vector<T>& b) {
    return a.size()==b.size() && (a.empty()||!std::memcmp(a.data(),b.data(),a.size()*sizeof(T)));
}
bool equal(const Page& a,const Page& b) {
    return equal(a.clusters,b.clusters)&&equal(a.vertices,b.vertices)&&equal(a.indices,b.indices)&&
        equal(a.attributes,b.attributes)&&equal(a.materials,b.materials);
}
Page fixture(unsigned seed,bool attributes) {
    Page p;p.clusters.resize(3+seed%7);p.vertices.resize(23+seed*3);p.indices.resize((17+seed*5)*3);
    for(size_t i=0;i<p.clusters.size();++i)p.clusters[i]={uint32_t(i*3),uint32_t(i*9),3,3,-1};
    for(size_t i=0;i<p.vertices.size();++i)for(int a=0;a<3;++a){p.vertices[i].position[a]=float(i*3+a+seed);p.vertices[i].normal[a]=float(a==int(i%3));}
    for(size_t i=0;i<p.indices.size();++i)p.indices[i]=uint8_t((i+seed)%p.vertices.size());
    if(attributes) {
        p.attributes.resize(p.vertices.size());p.materials.resize(p.indices.size()/3);
        for(size_t i=0;i<p.attributes.size();++i)p.attributes[i]={{float(i)/7,float(i)/13},uint32_t(i)^0xc0000000u};
        for(size_t i=0;i<p.materials.size();++i)p.materials[i]=uint16_t(i%11);
    }
    return p;
}
Group metadata(const Page& p) {
    Group g;g.vertices=uint32_t(p.vertices.size());g.triangles=uint32_t(p.indices.size()/3);g.refined.resize(p.clusters.size(),-1);return g;
}
void synthetic() {
    for(bool attributes:{false,true})for(unsigned seed=0;seed<24;++seed) {
        const auto expected=fixture(seed,attributes);const auto g=metadata(expected);Page page;
        const auto bytes=DecodedGeometryCache::pageBytes(g,attributes);
        DecodedGeometryCache cache(bytes*2);unsigned fills=0;
        const auto fill=[&](Page& p){++fills;p=expected;};
        require(!cache.read(1,g,attributes,page,fill),"first read was a hit");require(equal(page,expected),"miss changed data");
        const auto capacity=page.vertices.capacity();page=fixture(seed+1,!attributes);
        require(cache.read(1,g,attributes,page,fill),"second read missed");require(equal(page,expected),"hit changed data");
        require(fills==1,"hit decoded again");require(page.vertices.capacity()>=capacity,"hit discarded reusable storage");
        auto stats=cache.stats();require(stats.blocks.bytes==bytes&&stats.blocks.peak<=bytes*2,"payload budget");
        require(stats.restoredBytes==bytes&&stats.storedBytes==bytes,"copy byte accounting");
        for(uint32_t id=2;id<10;++id)cache.read(id,g,attributes,page,fill);
        require(cache.stats().blocks.evictions>0,"pressure did not evict");
        require(!cache.read(1,g,attributes,page,fill),"evicted page was retained");require(equal(page,expected),"reload changed data");
        require(cache.stats().blocks.peak<=bytes*2,"pressure exceeded budget");
        DecodedGeometryCache small(bytes-1),disabled(0);
        require(!small.read(1,g,attributes,page,fill)&&small.stats().blocks.bytes==0,"oversized page did not bypass");
        require(!disabled.read(1,g,attributes,page,fill)&&disabled.stats().bypasses==1,"disabled cache did not bypass");
    }
    const auto p=fixture(3,true);const auto g=metadata(p);const auto bytes=DecodedGeometryCache::pageBytes(g,true);
    DecodedGeometryCache failed(bytes);Page output;
    bool threw=false;try{failed.read(1,g,true,output,[](Page&){throw std::runtime_error("expected");});}catch(const std::runtime_error&){threw=true;}
    require(threw,"failure swallowed");
    require(failed.stats().blocks.bytes==0,"failed fill retained bytes");
    require(!failed.read(1,g,true,output,[&](Page& out){out=p;}),"failed fill poisoned key");
    require(equal(output,p),"retry mismatch");
    DecodedGeometryCache shared(bytes);std::atomic<unsigned> fills{0},errors{0};std::vector<std::thread> readers;
    for(unsigned i=0;i<8;++i)readers.emplace_back([&]{
        Page out;try{shared.read(1,g,true,out,[&](Page& out){++fills;std::this_thread::sleep_for(std::chrono::milliseconds(2));out=p;});if(!equal(out,p))++errors;}
        catch(...){++errors;}
    });
    for(auto& t:readers)t.join();
    require(!errors&&fills==1,"concurrent fills were not shared");require(shared.stats().blocks.hits==7,"shared hit accounting");
    DecodedGeometryCache admission(bytes*2);unsigned decoded=0;
    const auto fill=[&](Page& out){++decoded;out=p;};
    require(!admission.read(1,g,true,output,fill,false),"blocked fill reported a hit");
    require(admission.stats().blocks.bytes==0&&decoded==1,"blocked fill allocated cache payload");
    admission.read(1,g,true,output,fill);
    require(admission.read(1,g,true,output,fill,false),"pressure prevented an existing cache hit");
    require(decoded==2&&equal(output,p),"pressure cache hit changed data or decoded again");
    DecodedGeometryCache reuseOnly(bytes*2,16);unsigned reads=0;
    const auto repeatFill=[&](Page& out){++reads;out=p;};
    require(!reuseOnly.read(1,g,true,output,repeatFill),"first touch admitted as hit");
    require(reuseOnly.stats().blocks.bytes==0,"cold scan entered reuse cache");
    require(!reuseOnly.read(1,g,true,output,repeatFill),"second touch incorrectly reported a hit");
    require(reuseOnly.stats().blocks.bytes==bytes,"second touch not admitted");
    require(reuseOnly.read(1,g,true,output,repeatFill,false),"reused page unavailable during texture pressure");
    require(reads==2&&equal(output,p),"reuse admission changed decoded bytes");
}
void actual(const std::filesystem::path& path,bool benchmark) {
    auto asset=loadAsset(path);DecodedGeometryCache cache(64ull<<20);PageReadWorkspace workspace;uint32_t id=0;
    double decodeMs=0,restoreMs=0;uint64_t restoredBytes=0;
    for(size_t geometry:std::vector<size_t>{0,std::min<size_t>(470,asset.geometries.size()-1),asset.geometries.size()-1}) {
        const auto& g=asset.geometries[geometry];std::ifstream input(g.pages,std::ios::binary);
        for(size_t i:std::vector<size_t>{0,g.groups.size()/2,g.groups.size()-1}) {
            ++id;Page expected,restored;unsigned fills=0;
            const auto fill=[&](Page& p){++fills;readPage(g,uint32_t(i),input,p,workspace);};
            cache.read(id,g.groups[i],g.hasAttributes,expected,fill);
            require(cache.read(id,g.groups[i],g.hasAttributes,restored,fill),"source page did not hit");
            require(fills==1&&equal(expected,restored),"source page roundtrip mismatch");
            if(benchmark) {
                Page direct=expected;const auto begin=std::chrono::steady_clock::now();
                for(int pass=0;pass<64;++pass)readPage(g,uint32_t(i),input,direct,workspace);
                decodeMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                require(equal(direct,expected),"warm decoder changed source bytes");
                const auto beginHit=std::chrono::steady_clock::now();
                for(int pass=0;pass<64;++pass)cache.read(id,g.groups[i],g.hasAttributes,restored,fill);
                restoreMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-beginHit).count();
                restoredBytes+=64*DecodedGeometryCache::pageBytes(g.groups[i],g.hasAttributes);
                require(equal(restored,expected),"warm cached source bytes changed");
            }
        }
    }
    if(benchmark)std::cout<<"Warm source read/decode="<<decodeMs<<" ms; RAM restore="<<restoreMs
                          <<" ms; restoredBytes="<<restoredBytes<<"; source pages="<<id<<" x64\n";
}
}
int main(int argc,char** argv)try {
    synthetic();if(argc>1)actual(std::filesystem::u8path(argv[1]),argc>2&&std::string(argv[2])=="--bench");
    std::cout<<checks<<" decoded geometry cache checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
