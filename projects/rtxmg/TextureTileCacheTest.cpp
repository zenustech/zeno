#include "TextureTileCache.h"
#include <zstd.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs=std::filesystem;
using namespace zeno::cluster::texturecache;
static size_t checks=0;
static void require(bool pass,const char* text){++checks;if(!pass)throw std::runtime_error(text);}
template<class T>static void put(char* p,T v){std::memcpy(p,&v,sizeof(v));}
struct Fixture {Source info;std::vector<std::vector<char>> mips;};
static Fixture fixture(const fs::path& path,uint32_t format,uint32_t w,uint32_t h,bool packed,bool solid) {
    uint32_t count=1;for(auto n=std::max(w,h);n>1 && count<4;n>>=1)++count;
    Fixture f{{format,w,h,count,format==139?8u:16u},{}};
    std::vector<std::vector<char>> payload;uint32_t random=1979;
    for(uint32_t l=0;l<count;++l) {
        std::vector<char> data(size_t((std::max(1u,w>>l)+3)/4)*((std::max(1u,h>>l)+3)/4)*f.info.blockBytes);
        for(auto& byte:data){random^=random<<13;random^=random>>17;random^=random<<5;byte=solid?char(l+17):char(random);}
        f.mips.push_back(data);
        if(packed){std::vector<char> encoded(ZSTD_compressBound(data.size()));const auto n=ZSTD_compress(encoded.data(),encoded.size(),data.data(),data.size(),1);if(ZSTD_isError(n))throw std::runtime_error("Fixture compression failed");encoded.resize(n);payload.push_back(std::move(encoded));}
        else payload.push_back(std::move(data));
    }
    char header[80]{};const unsigned char magic[]={0xab,0x4b,0x54,0x58,0x20,0x32,0x30,0xbb,0x0d,0x0a,0x1a,0x0a};std::memcpy(header,magic,12);
    put(header+12,format);put(header+16,1u);put(header+20,w);put(header+24,h);put(header+36,1u);put(header+40,count);put(header+44,packed?2u:0u);
    std::ofstream out(path,std::ios::binary);out.write(header,sizeof(header));uint64_t offset=80+uint64_t(count)*24;
    for(uint32_t l=0;l<count;++l){const uint64_t index[]={offset,payload[l].size(),f.mips[l].size()};out.write(reinterpret_cast<const char*>(index),24);offset+=payload[l].size();}
    for(const auto& data:payload)out.write(data.data(),data.size());
    return f;
}
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("Specify a private test-output directory");
    const auto root=fs::absolute(argv[1]);fs::create_directories(root);
    const uint32_t dimensions[][2]={{1024,512},{260,132},{4,4},{1,1},{513,257},{512,1024}};
    for(uint32_t format:{139u,141u,145u,146u})for(const auto& dims:dimensions) {
        const auto source=root/(std::to_string(format)+"-"+std::to_string(dims[0])+".ktx2");
        const auto f=fixture(source,format,dims[0],dims[1],format%2,format==141);
        const auto info=inspect(source);require(info.width==f.info.width&&info.blockBytes==f.info.blockBytes,"Source inspection differs");
        std::vector<uint32_t> selected{0};if(info.levels>1)selected.push_back(info.levels-1);
        const auto baked=bake(source,root/"cache",selected);require(baked.fileBytes<=estimate(info,selected),"Cache exceeded raw-size estimate");
        auto reader=Reader::open(root/"cache",source,info);require(bool(reader),"Fresh cache rejected");
        if(format==139 && dims[0]==1024) {
            std::vector<std::unique_ptr<Reader>> many;
            for(int i=0;i<640;++i){many.push_back(Reader::open(root/"cache",source,info));require(bool(many.back()),"Cache metadata retained too many stdio streams");}
        }
        if(info.levels>2)require(!reader->contains(1),"Unbaked mip incorrectly considered resident");
        for(auto l:selected)for(uint32_t y=0;y<(std::max(1u,info.height>>l)+255)/256;++y)for(uint32_t x=0;x<(std::max(1u,info.width>>l)+255)/256;++x) {
            std::vector<char> actual(reader->tileBytes()),expected(reader->tileBytes(),0);reader->read(l,x,y,actual.data());
            const uint32_t bw=(std::max(1u,info.width>>l)+3)/4,bh=(std::max(1u,info.height>>l)+3)/4;
            for(uint32_t row=0;row<64;++row)for(uint32_t col=0;col<64;++col)
                if(x*64+col<bw&&y*64+row<bh)for(uint32_t b=0;b<info.blockBytes;++b)
                    expected[(size_t(row)*64+col)*info.blockBytes+b]=f.mips[l][(size_t(y*64+row)*bw+x*64+col)*info.blockBytes+b];
            require(actual==expected,"Cached BC blocks or edge padding changed");
        }
        std::vector<std::future<bool>> tasks;
        for(int i=0;i<8;++i)tasks.push_back(std::async(std::launch::async,[&]{std::vector<char> tile(reader->tileBytes());for(int n=0;n<8;++n)reader->read(0,0,0,tile.data());return true;}));
        for(auto& task:tasks)require(task.get(),"Concurrent cache read failed");
        const auto oldStamp=fs::last_write_time(source);fs::last_write_time(source,oldStamp+std::chrono::seconds(2));
        require(!Reader::open(root/"cache",source,info),"Stale source cache accepted");fs::last_write_time(source,oldStamp);
        auto wrong=info;wrong.format=0;require(!Reader::open(root/"cache",source,wrong),"Mismatched format accepted");
        reader.reset();const auto file=cachePath(root/"cache",source);
        {std::fstream bytes(file,std::ios::binary|std::ios::in|std::ios::out);bytes.seekg(80+uint64_t(info.levels)*16);uint64_t offset;bytes.read(reinterpret_cast<char*>(&offset),8);bytes.seekg(offset);char value;bytes.read(&value,1);value^=0x5a;bytes.seekp(offset);bytes.write(&value,1);}
        reader=Reader::open(root/"cache",source,info);require(bool(reader),"Payload corruption changed index validation");
        bool rejected=false;try{std::vector<char> tile(reader->tileBytes());reader->read(0,0,0,tile.data());}catch(const std::exception&){rejected=true;}
        require(rejected,"Corrupt tile payload was accepted");reader.reset();
        fs::resize_file(file,79);require(!Reader::open(root/"cache",source,info),"Truncated cache header accepted");
    }
    std::cout<<checks<<" texture tile cache checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
