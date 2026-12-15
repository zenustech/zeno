#include "HostTextureCache.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace zeno::cluster;
namespace {
unsigned checks=0;
void require(bool b,const char* why){++checks;if(!b)throw std::runtime_error(why);}
template<class F>bool waitUntil(F f){
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(!f()){if(std::chrono::steady_clock::now()>=until)return false;std::this_thread::yield();}return true;
}
char pattern(uint32_t x,uint32_t y,uint32_t byte){return char((x*31+y*73+byte*11+17)&255);}
std::vector<char> fixture(unsigned width,unsigned height,unsigned blockBytes){
    const auto w=(width+3)/4,h=(height+3)/4;std::vector<char> v(size_t(w)*h*blockBytes);
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned b=0;b<blockBytes;++b)
        v[(size_t(y)*w+x)*blockBytes+b]=pattern(x,y,b);
    return v;
}
bool correct(const HostTileKey& k,const BcMipView& m,const std::vector<char>& tile){
    for(unsigned y=0;y<k.height/4;++y)for(unsigned x=0;x<k.width/4;++x)for(unsigned b=0;b<k.blockBytes;++b){
        const auto gx=k.x*(k.width/4)+x,gy=k.y*(k.height/4)+y;
        const auto wanted=gx<(m.width+3)/4&&gy<(m.height+3)/4?pattern(gx,gy,b):char(0);
        if(tile[(size_t(y)*(k.width/4)+x)*k.blockBytes+b]!=wanted)return false;
    }return true;
}
void blocks(){
    auto usage=std::make_shared<HostCacheUsage>();HostBlockCache cache(65536,usage,true);
    std::atomic<unsigned> fills{0};auto fill=[&](char* p){++fills;std::memset(p,27,65536);};
    {auto a=cache.get("A",65536,fill);require(a.data()[1024]==27,"Decoded block changed");}
    {auto a=cache.get("A",65536,fill);require(fills==1,"Resident block was decoded again");}
    std::optional<HostBlockCache::Lease> held(cache.get("A",65536,fill));
    auto waiter=std::async(std::launch::async,[&]{auto b=cache.get("B",65536,fill);return b.data()[0];});
    const auto waiting=waitUntil([&]{return cache.stats().spaceWaits!=0;});held.reset();
    if(waiter.wait_for(std::chrono::seconds(3))!=std::future_status::ready){
        std::cerr<<"Busy workspace did not wake on lease release\n";std::_Exit(1);
    }
    require(waiter.get()==27&&waiting,"Workspace test did not exercise a busy lease");
    {auto a=cache.get("A",65536,fill);require(fills==3&&cache.stats().reloads==1,"Evicted workspace was not tracked/reloaded");
        bool rejected=false;try{cache.clear();}catch(const std::logic_error&){rejected=true;}
        require(rejected,"Cleared a live workspace lease");}
    cache.clear();require(usage->bytes==0,"Workspace clear leaked accounting");
    bool failed=false;try{cache.get("failure",32768,[](char*){throw std::runtime_error("injected IO failure");});}
    catch(const std::runtime_error&){failed=true;}
    require(failed&&usage->bytes==0,"Failed fill retained a reservation");
    {auto retry=cache.get("failure",32768,[](char* p){std::memset(p,19,32768);});require(retry.data()[0]==19,"Failed key could not be retried");}
    bool oversized=false;try{cache.get("large",65537,[](char*){});}catch(const std::runtime_error&){oversized=true;}
    require(oversized,"Oversized decoded block was accepted");cache.clear();

    std::promise<void> began,release;auto gate=release.get_future().share();fills=0;
    auto sharedFill=[&](char* p){if(++fills==1)began.set_value();gate.wait();std::memset(p,37,65536);};
    auto first=std::async(std::launch::async,[&]{auto a=cache.get("shared",65536,sharedFill);return a.data()[16384];});
    began.get_future().wait();std::vector<std::future<char>> readers;
    for(int i=0;i<7;++i)readers.push_back(std::async(std::launch::async,[&]{auto a=cache.get("shared",65536,sharedFill);return a.data()[16384];}));
    const auto shared=waitUntil([&]{return cache.stats().sharedWaits>=7;});release.set_value();
    require(first.get()==37,"First shared decode failed");
    for(auto& f:readers)require(f.get()==37,"Overlapping request saw incomplete data");
    require(shared&&fills==1,"Overlapping requests decoded a mip more than once");
    cache.clear();require(usage->bytes==0&&usage->peak<=65536,"Workspace exceeded its payload limit");

    std::optional<HostBlockCache::Lease> survivor;
    {auto temporary=std::make_unique<HostBlockCache>(16,usage);survivor.emplace(temporary->get("live",16,[](char* p){p[0]=71;}));}
    require(survivor->data()[0]==71&&usage->bytes==16,"Lease did not preserve its cache state");
    survivor.reset();require(usage->bytes==0,"Last lease retained its decoded allocation");

    {auto busy=cache.get("trim",65536,fill);require(cache.trimCapacity(32768)==65536,"Shrinking workspace evicted an active lease");}
    require(cache.trimCapacity(32768)==32768&&usage->bytes==0,"Idle workspace did not yield borrowed capacity");
    cache.setCapacity(65536);
    std::promise<void> badStarted,allowFailure;auto failureGate=allowFailure.get_future().share();
    auto bad=std::async(std::launch::async,[&]{try{cache.get("retry-shared",65536,[&](char*){badStarted.set_value();failureGate.wait();throw std::runtime_error("read failure");});return false;}catch(const std::runtime_error&){return true;}});
    badStarted.get_future().wait();const auto prior=cache.stats().sharedWaits;
    auto good=std::async(std::launch::async,[&]{auto lease=cache.get("retry-shared",65536,fill);return lease.data()[0];});
    const auto waited=waitUntil([&]{return cache.stats().sharedWaits>prior;});allowFailure.set_value();
    if(good.wait_for(std::chrono::seconds(3))!=std::future_status::ready){std::cerr<<"Failed decode stranded its waiters\n";std::_Exit(1);}
    require(bad.get()&&good.get()==27&&waited,"A failed shared decode did not wake/retry its waiter");
    cache.clear();
}
void edges(){
    for(auto blockBytes:{8u,16u})for(auto shape:{std::pair{1u,1u},std::pair{17u,9u},std::pair{1025u,513u}}){
        auto usage=std::make_shared<HostCacheUsage>();HostTileCache cache(4u<<20,usage);
        auto source=fixture(shape.first,shape.second,blockBytes);BcMipView view{source.data(),source.size(),shape.first,shape.second,blockBytes};
        const unsigned width=blockBytes==8?512u:256u,height=256u;
        for(auto xy:{std::pair{0u,0u},std::pair{shape.first/width,shape.second/height}}){
            HostTileKey key{1,0,xy.first,xy.second,width,height,blockBytes};std::vector<char> tile(size_t(width/4)*(height/4)*blockBytes,99);
            cache.fill(key,view,tile.data());require(correct(key,view,tile),"BC edge tile/padding changed");
            std::fill(tile.begin(),tile.end(),99);require(cache.read(key,tile.data())&&correct(key,view,tile),"Cached BC bytes changed");
        }
        require(usage->bytes==cache.stats().bytes&&usage->peak<=4u<<20,"Tile payload accounting exceeded its limit");
        cache.clear();require(usage->bytes==0,"Tile clear retained payloads");
    }
}
void policy(){
    constexpr unsigned Side=256,TileBytes=65536;
    auto usage=std::make_shared<HostCacheUsage>();HostTileCache cache(4u<<20,usage);
    auto source=fixture(2048,2048,16);BcMipView view{source.data(),source.size(),2048,2048,16};
    HostTileKey key{7,0,2,2,Side,Side,16};std::vector<char> result(TileBytes);
    cache.fill(key,view,result.data());auto neighbor=key;neighbor.x=3;neighbor.y=3;
    require(cache.read(neighbor,result.data())&&correct(neighbor,view,result),"Valid neighbor was not retained");
    require(cache.stats().prefetchHits==1,"Neighbor reuse was not counted");
    auto other=key;other.image++;require(!cache.read(other,result.data()),"Different images aliased in the tile cache");
    other=key;other.level++;require(!cache.read(other,result.data()),"Different mip levels aliased in the tile cache");
    other=key;other.width*=2;require(!cache.read(other,result.data()),"Different hardware tile dimensions aliased");
    cache.setCapacity(5u<<20);require(cache.read(key,result.data()),"Growing the tile pool discarded resident data");
    std::fill(source.begin(),source.end(),0);require(cache.read(key,result.data())&&correct(key,view,result),"Tile cache retained an alias to a whole mip");
    cache.clear();source=fixture(2048,2048,16);view.data=source.data();
    cache.setCapacity(32*TileBytes);
    for(unsigned i=0;i<32;++i){key.x=i%8;key.y=i/8;cache.fill(key,view,result.data());}
    for(unsigned i=0;i<32;++i){key.x=i%8;key.y=i/8;require(cache.read(key,result.data()),"Neighbor population evicted a demand tile");}
    key.x=0;key.y=0;cache.read(key,result.data());cache.read(key,result.data());
    for(unsigned i=32;i<64;++i){auto scan=key;scan.x=i%8;scan.y=i/8;cache.fill(scan,view,result.data());}
    require(cache.read(key,result.data()),"A one-use scan displaced a reused tile");
    auto stats=cache.stats();require(stats.bytes<=32*TileBytes&&stats.neighborBytes<=4*TileBytes,"Neighbor cache exceeded its quota");
    require(stats.evictions>0&&stats.prefetchSkipped>0,"Pressure policy was not exercised");
    cache.clear();cache.setCapacity(0);cache.fill(key,view,result.data());
    require(correct(key,view,result)&&cache.stats().bytes==0,"Zero tile budget broke direct delivery");
}
void mixed(){
    auto usage=std::make_shared<HostCacheUsage>();HostBlockCache workspace(4u<<20,usage);HostTileCache tiles(2u<<20,usage);
    auto source=fixture(2048,2048,16);std::atomic<unsigned> decodes{0};std::atomic<bool> corrupt{false};
    std::vector<std::future<void>> workers;
    for(unsigned t=0;t<4;++t)workers.push_back(std::async(std::launch::async,[&,t]{
        for(unsigned i=0;i<100;++i){
            const unsigned n=(i*17+t*7)%64;HostTileKey key{1,0,n%8,n/8,256,256,16};std::vector<char> out(65536);
            if(!tiles.read(key,out.data())){
                auto mip=workspace.get("mip",source.size(),[&](char* p){++decodes;std::memcpy(p,source.data(),source.size());});
                tiles.fill(key,{mip.data(),mip.size(),2048,2048,16},out.data());
            }
            if(!correct(key,{source.data(),source.size(),2048,2048,16},out))corrupt=true;
        }
    }));
    for(auto& f:workers)f.get();require(!corrupt,"Concurrent cache pressure corrupted BC data");
    require(decodes==1,"Neighboring/concurrent tile requests repeated a resident mip decode");
    require(usage->bytes==workspace.stats().bytes+tiles.stats().bytes&&usage->peak<=6u<<20,"Combined workspace/tile limit was exceeded");
    workspace.clear();tiles.clear();require(usage->bytes==0,"Combined clear leaked accounting");
}
}
int main()try{blocks();edges();policy();mixed();std::cout<<checks<<" host texture cache checks passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"Host texture cache check failed: "<<e.what()<<'\n';return 1;}
