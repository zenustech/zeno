#include "TextureUploadSchedule.h"
#include <iostream>
#include <stdexcept>
using namespace zeno::cluster;
int main()try {
    unsigned checks=0;
    auto require=[&](bool ok){++checks;if(!ok)throw std::runtime_error("Texture upload scheduling check failed");};
    TextureUploadPriorities p;
    const uint64_t keys[]={ (1ull<<63)|(600ull<<32)|(0xffffffffu-123u),
        (1ull<<63)|(100ull<<32)|(0xffffffffu-7u), (3ull<<32)|(0xffffffffu-80u),0};
    p.update(keys,4);
    require(p.score(123,false)>p.score(7,false));require(p.score(7,false)>p.score(80,false));
    require(p.score(80,false)>p.score(81,false));require(p.score(81,false)==0);
    require(p.score(81,true)>p.score(123,false));
    p.update(nullptr,0);require(p.score(123,false)==0&&p.count==0);
    require(textureReclaimPages(0)==1);require(textureReclaimPages(1)==1);
    require(textureReclaimPages(65536)==1);require(textureReclaimPages(65537)==2);
    require(textureReclaimPages(4u<<20)==64);
    std::array<uint64_t,256> many{};
    for(unsigned i=0;i<many.size();++i)many[i]=(1ull<<63)|(1000ull<<32)|(0xffffffffu-i);
    p.update(many.data(),many.size());require(p.count==128);require(p.score(127,false)>0);require(p.score(128,false)==0);
    for(double headroom:{.1,.5,1.,2.,8.})for(bool moving:{false,true})for(bool geometry:{false,true})for(bool primary:{false,true}) {
        const auto window=textureServiceWindow(8.,headroom,moving,geometry,primary);
        require(window>=.5&&window<=8.);
        require(!moving||window<=2.);require(moving||primary||!geometry||window<=1.);
        require(textureServiceWindow(.25,headroom,moving,geometry,primary)<=.25);
    }
    std::cout<<checks<<" texture upload scheduling checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
