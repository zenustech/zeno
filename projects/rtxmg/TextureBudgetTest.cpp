#include "TextureBudget.h"
#include "AllocatorBudget.h"
#include <iostream>
#include <stdexcept>
using namespace zeno::cluster;
constexpr uint64_t MiB=1ull<<20,GiB=1ull<<30;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main() try {
    TextureBudgetPolicy p{4096*MiB,64*MiB};
    require(p.initial(12*GiB,24*GiB)==4*GiB,"Healthy card lost its configured allowance");
    const auto deficit=(p.reserve(24*GiB,0)-128*MiB+64*MiB-1)/(64*MiB)*(64*MiB);
    const auto target=4*GiB-deficit;
    require(p.update(128*MiB,24*GiB,0)==4*GiB,"Single low-memory sample resized the pool");
    require(p.pressured,"Pressure did not disable speculative requests immediately");
    require(p.update(128*MiB,24*GiB,0)==target,"Motion pressure did not lower the asynchronous target");
    require(p.update(128*MiB,24*GiB,0)==target,"Target changed without another pair of samples");
    auto low=p.limit;
    for(int i=0;i<2;++i)require(p.update(8*GiB,24*GiB,0)==low,"Recovery had no hysteresis");
    require(p.update(8*GiB,24*GiB,0)==low+512*MiB,"Healthy pool did not recover by a bounded step");
    require(!p.pressured,"Pressure flag did not recover");
    for(unsigned i=0;i<6;++i)p.update(8*GiB,24*GiB,0);
    require(p.limit==4*GiB,"Healthy pool did not restore its ceiling");
    TextureBudgetPolicy pending{4*GiB,64*MiB,3*GiB};
    const auto headroom=pending.reserve(24*GiB,0)-512*MiB;
    pending.update(headroom,24*GiB,0,4*GiB);
    require(pending.update(headroom,24*GiB,0,4*GiB)==3*GiB,"In-flight retirement was charged twice");
    using zeno::gpu_memory::deviceHeadroom;
    require(deviceHeadroom(8*GiB,20*GiB,20*GiB-128*MiB)==128*MiB,"CUDA free hid Windows process pressure");
    require(deviceHeadroom(128*MiB,20*GiB,8*GiB)==128*MiB,"Process budget hid CUDA pressure");
    require(deviceHeadroom(8*GiB,20*GiB,21*GiB)==0,"Over-budget usage underflowed headroom");
    require(deviceHeadroom(8*GiB)==8*GiB,"Unavailable DXGI did not retain CUDA fallback");
    require(p.reserve(12*GiB,4*GiB)==12*GiB/20+2*GiB,"Build reserve was not bounded");
    require(p.initial(100*MiB,12*GiB)==256*MiB,"Pressure floor is incorrect");
    for(int i=0;i<8;++i)require(p.update(0,12*GiB,2*GiB)==256*MiB,"Pool shrank below minimum");
    TextureBudgetPolicy small{32*MiB,16*MiB};
    require(small.initial(0,12*GiB)==32*MiB,"Small configured ceiling exceeded");
    TextureBudgetPolicy odd{3008*MiB,64*MiB};
    require(odd.initial(8*GiB,12*GiB)==3008*MiB,"Non-power-of-two budget rejected");
    std::cout<<"Texture budget pressure, reserve, hysteresis and ceiling checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
