#include "ClusterGasBatch.h"
#include <iostream>
#include <random>
#include <stdexcept>
#include <set>
using namespace zeno::cluster;
static unsigned checks=0;
static void require(bool ok) {++checks;if(!ok)throw std::runtime_error("GAS batch partition failed");}
int main() try {
    std::mt19937 rng(1927);
    std::vector<GasBuildItem> empty;
    require(gasBuildSpans(empty).empty());
    for(unsigned trial=0;trial<128;++trial) {
        std::vector<GasBuildItem> items;
        for(uint32_t i=0;i<1024;++i)items.push_back({i,1+rng()%100000,rng()%2,1023-i});
        const auto original=items;const auto spans=gasBuildSpans(items);
        std::set<uint32_t> seen;uint32_t cursor=0;
        for(const auto& span:spans) {
            require(span.first==cursor && span.count>0 && span.count<=128);
            uint64_t total=0;uint32_t maximum=0;
            for(uint32_t i=span.first;i<span.first+span.count;++i) {
                const auto& item=items.at(i);require(seen.insert(item.placement).second);
                require(item.clusters==original.at(item.placement).clusters && item.lifetime==span.lifetime);
                require(item.argument==original.at(item.placement).argument);
                total+=item.clusters;maximum=std::max(maximum,item.clusters);
            }
            require(total==span.clusters && maximum==span.maximum);
            require(span.count==1 || total<=65536);cursor+=span.count;
        }
        require(cursor==items.size() && seen.size()==original.size());
        auto again=original;gasBuildSpans(again);
        for(size_t i=0;i<again.size();++i)require(again[i].placement==items[i].placement);
    }
    std::cout<<checks<<" GAS batch coverage, lifetime, bounds and determinism checks passed\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
