#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace zeno::cluster {
struct GasBuildItem {uint32_t placement{},clusters{},lifetime{},argument{};};
struct GasBuildSpan {uint32_t first{},count{},clusters{},maximum{},lifetime{};};
inline std::vector<GasBuildSpan> gasBuildSpans(std::vector<GasBuildItem>& items,
                                             uint32_t clusterLimit=65536,uint32_t gasLimit=128) {
    const auto band=[](uint32_t n) {uint32_t b=0;while(n>>=1)++b;return b;};
    // Separate slow-changing cuts from frequently rebuilt cuts, then keep
    // similar-sized GAS together. Limits bound damage from a bad prediction.
    std::sort(items.begin(),items.end(),[&](const auto& a,const auto& b) {
        if(a.lifetime!=b.lifetime)return a.lifetime<b.lifetime;
        const auto x=band(a.clusters),y=band(b.clusters);
        return x!=y?x<y:a.placement<b.placement;
    });
    std::vector<GasBuildSpan> spans;
    for(uint32_t i=0;i<items.size();++i) {
        const auto& item=items[i];
        if(spans.empty() || spans.back().lifetime!=item.lifetime || spans.back().count>=gasLimit ||
           uint64_t(spans.back().clusters)+item.clusters>clusterLimit)
            spans.push_back({i,0,0,0,item.lifetime});
        auto& span=spans.back();++span.count;span.clusters+=item.clusters;
        span.maximum=std::max(span.maximum,item.clusters);
    }
    return spans;
}
}
