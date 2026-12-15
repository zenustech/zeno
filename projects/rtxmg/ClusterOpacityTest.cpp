#include "ClusterOpacity.h"
#include <iostream>
#include <stdexcept>

int main(){
    using namespace zeno::cluster;
    unsigned int checks=0;
    auto require=[&](bool ok){++checks;if(!ok)throw std::runtime_error("Opaque shadow policy check failed");};
    for(bool alpha:{false,true})for(bool sided:{false,true})for(float transmission:{0.f,.5f,1.f})
        require(opaqueShadowCandidate(alpha,sided,transmission)==(!alpha&&(sided||transmission==0.f)));
    OpaqueSlotPolicy policy(3);
    require(!policy.opaque(0,0));require(!policy.opaque(4,0));
    policy.add(0,{1,1,0});policy.add(0,{1,0,1});
    require(policy.opaque(0,0));require(!policy.opaque(0,1));require(!policy.opaque(0,2));
    policy.add(0,{1});require(policy.opaque(0,0));require(!policy.opaque(0,1));
    policy.add(1,{});policy.add(1,{1});require(!policy.opaque(1,0));
    policy.add(2,{1,1});policy.add(2,{});require(!policy.opaque(2,0));require(!policy.opaque(2,1));
    std::cout<<checks<<" opaque shadow policy checks passed\n";
}
