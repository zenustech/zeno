#include "../../zenovis/xinxinoptix/ClusterTextureHistory.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    unsigned int checks=0;
    auto require=[&](bool condition){++checks;if(!condition)throw std::runtime_error("Texture history check failed");};
    unsigned int state=0;
    // Ordinary static accumulation is unchanged before saturation. Camera
    // and geometry resets take priority; saturation must not wrap to zero.
    for(unsigned int frame=0;frame<10000;++frame)
        require(clusterMaterial::textureHistory(state,frame,false)==frame);
    require(clusterMaterial::textureHistory(state,0,false)==0);
    require(clusterMaterial::textureHistory(state,1,false)==1);
    for(unsigned int frame=2;frame<10000;++frame)
        require(clusterMaterial::textureHistory(state,frame,true)<=15);
    // Old coarse color must decay below 2 percent within 64 fine samples.
    // This would remain above 99 percent with 10,000-sample global history.
    double coarseWeight=1.;
    for(unsigned int frame=10000;frame<10064;++frame) {
        const auto h=clusterMaterial::textureHistory(state,frame,false);
        coarseWeight*=double(h)/(h+1.);
    }
    require(coarseWeight<.02);
    // A settled pixel returns to growing accumulation. A different pixel's
    // misses cannot change its state or prevent it from converging.
    const auto previous=state&0x00ffffffu;
    require(clusterMaterial::textureHistory(state,20000,false)==previous);
    require(clusterMaterial::textureHistory(state,3,false)==3);
    require(clusterMaterial::textureHistory(state,0,true)==0);
    state=0x00ffffffu;
    require(clusterMaterial::textureHistory(state,0xffffffffu,false)==0x00ffffffu);
    require(state==0x00ffffffu);
    std::cout<<checks<<" texture history checks passed\n";
}
