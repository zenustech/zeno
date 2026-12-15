#include "TextureFeedback.h"
#include "TextureResidency.h"
#include "TextureMaterialSet.h"
// Exercise the exact read-only probe used by the embedded production sampler.
#include ZENO_TEXTURE_FOOTPRINT_HEADER
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
using namespace zeno::cluster;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void require(bool value,const char* why){if(!value)throw std::runtime_error(why);}
__global__ void compareFallback(const demandLoading::TextureSampler* sampler,unsigned* resident,unsigned* failures) {
#if __CUDA_ARCH__ >= 600
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=4096)return;
    const float u=float(int((i*17)%2049)-512)/512.f,v=float(int((i*31)%2049)-512)/512.f;
    const unsigned first=i%10,last=sampler->desc.numMipLevels-1;unsigned oldLevel=255,newLevel=255;
    for(unsigned l=first;l<=last;++l)if(demandLoading::requestTexFootprint2DLod(*sampler,nullptr,resident,u,v,float(l))){oldLevel=l;break;}
    const auto lower=zeno_cluster_device::residentMipLowerBound(*sampler,resident,u,v,first,last);
    for(unsigned l=lower;l<=last;++l)if(demandLoading::requestTexFootprint2DLod(*sampler,nullptr,resident,u,v,float(l))){newLevel=l;break;}
    if(oldLevel!=newLevel)atomicAdd(failures,1u);
#endif
}
int main() try {
    constexpr unsigned int Words=8;
    unsigned int *r,*p,*resident,*prediction,*recent,*issued,*counts;
    auto allocate=[](unsigned int*& v,unsigned n){check(cudaMallocManaged(&v,n*sizeof(unsigned)));std::fill_n(v,n,0u);};
    allocate(r,Words);allocate(p,Words+1);allocate(resident,Words);allocate(prediction,Words);
    allocate(recent,4*Words);allocate(issued,Words);allocate(counts,TextureFeedbackCounters);
    TextureFeedbackHints h{prediction,recent,issued,counts,0,32,100,1,0,8};
    auto step=[&](bool priority=true){check(hintTextureRequests(r,p,resident,Words,priority,h,0));check(cudaDeviceSynchronize());};
    auto clear=[&]{std::fill_n(r,Words,0u);std::fill_n(p,Words+1,0u);};
    p[1]=1;r[1]=3;resident[1]=3;step();
    require(r[1]==3,"Dropped resident secondary reference");
    clear();h.frame=1;p[1]=2;r[1]=2;step();
    require(r[1]==3&&counts[1]==1,"Recent resident primary was not retained");
    clear();h.frame=2;h.prefetchPages=2;p[1]=2;r[1]=2;prediction[3]=7u<<4;step();
    require(counts[3]==2&&counts[6]==2,"Speculative admission was not bounded to two pages");
    require((issued[3]&(issued[3]-1))!=0,"Did not record issued pages");
    clear();h.frame=3;h.requestPages=1;p[4]=1u<<22;r[1]=2;r[6]=1u<<8;step();
    require(counts[3]==0&&counts[1]==0,"Speculation/retention competed with missing primary");
    require((r[4]&(1u<<22))&&r[6]==0&&r[1]==2,"Primary-priority merge lost references");
    clear();h.frame=4;p[4]=1u<<22;r[6]=1u<<8;step(false);
    require(r[6]&&(r[4]&(1u<<22)),"Secondary admission turn changed");
    clear();h.frame=5;h.prefetchPages=0;p[1]=2;r[1]=2;step();
    require(counts[3]==0&&counts[6]==2,"Zero admission capacity still speculated");
    clear();h.frame=6;p[3]=1u<<4;r[3]=p[3];resident[3]=p[3];step();
    require(counts[4]==1&&!(issued[3]&(1u<<4)),"Useful prefetch was not retired exactly once");
    clear();h.frame=64;p[3]=1u<<4;r[3]=p[3];step();
    require(counts[4]==1&&counts[5]==1&&issued[3]==0,"Unused speculation did not expire");
    clear();h.frame=65;h.poolPages=2;h.requestPages=8;h.prefetchPages=2;p[1]=3;r[1]=3;r[6]=1u<<8;step();
    require(counts[3]==0&&r[6],"Hot pool admitted speculation or dropped secondary requests");
    clear();h.frame=66;h.poolPages=4;resident[2]=1;p[1]=1;r[1]=1;step();
    require(counts[0]==4&&counts[10]==1&&counts[3]==2,"Full physical LRU cache blocked a small active working set");
    clear();h.frame=67;h.requestPages=2;p[4]=1u<<22;r[1]=1;prediction[5]=3;step();
    require(counts[9]==1&&counts[3]==1&&(r[4]&(1u<<22)),"Speculation consumed a primary admission slot");
    clear();h.frame=68;h.prefetchPages=0;p[3]=issued[3];p[5]=issued[5];step();
    require(counts[11]>=2&&issued[3]==0&&issued[5]==0,"Late predictions were incorrectly counted as useful");
    using namespace zeno_cluster_device;
    TextureDemand* importance{};unsigned long long *keysIn{},*keysOut{};void* scratch{};
    check(cudaMallocManaged(&importance,TextureDemandSlots*sizeof(TextureDemand)));
    check(cudaMalloc(&keysIn,TextureDemandSlots*sizeof(unsigned long long)));
    check(cudaMalloc(&keysOut,TextureDemandSlots*sizeof(unsigned long long)));
    const auto scratchBytes=textureImportanceScratchBytes();check(cudaMalloc(&scratch,scratchBytes));
    auto rank=[&](unsigned capacity,unsigned pending=0) {
        check(prioritizeTextureRequests(r,p,resident,Words,true,0));
        check(rankTextureRequests(r,p,resident,Words,32,capacity,pending,importance,keysIn,keysOut,counts,scratch,scratchBytes,0));
        check(cudaDeviceSynchronize());
    };
    std::fill_n(importance,TextureDemandSlots,TextureDemand{});clear();std::fill_n(resident,Words,0u);
    for(unsigned i=0;i<4;++i){const unsigned page=96+i;importance[i]={page+1,16u>>i,0};p[page/32]|=1u<<(page%32);}
    importance[4]={161,0,30};resident[1]=4;r[1]=4;
    rank(4);
    require(r[3]==7 && r[5]==1 && r[1]==4,"Coverage ranking lost resident references or parent quota");
    clear();for(unsigned i=0;i<4;++i)p[3]|=1u<<i;rank(4,128);
    require(r[3]==15 && r[5]==1,"Pending requests starved the next ranked cohort");
    clear();r[6]=1;rank(4);
    require(r[6]==1 && r[5]==0,"Parent hints changed a primary-complete frame");
    std::fill_n(importance,TextureDemandSlots,TextureDemand{});clear();p[3]=8;rank(4);
    require(r[3]==8,"Unscored small primary demand was dropped");

    demandLoading::TextureSampler* sampler{};
    check(cudaMallocManaged(&sampler,sizeof(*sampler)));*sampler={};
    sampler->width=sampler->height=512;sampler->startPage=64;sampler->numPages=22;sampler->mipTailFirstLevel=3;
    sampler->desc.numMipLevels=4;sampler->desc.isSparseTexture=1;sampler->desc.logTileWidth=sampler->desc.logTileHeight=7;
    sampler->mipLevelSizes[0]={6,4,4};sampler->mipLevelSizes[1]={2,2,2};sampler->mipLevelSizes[2]={1,1,1};sampler->mipLevelSizes[3]={0,1,1};
    sampler->width=511;
    require(textureCenterPage(*sampler,.5f,.5f,0)==InvalidTexturePage,"NPOT texture used an aligned-grid hint");
    sampler->width=512;sampler->desc.wrapMode0=CU_TR_ADDRESS_MODE_MIRROR;
    require(textureCenterPage(*sampler,1.3f,.5f,0)==textureCenterPage(*sampler,.7f,.5f,0),"Mirror center hint did not reflect the coordinate");
    require(textureCenterPage(*sampler,-.3f,.5f,0)==textureCenterPage(*sampler,.3f,.5f,0),"Negative mirror center hint did not reflect the coordinate");
    sampler->desc.wrapMode0=CU_TR_ADDRESS_MODE_WRAP;sampler->desc.numMipLevels=10;
    for(unsigned pattern=0;pattern<96;++pattern) {
        sampler->width=pattern&1?1024:512;sampler->height=512;
        sampler->desc.wrapMode0=pattern&2?CU_TR_ADDRESS_MODE_CLAMP:CU_TR_ADDRESS_MODE_WRAP;
        sampler->desc.wrapMode1=pattern&4?CU_TR_ADDRESS_MODE_CLAMP:CU_TR_ADDRESS_MODE_WRAP;
        unsigned offset=1;
        for(int l=2;l>=0;--l) {
            const unsigned w=std::max(1u,(sampler->width>>l)/128),h=std::max(1u,(sampler->height>>l)/128);
            sampler->mipLevelSizes[l]={offset,static_cast<unsigned short>(w),static_cast<unsigned short>(h)};offset+=w*h;
        }
        sampler->numPages=offset;std::fill_n(resident,Words,0u);resident[0]=1u<<3;
        unsigned random=pattern+1;
        for(unsigned page=64;page<64+offset;++page){random=random*1664525u+1013904223u;if(random&0x80000000u)resident[page/32]|=1u<<(page%32);}
        counts[0]=0;
        compareFallback<<<16,256>>>(sampler,resident,counts);check(cudaDeviceSynchronize());
        require(counts[0]==0,"MinMip skipped a full-footprint resident fallback");
    }
    TextureBinding a,b;a.id=0;b.id=1;a.width=b.width=512;
    require(sameTextureCoordinates(a,b),"Compatible material maps were separated");
    b.transform[2]=.5f;require(!sameTextureCoordinates(a,b),"Different UV transforms shared feedback");b.transform[2]=0;
    b.width=1024;require(!sameTextureCoordinates(a,b),"Different mip grids shared feedback");b.width=512;
    b.flip=1;require(!sameTextureCoordinates(a,b),"Different orientation shared feedback");b.flip=0;
    b.id=-1;require(!sameTextureCoordinates(a,b),"Missing material map joined a feedback set");
    for(void* v:std::array<void*,5>{importance,keysIn,keysOut,scratch,sampler})check(cudaFree(v));
    for(auto v:{r,p,resident,prediction,recent,issued,counts})check(cudaFree(v));
    std::cout<<"Texture feedback/material checks and 393216 fallback equivalence cases passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
