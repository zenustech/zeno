#include "CompletedTextureUpload.h"
#include "TextureMemoryRetirement.h"
#include <OptiXToolkit/DemandLoading/DemandLoader.h>
#include <OptiXToolkit/DemandLoading/DemandTexture.h>
#include <OptiXToolkit/DemandLoading/TextureSampler.h>
#include <OptiXToolkit/DemandLoading/Paging.h>
#include <OptiXToolkit/DemandLoading/Ticket.h>
#include <OptiXToolkit/ImageSource/ImageSource.h>
#include <OptiXToolkit/ImageSource/TextureInfo.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <cstdlib>
using namespace zeno::cluster;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Image: imageSource::ImageSourceBase {
    imageSource::TextureInfo info{1024,1024,CU_AD_FORMAT_FLOAT,4,11,true,true};
    void open(imageSource::TextureInfo* out) override{if(out)*out=info;}
    void close() override{}
    bool isOpen() const override{return true;}
    const imageSource::TextureInfo& getInfo() const override{return info;}
    CUmemorytype getFillType() const override{return CU_MEMORYTYPE_HOST;}
    bool readTile(char* dest,unsigned level,const imageSource::Tile& tile,CUstream) override {
        auto* p=reinterpret_cast<float4*>(dest);const auto dim=std::max(1u,1024u>>level);
        for(unsigned y=0;y<tile.height;++y)for(unsigned x=0;x<tile.width;++x)
            *p++=make_float4(float(tile.x*tile.width+x)/dim,float(tile.y*tile.height+y)/dim,float(level)+.25f,1.f);
        return true;
    }
    bool readMipLevel(char* dest,unsigned level,unsigned w,unsigned h,CUstream) override {
        auto* p=reinterpret_cast<float4*>(dest);
        for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)*p++=make_float4(float(x)/w,float(y)/h,float(level)+.25f,1.f);
        return true;
    }
    bool readBaseColor(float4& out) override{out=make_float4(0,0,10.25f,1);return true;}
};
__global__ void probe(demandLoading::DeviceContext context,unsigned id,unsigned* result,bool retiring=false,bool referenced=true) {
#if __CUDA_ARCH__ >= 600
    if(!demandLoading::checkBitSet(id,context.residenceBits)){atomicAdd(result+3,1u);return;}
    const auto& s=*reinterpret_cast<const demandLoading::TextureSampler*>(context.pageTable.data[id]);
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    const auto w=s.mipLevelSizes[0].levelWidthInTiles,h=s.mipLevelSizes[0].levelHeightInTiles;
    if(index>=unsigned(w)*h)return;
    const unsigned x=index%w,y=index/w,tw=1u<<s.desc.logTileWidth,th=1u<<s.desc.logTileHeight;
    const unsigned px=x*tw+tw/2,py=y*th+th/2;
    const auto page=s.startPage+s.mipLevelSizes[0].mipLevelStart+index;
    const bool published=demandLoading::checkBitSet(page,context.residenceBits);bool mapped=false;
    if(published&&referenced)demandLoading::pagingRequest(context.referenceBits,page);
    const auto value=::tex2DLod<float4>(s.texture,(px+.5f)/s.width,(py+.5f)/s.height,0.f,&mapped);
    if(published)atomicAdd(result,1u);if(mapped)atomicAdd(result+1,1u);
    if(published&&!mapped || !retiring&&published!=mapped)atomicAdd(result+2,1u);
    if(published && (fabsf(value.x-float(px)/s.width)>1.e-5f || fabsf(value.y-float(py)/s.height)>1.e-5f || value.z!=.25f))atomicAdd(result+3,1u);
#endif
}
int main() try {
    const unsigned cycles=std::getenv("ZENO_TEXTURE_POOL_TEST_CYCLES")?unsigned(std::stoul(std::getenv("ZENO_TEXTURE_POOL_TEST_CYCLES"))):3;
    require(cycles&&cycles<=100,"Invalid sparse test cycle count");
    check(cudaFree(nullptr));demandLoading::Options options;
    options.numPages=4096;options.numPageTableEntries=64;options.maxTextures=16;options.maxTexMemPerDevice=32ull<<20;
    options.coalesceWhiteBlackTiles=false;options.coalesceDuplicateImages=false;
    std::unique_ptr<demandLoading::DemandLoader> loader(demandLoading::createDemandLoader(options));
    demandLoading::TextureDescriptor desc;desc.filterMode=FILTER_POINT;desc.maxAnisotropy=1;
    const auto id=loader->createTexture(std::make_shared<Image>(),desc).getId();
    unsigned* result{};check(cudaMallocManaged(&result,4*sizeof(unsigned)));
    auto inspect=[&] {
        drainTextureUploads(loader.get());demandLoading::DeviceContext context{};
        require(loader->launchPrepare(0,context),"Sparse textures are unavailable");
        check(cudaMemsetAsync(result,0,4*sizeof(unsigned),0));probe<<<16,64>>>(context,id,result);check(cudaDeviceSynchronize());
        std::cout<<"Inspect: published="<<result[0]<<" mapped="<<result[1]<<" mismatch="<<result[2]<<" wrong="<<result[3]<<" backing="<<textureTileBackingBytes(loader.get())<<std::endl;
        require(!result[2]&&!result[3],"Sparse hardware/page-table mismatch or incorrect texels after resize");
        const auto count=result[0];loader->processRequests(0,context).wait();return count;
    };
    for(unsigned cycle=0;cycle<cycles;++cycle) {
        std::cout<<"Synchronous cycle "<<cycle<<std::endl;
        loader->setMaxTextureMemory(32ull<<20);loader->loadTextureTiles(0,id,false);
        const auto all=inspect();const auto before=textureTileBackingBytes(loader.get());require(all>0&&before>(16ull<<20),"Resize fixture did not fill enough backing");
        loader->setMaxTextureMemory(16ull<<20);const auto after=textureTileBackingBytes(loader.get());const auto remaining=inspect();
        require(after<before && remaining<all,"Shrinking did not invalidate and unmap the removed arena");
        loader->setMaxTextureMemory(32ull<<20);loader->loadTextureTiles(0,id,false);
        require(inspect()==all,"Refilled texture lost texels after pool regrowth");
    }
    for(unsigned cycle=0;cycle<cycles;++cycle) {
        std::cout<<"Asynchronous cycle "<<cycle<<std::endl;
        loader->loadTextureTiles(0,id,false);const auto all=inspect();
        const auto before=textureTileBackingBytes(loader.get());
        const auto begin=std::chrono::steady_clock::now();
        requestTextureMemoryBudget(loader.get(),16ull<<20,0);
        const auto requestMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        require(requestMs<50.,"Budget publication waited for GPU retirement");
        bool released=false;
        for(unsigned frame=0;frame<600;++frame) {
            demandLoading::DeviceContext context{};loader->launchPrepare(0,context);
            check(cudaMemsetAsync(result,0,4*sizeof(unsigned),0));
            probe<<<16,64>>>(context,id,result,true,cycle%2);check(cudaDeviceSynchronize());
            require(!result[2]&&!result[3],"Async retirement invalidated hardware still published for shading");
            context.requestedPages.capacity=0;loader->processRequests(0,context).wait();
            requestTextureMemoryBudget(loader.get(),16ull<<20,0);
            const auto state=textureRetirementStats(loader.get());
            if(state.backing && state.backing<=16ull<<20){released=true;break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(released,"Async retirement did not return a physical arena");
        releaseTextureMemoryRetirement(loader.get());
        drainTextureUploads(loader.get());
        require(textureTileBackingBytes(loader.get())<before,"Budget changed without releasing backing");
        loader->setMaxTextureMemory(32ull<<20);loader->loadTextureTiles(0,id,false);
        bool refilled=false;
        for(unsigned attempt=0;attempt<8;++attempt) {
            if(inspect()==all){refilled=true;break;}
            // A refill racing a queued unmap deliberately retries instead of
            // replacing a binding before that unmap has finished.
            drainTextureUploads(loader.get());loader->loadTextureTiles(0,id,false);
        }
        require(refilled,"Async shrink damaged subsequent texture refill");
    }
    check(cudaFree(result));loader.reset();std::cout<<cycles<<" synchronous and "<<cycles<<" asynchronous sparse pool shrink/unmap/refill cycles passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
