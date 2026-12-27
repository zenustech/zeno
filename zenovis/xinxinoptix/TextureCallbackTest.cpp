#include "DeferredTextureCallbacks.h"
#include "TextureSyncEvent.h"
#include <array>
#include <atomic>
#include <chrono>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace {
using Callback=demandLoading::CudaCallback;
constexpr size_t Bytes=4096,Jobs=256;
std::atomic<unsigned int> errors{0};
struct Readback final:Callback {
    CUcontext expected,other;
    const unsigned char* bytes;
    unsigned char value;
    Readback(CUcontext context,CUcontext alternate,const unsigned char* data,unsigned char v)
        :expected(context),other(alternate),bytes(data),value(v){}
    void callback() override {
        CUcontext actual{};
        if(cuCtxGetCurrent(&actual)!=CUDA_SUCCESS||actual!=expected)++errors;
        for(size_t i=0;i<Bytes;++i)if(bytes[i]!=value){++errors;break;}
        // A callback may legitimately switch contexts. The next handoff must
        // inspect the actual current context instead of trusting a cached ID.
        if(value%7==0&&cuCtxSetCurrent(other)!=CUDA_SUCCESS)++errors;
    }
};
}
int main(int argc,char** argv)try {
    auto progress=[&](const char* stage){if(argc>1)std::ofstream(std::string(argv[1])+".progress",std::ios::app)<<stage<<'\n';};
    progress("initializing");
    unsigned int checks=0;
    auto require=[&](bool ok){++checks;if(!ok)throw std::runtime_error("Texture callback check failed");};
    OTK_ERROR_CHECK(cuInit(0));CUdevice device{};OTK_ERROR_CHECK(cuDeviceGet(&device,0));
    std::array<CUcontext,2> contexts{};std::array<CUstream,2> streams{};std::array<CUdeviceptr,2> buffers{};
    for(unsigned int i=0;i<2;++i) {
        OTK_ERROR_CHECK(cuCtxCreate(&contexts[i],0,device));
        OTK_ERROR_CHECK(cuStreamCreate(&streams[i],CU_STREAM_NON_BLOCKING));
        OTK_ERROR_CHECK(cuMemAlloc(&buffers[i],Bytes));
        CUcontext detached{};OTK_ERROR_CHECK(cuCtxPopCurrent(&detached));require(detached==contexts[i]);
    }
    OTK_ERROR_CHECK(cuCtxSetCurrent(contexts[0]));
    unsigned char* host{};OTK_ERROR_CHECK(cuMemHostAlloc(reinterpret_cast<void**>(&host),Bytes*Jobs,CU_MEMHOSTALLOC_PORTABLE));
    const auto initial=Callback::stats();
    progress("contexts-ready");
    // Keep the callback worker alive across batches, then drain and restart
    // it. Every callback must observe the right GPU copy and CUDA context.
    for(unsigned int cycle=0;cycle<2;++cycle) {
        for(size_t first=0;first<Jobs;first+=16) {
            for(size_t j=first;j<first+16;++j) {
                const auto index=unsigned(j&1);const auto value=static_cast<unsigned char>(j%251+1);
                OTK_ERROR_CHECK(cuCtxSetCurrent(contexts[index]));
                OTK_ERROR_CHECK(cuMemsetD8Async(buffers[index],value,Bytes,streams[index]));
                OTK_ERROR_CHECK(cuMemcpyDtoHAsync(host+j*Bytes,buffers[index],Bytes,streams[index]));
                Callback::enqueue(streams[index],new Readback(contexts[index],contexts[1-index],host+j*Bytes,value));
            }
            const auto target=initial.completed+cycle*Jobs+first+16;
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
            while(Callback::stats().completed<target) {
                if(std::chrono::steady_clock::now()>=deadline)throw std::runtime_error("Callback worker did not make progress");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const auto s=Callback::stats();require(!errors);require(Callback::eventStats().cached<=64);require(!s.queued&&!s.active);
        }
        const auto beforeDrain=Callback::stats();
        const auto events=Callback::eventStats();
        const auto* setting=std::getenv("ZENO_CLAS_TEXTURE_CALLBACK_EVENT_REUSE");
        if(!setting||*setting!='0')require(events.reused>0&&events.created<beforeDrain.completed);
        else require(events.reused==0&&events.cached==0);
        Callback::drain();require(Callback::eventStats().cached==0);
        Callback::drain();require(Callback::stats().completed==initial.completed+(cycle+1)*Jobs);
        progress(cycle?"second-cycle-drained":"first-cycle-drained");
    }
    for(auto context:contexts) {
        OTK_ERROR_CHECK(zeno::cluster::setTextureContext(context));CUcontext actual{};OTK_ERROR_CHECK(cuCtxGetCurrent(&actual));require(actual==context);
        OTK_ERROR_CHECK(zeno::cluster::setTextureContext(context));OTK_ERROR_CHECK(cuCtxGetCurrent(&actual));require(actual==context);
    }
    OTK_ERROR_CHECK(zeno::cluster::setTextureContext(nullptr));CUcontext actual{};OTK_ERROR_CHECK(cuCtxGetCurrent(&actual));require(actual==nullptr);
    OTK_ERROR_CHECK(cuCtxSetCurrent(contexts[0]));OTK_ERROR_CHECK(cuMemFreeHost(host));
    progress("host-storage-freed");
    for(unsigned int i=0;i<2;++i) {
        OTK_ERROR_CHECK(cuCtxSetCurrent(contexts[i]));OTK_ERROR_CHECK(cuStreamDestroy(streams[i]));OTK_ERROR_CHECK(cuMemFree(buffers[i]));OTK_ERROR_CHECK(cuCtxDestroy(contexts[i]));
        progress(i?"second-context-destroyed":"first-context-destroyed");
    }
    const auto stats=Callback::stats();
    const auto events=Callback::eventStats();
    if(argc>1) {
        std::ofstream result(argv[1]);
        result<<"{\"passed\":true,\"checks\":"<<checks<<",\"callbacks\":"<<stats.completed-initial.completed
            <<",\"created\":"<<events.created<<",\"reused\":"<<events.reused<<",\"cached\":"<<events.cached<<"}\n";
        if(!result)throw std::runtime_error("Cannot save callback test result");
    }
    std::cout<<checks<<" texture callback checks passed; callbacks="<<stats.completed-initial.completed
        <<" events created="<<events.created<<" reused="<<events.reused<<" cached="<<events.cached<<std::endl;
    return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
