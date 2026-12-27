#include "BatchedTextureUpload.h"
#include <cuda.h>
#include <OptiXToolkit/Memory/MemoryPool.h>
#include <OptiXToolkit/Memory/HeapSuballocator.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <memory>
#include <mutex>
#include <vector>

using namespace zeno::cluster;
static unsigned checks=0;
static void check(bool value){++checks;if(!value)throw std::runtime_error("Texture transfer check failed");}
static void checked(CUresult result,int line){if(result!=CUDA_SUCCESS){const char* message=nullptr;cuGetErrorString(result,&message);throw std::runtime_error("line "+std::to_string(line)+": "+(message?message:"CUDA error"));}}
#define cuda(result) checked((result),__LINE__)
struct Observer {
    std::atomic<bool> stop{false};
    std::thread thread;
    template<class F> explicit Observer(F f):thread([this,f]{while(!stop.load()){f();std::this_thread::yield();}}){}
    void finish(){stop=true;if(thread.joinable())thread.join();}
    ~Observer(){finish();}
};
static void asynchronousPoolReuseTest() {
    constexpr unsigned slots=64,bytes=65536;
    otk::MemoryPool<otk::PinnedAllocator,otk::HeapSuballocator> pool(1u<<20,8u<<20);
    CUdeviceptr device{};cuda(cuMemAlloc(&device,slots*bytes));
    CUstream streams[2]{};
    for(auto& stream:streams)cuda(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    for(unsigned round=0;round<3;++round) {
        for(unsigned i=0;i<slots;++i) {
            auto block=pool.alloc(bytes,256);check(block.ptr&&block.size>=bytes);
            std::memset(reinterpret_cast<void*>(block.ptr),int(round*71+i+1),bytes);
            cuda(cuMemcpyHtoDAsync(device+i*bytes,reinterpret_cast<void*>(block.ptr),bytes,streams[i&1]));
            pool.freeAsync(block,streams[i&1]);
        }
        for(auto stream:streams)cuda(cuStreamSynchronize(stream));
        std::vector<unsigned char> result(slots*bytes);cuda(cuMemcpyDtoH(result.data(),device,result.size()));
        for(unsigned i=0;i<slots;++i) {
            bool equal=true;
            for(unsigned j=0;j<bytes;++j)if(result[i*bytes+j]!=static_cast<unsigned char>(round*71+i+1)){equal=false;break;}
            check(equal);
        }
    }
    for(auto stream:streams)cuda(cuStreamDestroy(stream));
    cuda(cuMemFree(device));
}
static void preparedWindowTest(void* owner) {
    const auto* window=std::getenv("ZENO_CLAS_TEXTURE_SUBMIT_WINDOW_MS");
    check(!window||std::strtod(window,nullptr)>0);
    configurePreparedTextureUploads(owner);
    constexpr unsigned tiles=64,bytes=65536;
    CUdeviceptr output{};cuda(cuMemAlloc(&output,tiles*bytes));
    CUDA_ARRAY3D_DESCRIPTOR desc{};desc.Width=1024;desc.Height=1024;desc.Format=CU_AD_FORMAT_UNSIGNED_INT8;
    desc.NumChannels=4;desc.Flags=CUDA_ARRAY3D_SPARSE;
    CUmipmappedArray texture{};cuda(cuMipmappedArrayCreate(&texture,&desc,11));
    CUarray image{};cuda(cuMipmappedArrayGetLevel(&image,texture,0));
    CUDA_ARRAY_SPARSE_PROPERTIES sparse{};cuda(cuMipmappedArrayGetSparseProperties(&sparse,texture));
    const auto width=sparse.tileExtent.width,height=sparse.tileExtent.height,nx=unsigned(desc.Width)/width;
    check(width*height*4==bytes);check(nx*(unsigned(desc.Height)/height)==tiles);
    CUdevice device{};cuda(cuCtxGetDevice(&device));
    CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=device;prop.allocFlags.usage=CU_MEM_CREATE_USAGE_TILE_POOL;
    size_t granularity{};cuda(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle backing{};cuda(cuMemCreate(&backing,(tiles*bytes+granularity-1)/granularity*granularity,&prop,0));
    auto mapping=[&](unsigned page) {
        CUarrayMapInfo m{};m.resourceType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;m.resource.mipmap=texture;
        m.subresourceType=CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
        m.subresource.sparseLevel.offsetX=(page%nx)*width;m.subresource.sparseLevel.offsetY=(page/nx)*height;
        m.subresource.sparseLevel.extentWidth=width;m.subresource.sparseLevel.extentHeight=height;m.subresource.sparseLevel.extentDepth=1;
        m.memOperationType=CU_MEM_OPERATION_TYPE_MAP;m.memHandleType=CU_MEM_HANDLE_TYPE_GENERIC;
        m.memHandle.memHandle=backing;m.offset=page*bytes;m.deviceBitMask=1u<<device;return m;
    };
    std::atomic<unsigned> published{0};
    for(unsigned round=0;round<2;++round) {
    for(unsigned page=0;page<tiles;++page) {
        check(enqueuePreparedTextureUpload(owner,page,std::vector<char>(bytes,char(round*37+page+1)),[&,page,round](CUstream stream){
            std::vector<char> source(bytes);
            if(!copyPreparedTextureData(owner,page,source.data(),source.size()))throw std::runtime_error("Missing prepared bytes");
            cuda(cuMemsetD8Async(output+page*bytes,static_cast<unsigned char>(source.front()),bytes,stream));
            ScopedTextureTransfer transfer(owner,page,stream,true);
            auto m=mapping(page);
            if(round) {auto old=m;old.memOperationType=CU_MEM_OPERATION_TYPE_UNMAP;old.memHandle.memHandle=0;old.offset=0;cuda(mapTextureArray(&old,1,stream));}
            cuda(mapTextureArray(&m,1,stream));
            CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_DEVICE;copy.srcDevice=output+page*bytes;copy.srcPitch=width*4;
            copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=image;copy.dstXInBytes=(page%nx)*width*4;copy.dstY=(page/nx)*height;
            copy.WidthInBytes=width*4;copy.Height=height;cuda(copyTextureTile(&copy,stream));
            enqueueTextureUpload(stream,owner,page,[&]{++published;},true);
        },0));
    }
    // Model a renderer with no gap between granting work and its next prepare.
    // Every pause must quiesce submission; CPU-prepared bytes may stay queued.
    for(unsigned frame=0;frame<64&&preparedTextureStats(owner).submitted<(round+1)*tiles;++frame) {
        advancePreparedTextureUploads(owner,true,(frame&1)!=0,2.);
        pausePreparedTextureUploads(owner);
        const auto submitted=preparedTextureStats(owner).submitted;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(preparedTextureStats(owner).submitted==submitted);
    }
    check(preparedTextureStats(owner).submitted==(round+1)*tiles);
    drainPreparedTextureUploads(owner);drainTextureUploads(owner);
    pausePreparedTextureUploads(owner);check(published==(round+1)*tiles);
    std::vector<unsigned char> result(tiles*bytes);
    CUDA_MEMCPY2D read{};read.srcMemoryType=CU_MEMORYTYPE_ARRAY;read.srcArray=image;
    read.dstMemoryType=CU_MEMORYTYPE_HOST;read.dstHost=result.data();read.dstPitch=desc.Width*4;
    read.WidthInBytes=desc.Width*4;read.Height=desc.Height;cuda(cuMemcpy2D(&read));
    for(unsigned page=0;page<tiles;++page) {
        bool equal=true;
        for(unsigned y=0;y<height&&equal;++y)for(unsigned x=0;x<width*4;++x)
            if(result[((page/nx)*height+y)*desc.Width*4+(page%nx)*width*4+x]!=round*37+page+1){equal=false;break;}
        check(equal);
    }
    }
    {ScopedTextureUnmaps unmaps(owner,nullptr);for(unsigned page=0;page<tiles;++page){auto m=mapping(page);
        m.memOperationType=CU_MEM_OPERATION_TYPE_UNMAP;m.memHandle.memHandle=0;m.offset=0;cuda(mapTextureArray(&m,1,nullptr));}}
    cuda(cuStreamSynchronize(nullptr));
    releasePreparedTextureUploads(owner);forgetTextureUploadStatistics(owner);
    cuda(cuMipmappedArrayDestroy(texture));cuda(cuMemRelease(backing));cuda(cuMemFree(output));
}
// Keep four mapping fences deliberately incomplete. The renderer's pause
// must be able to return while the GPU credit is unavailable; a worker may
// wait for that credit only before it becomes an active SDK upload.
static void preparedDeadlineTest(void* owner) {
    configurePreparedTextureUploads(owner);
    std::atomic<unsigned> calls{0},published{0};
    for(unsigned page=0;page<8;++page)
        check(enqueuePreparedTextureUpload(owner,page,{},[&,page](CUstream stream){
            ++calls;if(!page)std::this_thread::sleep_for(std::chrono::milliseconds(12));
            enqueueTextureUpload(stream,owner,page,[&]{++published;},true);
        },42));
    advancePreparedTextureUploads(owner,true,false,2.,false,false);
    pausePreparedTextureUploads(owner);
    check(calls==1);check(preparedTextureStats(owner).queued==7);
    advancePreparedTextureUploads(owner,false,false);drainPreparedTextureUploads(owner);drainTextureUploads(owner);
    check(calls==8&&published==8);releasePreparedTextureUploads(owner);forgetTextureUploadStatistics(owner);
}
static void preparedCreditAdmissionTest(void* owner,bool expiredWindow=false) {
    CUcontext context{};cuda(cuCtxGetCurrent(&context));
    struct Gate {
        std::mutex mutex;
        std::condition_variable wake;
        bool released=false;
        CUstream stream{};
        CUevent ready{};
        void open(){std::lock_guard<std::mutex> lock(mutex);released=true;wake.notify_all();}
        ~Gate(){open();if(stream)cuStreamSynchronize(stream);if(ready)cuEventDestroy(ready);if(stream)cuStreamDestroy(stream);}
    } gate;
    cuda(cuStreamCreate(&gate.stream,CU_STREAM_NON_BLOCKING));
    cuda(cuEventCreate(&gate.ready,CU_EVENT_DISABLE_TIMING));
    cuda(cuLaunchHostFunc(gate.stream,[](void* data) {
        auto& g=*static_cast<Gate*>(data);std::unique_lock<std::mutex> lock(g.mutex);
        g.wake.wait(lock,[&]{return g.released;}); // No CUDA call in a host function.
    },&gate));
    cuda(cuEventRecord(gate.ready,gate.stream));
    configurePreparedTextureUploads(owner);
    std::atomic<unsigned> published{0};
    for(unsigned page=0;page<16;++page)check(enqueuePreparedTextureUpload(owner,page,{},[&,page](CUstream stream){
        if(page==0)cuda(cuStreamWaitEvent(stream,gate.ready,0));
        beforeTextureMapping(stream);afterTextureMapping(stream);
        enqueueTextureUpload(stream,owner,page,[&]{++published;},true);
    }));
    // Unlimited CPU admission avoids making this check depend on whether
    // four tiny jobs fit within a particular machine's 2/8 ms time window.
    advancePreparedTextureUploads(owner,false,false,2.);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while(preparedTextureStats(owner).submitted<4&&std::chrono::steady_clock::now()<deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool fourSubmitted=preparedTextureStats(owner).submitted==4;
    if(expiredWindow) {
        // Let the real submission deadline expire while the GPU credit is
        // unavailable. Opening the gate must not admit a late fifth job.
        advancePreparedTextureUploads(owner,true,true,2.);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        gate.open();
        const auto* flag=std::getenv("ZENO_CLAS_TEXTURE_NONBLOCKING_MAP_CREDITS");
        const bool corrected=!flag||*flag!='0';
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(200);
        while((corrected||preparedTextureStats(owner).submitted<=4)&&std::chrono::steady_clock::now()<deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto submitted=preparedTextureStats(owner).submitted;
        drainPreparedTextureUploads(owner);drainTextureUploads(owner);
        releasePreparedTextureUploads(owner);forgetTextureUploadStatistics(owner);
        check(fourSubmitted);check(published==16);check(corrected?submitted==4:submitted>4);
        std::printf("Prepared expired window: submitted=%llu, expected %s4\n",
            static_cast<unsigned long long>(submitted),corrected?"":"more than ");
        return;
    }
    std::atomic<bool> returned{false};std::exception_ptr pauseError;
    std::thread pauser([&]{
        try{cuda(cuCtxSetCurrent(context));pausePreparedTextureUploads(owner);}
        catch(...){pauseError=std::current_exception();}
        returned=true;
    });
    const auto pauseDeadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(200);
    while(!returned&&std::chrono::steady_clock::now()<pauseDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool returnedBeforeGpuCredit=returned;
    gate.open();pauser.join();
    drainPreparedTextureUploads(owner);drainTextureUploads(owner);
    releasePreparedTextureUploads(owner);forgetTextureUploadStatistics(owner);
    if(pauseError)std::rethrow_exception(pauseError);
    check(fourSubmitted);check(published==16);
    const auto* flag=std::getenv("ZENO_CLAS_TEXTURE_NONBLOCKING_MAP_CREDITS");
    check(returnedBeforeGpuCredit==bool(!flag||*flag!='0'));
    std::printf("Prepared credit admission: pause returned before GPU credit=%u\n",unsigned(returnedBeforeGpuCredit));
}
int main(int argc,char** argv){
    try {
        cuda(cuInit(0));CUdevice device{};cuda(cuDeviceGet(&device,0));
        CUcontext context{};cuda(cuCtxCreate(&context,0,device));
        int owner=0;
        if(argc>1&&!std::strcmp(argv[1],"prepared")) {
            asynchronousPoolReuseTest();
            preparedCreditAdmissionTest(&owner);
            preparedCreditAdmissionTest(&owner,true);
            preparedDeadlineTest(&owner);
            preparedWindowTest(&owner);cuda(cuCtxDestroy(context));
            std::printf("Prepared texture submission window: %u checks passed\n",checks);std::fflush(stdout);return 0;
        }
        CUstream requests{};cuda(cuStreamCreate(&requests,CU_STREAM_NON_BLOCKING));
        const auto stream=textureUploadStream(&owner,requests);
        CUDA_ARRAY3D_DESCRIPTOR desc{};desc.Width=2048;desc.Height=1024;desc.Format=CU_AD_FORMAT_UNSIGNED_INT8;
        unsigned int scale=1,bits=8;
        const char* format=argc>1?argv[1]:"u8";
        if(!std::strcmp(format,"bc4")){desc.Format=CU_AD_FORMAT_BC4_UNORM;scale=4;bits=4;}
        else if(!std::strcmp(format,"bc5")){desc.Format=CU_AD_FORMAT_BC5_UNORM;scale=4;}
        else if(!std::strcmp(format,"bc7")){desc.Format=CU_AD_FORMAT_BC7_UNORM;scale=4;}
        else check(!std::strcmp(format,"u8"));
        desc.NumChannels=desc.Format==CU_AD_FORMAT_BC5_UNORM?2:desc.Format==CU_AD_FORMAT_BC7_UNORM?4:1;
        desc.Flags=CUDA_ARRAY3D_SPARSE;
        CUmipmappedArray mipmap{};cuda(cuMipmappedArrayCreate(&mipmap,&desc,12));
        CUarray array{};cuda(cuMipmappedArrayGetLevel(&array,mipmap,0));
        CUDA_ARRAY_SPARSE_PROPERTIES props{};cuda(cuMipmappedArrayGetSparseProperties(&props,mipmap));
        const auto width=props.tileExtent.width,height=props.tileExtent.height;
        const auto nx=unsigned(desc.Width)/width,ny=unsigned(desc.Height)/height;
        const auto tiles=nx*ny;
        const auto tilePitch=scale*width*bits/8,tileRows=height/scale;
        const auto imagePitch=desc.Width*scale*bits/8,imageRows=desc.Height/scale;
        check(tiles>=8);
        CUmemAllocationProp allocation{};allocation.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        allocation.location.type=CU_MEM_LOCATION_TYPE_DEVICE;allocation.location.id=device;
        allocation.allocFlags.usage=CU_MEM_CREATE_USAGE_TILE_POOL;
        size_t granularity{};cuda(cuMemGetAllocationGranularity(&granularity,&allocation,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        const auto backingBytes=(size_t(tiles)*65536+granularity-1)/granularity*granularity;
        CUmemGenericAllocationHandle backing{};cuda(cuMemCreate(&backing,backingBytes,&allocation,0));
        std::atomic<unsigned> published{0},released{0};
        auto states=std::make_unique<std::atomic<unsigned>[]>(tiles);
        for(unsigned i=0;i<tiles;++i)states[i]=0;
        std::atomic<unsigned> missingMarkers{0};
        std::atomic<unsigned> peakSubmitted{0};
        Observer observer([&]{for(unsigned i=0;i<tiles;++i){const auto state=states[i].load();
            if((state&1)&&!textureUploadPending(&owner,i)&&states[i].load()==state)++missingMarkers;}
            const auto submitted=submittedTextureUploads(&owner);
            auto peak=peakSubmitted.load();
            while(peak<submitted&&!peakSubmitted.compare_exchange_weak(peak,submitted)){}
        });
        for(unsigned round=0;round<3;++round){
            for(unsigned i=0;i<tiles;++i){
                unsigned char* bytes=nullptr;cuda(cuMemAllocHost(reinterpret_cast<void**>(&bytes),size_t(tilePitch)*tileRows));
                const auto value=static_cast<unsigned char>(round*37+i+1);
                std::fill(bytes,bytes+size_t(tilePitch)*tileRows,value);
                {
                ScopedTextureTransfer capture(&owner,i,stream,true);
                CUarrayMapInfo map{};map.resourceType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;map.resource.mipmap=mipmap;
                map.subresourceType=CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
                map.subresource.sparseLevel.offsetX=(i%nx)*width;map.subresource.sparseLevel.offsetY=(i/nx)*height;
                map.subresource.sparseLevel.extentWidth=width;map.subresource.sparseLevel.extentHeight=height;
                map.subresource.sparseLevel.extentDepth=1;
                map.memOperationType=CU_MEM_OPERATION_TYPE_MAP;map.memHandleType=CU_MEM_HANDLE_TYPE_GENERIC;
                map.memHandle.memHandle=backing;map.offset=size_t(i)*65536;map.deviceBitMask=1u<<device;
                cuda(mapTextureArray(&map,1,stream));
                CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_HOST;copy.srcHost=bytes;copy.srcPitch=tilePitch;
                copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=array;
                copy.dstXInBytes=(i%nx)*tilePitch;copy.dstY=(i/nx)*tileRows;copy.WidthInBytes=tilePitch;copy.Height=tileRows;
                cuda(copyTextureTile(&copy,stream));
                enqueueTextureUpload(stream,&owner,i,[&,bytes,i,round]{cuda(cuMemFreeHost(bytes));states[i]=2*round+2;++published;},true);
                }
                unsigned int previous=2*round;
                states[i].compare_exchange_strong(previous,2*round+1);
            }
            drainTextureUploads(&owner);
            check(pendingTextureUploads(&owner)==0);
            check(published==(round+1)*tiles);
            std::vector<unsigned char> image(imagePitch*imageRows);
            CUDA_MEMCPY2D read{};read.srcMemoryType=CU_MEMORYTYPE_ARRAY;read.srcArray=array;
            read.dstMemoryType=CU_MEMORYTYPE_HOST;read.dstHost=image.data();read.dstPitch=imagePitch;
            read.WidthInBytes=imagePitch;read.Height=imageRows;cuda(cuMemcpy2D(&read));
            for(unsigned i=0;i<tiles;++i){
                bool equal=true;
                for(unsigned y=0;y<tileRows&&equal;++y)for(unsigned x=0;x<tilePitch;++x)
                    if(image[((i/nx)*tileRows+y)*imagePitch+(i%nx)*tilePitch+x]!=static_cast<unsigned char>(round*37+i+1)){equal=false;break;}
                check(equal);
            }
            {
                ScopedTextureUnmaps batch(&owner,stream);
                for(unsigned i=0;i<tiles;++i){
                    CUarrayMapInfo map{};map.resourceType=CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;map.resource.mipmap=mipmap;
                    map.subresourceType=CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
                    map.subresource.sparseLevel.offsetX=(i%nx)*width;map.subresource.sparseLevel.offsetY=(i/nx)*height;
                    map.subresource.sparseLevel.extentWidth=width;map.subresource.sparseLevel.extentHeight=height;
                    map.subresource.sparseLevel.extentDepth=1;
                    map.memOperationType=CU_MEM_OPERATION_TYPE_UNMAP;map.memHandleType=CU_MEM_HANDLE_TYPE_GENERIC;
                    map.deviceBitMask=1u<<device;cuda(mapTextureArray(&map,1,stream));
                    afterTextureUnmaps([&]{++released;});
                }
            }
            cuda(cuStreamSynchronize(stream));drainTextureUploads(&owner);check(released==(round+1)*tiles);
        }
        observer.finish();check(missingMarkers==0);
        if(const auto* value=std::getenv("ZENO_CLAS_TEXTURE_GPU_INFLIGHT")) {
            const auto limit=std::clamp(std::atoi(value),0,128);
            if(limit)check(peakSubmitted<=unsigned(limit));
        }
        forgetTextureUploadStatistics(&owner);
        cuda(cuMipmappedArrayDestroy(mipmap));cuda(cuMemRelease(backing));cuda(cuStreamDestroy(requests));cuda(cuCtxDestroy(context));
        std::printf("Batched texture transfers (%s): %u checks passed (%u tiles, three reuse rounds, peak submitted %u)\n",format,checks,tiles,peakSubmitted.load());
        std::fflush(stdout);return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"Batched texture transfer test failed: %s\n",e.what());return 1;}
}
