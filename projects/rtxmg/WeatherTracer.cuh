#pragma once
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <stdexcept>

namespace zeno::water {
inline void meshCheck(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string("Precipitation CUDA: ")+cudaGetErrorString(e));
}
inline void meshCheck(OptixResult e,const char* log="") {
    if(e!=OPTIX_SUCCESS)throw std::runtime_error(std::string("Precipitation OptiX: ")+optixGetErrorName(e)+" "+log);
}
struct WeatherBuffer {
    CUdeviceptr address=0;
    size_t capacity=0;
    WeatherBuffer()=default;
    WeatherBuffer(const WeatherBuffer&)=delete;
    WeatherBuffer& operator=(const WeatherBuffer&)=delete;
    ~WeatherBuffer(){if(address)cudaFreeAsync(as<void>(),0);}
    template<class T> T* as()const{return reinterpret_cast<T*>(address);}
    void reserve(size_t bytes) {
        if(bytes<=capacity)return;
        if(address)meshCheck(cudaFreeAsync(as<void>(),0));
        address=0;capacity=0;
        void* p=nullptr;
        meshCheck(cudaMallocAsync(&p,bytes,0));
        address=reinterpret_cast<CUdeviceptr>(p);
        capacity=bytes;
    }
    void upload(const void* data,size_t bytes) {
        reserve(bytes);
        meshCheck(cudaMemcpyAsync(as<void>(),data,bytes,cudaMemcpyHostToDevice,0));
    }
};

// Independent, non-recursive optical pass shared by close snow and rain.
// Both issue sequential traces from raygen and have a single triangle hit group.
struct WeatherTracer {
    OptixDeviceContext context=nullptr;
    OptixPipeline pipeline=nullptr;
    OptixModule module=nullptr;
    OptixProgramGroup groups[3]{};
    OptixShaderBindingTable sbt{};
    WeatherBuffer records,params;
    ~WeatherTracer() {
        if(pipeline)optixPipelineDestroy(pipeline);
        for(auto g:groups)if(g)optixProgramGroupDestroy(g);
        if(module)optixModuleDestroy(module);
    }
    void compile(OptixDeviceContext ctx,const unsigned char* ptx,size_t bytes,const char* paramsName,
                 const char* raygen,const char* closest,bool motion) {
        context=ctx;
        OptixPipelineCompileOptions options{};
        options.traversableGraphFlags=motion?OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS:
                                        OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        options.usesMotionBlur=motion;
        options.numAttributeValues=2;
        options.usesPrimitiveTypeFlags=unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
        options.numPayloadValues=4;
        options.pipelineLaunchParamsVariableName=paramsName;
        OptixModuleCompileOptions mo{};
        char log[4096]{};
        size_t len=sizeof(log);
        meshCheck(optixModuleCreate(context,&mo,&options,reinterpret_cast<const char*>(ptx),
                                    bytes,log,&len,&module),log);
        OptixProgramGroupDesc desc[3]{};
        desc[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module=module;
        desc[0].raygen.entryFunctionName=raygen;
        desc[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleCH=module;
        desc[2].hitgroup.entryFunctionNameCH=closest;
        OptixProgramGroupOptions pg{};
        len=sizeof(log);
        meshCheck(optixProgramGroupCreate(context,desc,3,&pg,log,&len,groups),log);
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth=1;
        len=sizeof(log);
        meshCheck(optixPipelineCreate(context,&options,&link,groups,3,log,&len,&pipeline),log);
        OptixStackSizes sizes{};
        constexpr size_t stride=OPTIX_SBT_RECORD_HEADER_SIZE;
        alignas(OPTIX_SBT_RECORD_ALIGNMENT) unsigned char headers[3][stride]{};
        for(int i=0;i<3;++i) {
            meshCheck(optixUtilAccumulateStackSizes(groups[i],&sizes,pipeline));
            meshCheck(optixSbtRecordPackHeader(groups[i],headers[i]));
        }
        unsigned a,b,c;
        meshCheck(optixUtilComputeStackSizes(&sizes,1,0,0,&a,&b,&c));
        meshCheck(optixPipelineSetStackSize(pipeline,a,b,c,motion?1:2));
        records.upload(headers,sizeof(headers));
        sbt.raygenRecord=records.address;
        sbt.missRecordBase=records.address+stride;
        sbt.hitgroupRecordBase=records.address+2*stride;
        sbt.missRecordCount=sbt.hitgroupRecordCount=1;
        sbt.missRecordStrideInBytes=sbt.hitgroupRecordStrideInBytes=stride;
    }

};
} // namespace zeno::water
