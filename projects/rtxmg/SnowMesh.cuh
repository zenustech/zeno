// Share one mirrored sector library across all close flakes. Both GAS and IAS
// remain fixed as the field animates. Rays move into each crystal's local frame.
#pragma once
#include <algorithm>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include "SnowTrace.inc"
namespace zeno::water {
using namespace snow;
using namespace zeno_water_device;
namespace {
void meshCheck(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string("Crystal CUDA: ")+cudaGetErrorString(e));
}
void meshCheck(OptixResult e,const char* log="") {
    if(e!=OPTIX_SUCCESS)throw std::runtime_error(std::string("Crystal OptiX: ")+optixGetErrorName(e)+" "+log);
}
struct SnowBuffer {
    CUdeviceptr address=0;
    size_t capacity=0;
    SnowBuffer()=default;
    SnowBuffer(const SnowBuffer&)=delete;
    SnowBuffer& operator=(const SnowBuffer&)=delete;
    ~SnowBuffer(){if(address)cudaFreeAsync(as<void>(),0);}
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
// Store one 30-degree wedge. Mirroring about a branch and repeating at
// 60-degree intervals joins identical heights on both radial boundaries.
constexpr int Cells=128,Grid=Cells+1,Side=Grid*Grid;
constexpr int Blocks=(Side+255)/256;
__device__ float2 position(int i) {
    return make_float2((i%Grid)+.866025404f*(i/Grid),.5f*(i/Grid))/float(Cells);
}
__device__ float halfHeight(const unsigned char* image,int i) {
    const auto q=position(i);
    const auto uv=clamp(make_float2(.5f)+.5f*q,0.f,1.f);
    const float h=flakeSample<FlakeSize>(image+MapSize,uv);
    return flakeSample<FlakeSize>(image,uv)<.50f?0.f:h*MaxRelief;
}
__global__ void bakeVertices(const unsigned char* image,float3* vertices) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=Side)return;
    const auto q=position(i);
    const float h=halfHeight(image,i);
    vertices[i]={q.x,q.y,h};
    vertices[i+Side]={q.x,q.y,-h};
}
// Count all variants once, then emit the same faces into reusable scratch.
// Triangles outside the branches never enter an acceleration structure.
__global__ void bakeFaces(const unsigned char* atlas,unsigned* counts,uint3* faces) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto* image=atlas+blockIdx.y*FlakeStride;
    if(i%Grid+i/Grid>=Cells)return;
    const unsigned a=i,b=i+1,c=i+Grid,d=c+1;
    const bool diagonal=halfHeight(image,b)>0.f || halfHeight(image,c)>0.f;
    const bool first=diagonal || halfHeight(image,a)>0.f;
    const bool second=i%Grid+i/Grid<Cells-1 && (diagonal || halfHeight(image,d)>0.f);
    if(!first && !second)return;
    unsigned offset=atomicAdd(counts+blockIdx.y,2u*(unsigned(first)+unsigned(second)));
    if(!faces)return;
    if(first) {
        faces[offset++]={a,b,c};
        faces[offset++]={a+Side,c+Side,b+Side};
    }
    if(second) {
        faces[offset++]={d,c,b};
        faces[offset++]={d+Side,b+Side,c+Side};
    }
}
// Each of the twelve instances stays fixed in crystal coordinates. A falling
// flake only changes the local frame of its rays. No per-frame IAS build.
__global__ void placeSectors(OptixInstance* instances,const OptixTraversableHandle* gas) {
    const unsigned sector=threadIdx.x;
    const float angle=(sector/2)*1.0471975512f;
    const float a=cosf(angle),b=sinf(angle),sign=(sector&1)?-1.f:1.f;
    OptixInstance inst{};
    inst.transform[0]=a;inst.transform[1]=-sign*b;
    inst.transform[4]=b;inst.transform[5]=sign*a;
    inst.transform[10]=1.f;
    inst.visibilityMask=255;
    inst.traversableHandle=gas[blockIdx.x];
    instances[12*blockIdx.x+sector]=inst;
}
__global__ void prepareSnow(SnowLaunch launch,SnowWork* work) {
    const unsigned i=threadIdx.x;
    if(!i) {
        work->view=launch;
        work->count=0;
    }
    __syncthreads();
    if(i>=launch.close->count)return;
    const auto& f=launch.close->flakes[i];
    const auto& p=launch.p;
    if(solidSize(f,p)<SolidPixels)return;
    const auto w=cross(f.u,f.v)*(MaxRelief*rsqrtf(dot(f.u,f.u)));
    float2 lo=make_float2(float(p.width),float(p.height)),hi=make_float2(0.f);
    for(int j=0;j<8;++j) {
        const auto pt=f.center+((j&1)?f.u:-f.u)+((j&2)?f.v:-f.v)+((j&4)?w:-w);
        const auto xy=dlssProject(p.camera,pt,p.width,p.height);
        lo=fminf(lo,xy);hi=fmaxf(hi,xy);
    }
    const unsigned x=max(0,int(lo.x)),y=max(0,int(lo.y));
    const unsigned endX=min(p.width,1u+unsigned(hi.x)),endY=min(p.height,1u+unsigned(hi.y));
    if(x<endX && y<endY)
        work->rects[atomicAdd(&work->count,1u)]={x,y,endX-x,endY-y,i};
}
} // namespace

struct SnowMesh {
    OptixDeviceContext context=nullptr;
    OptixPipeline pipeline=nullptr;
    OptixModule module=nullptr;
    OptixProgramGroup groups[3]{};
    OptixShaderBindingTable sbt{};
    SnowBuffer records,params,geometry,handles,scene;
    ~SnowMesh() {
        if(pipeline)optixPipelineDestroy(pipeline);
        for(auto g:groups)if(g)optixProgramGroupDestroy(g);
        if(module)optixModuleDestroy(module);
    }
    void compile() {
        OptixPipelineCompileOptions options{};
        options.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        options.numAttributeValues=2;
        options.usesPrimitiveTypeFlags=unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
        options.numPayloadValues=4;
        options.pipelineLaunchParamsVariableName="snowLaunch";
        OptixModuleCompileOptions mo{};
        char log[4096]{};
        size_t len=sizeof(log);
        meshCheck(optixModuleCreate(context,&mo,&options,reinterpret_cast<const char*>(snowPtx),
                                    sizeof(snowPtx),log,&len,&module),log);
        OptixProgramGroupDesc desc[3]{};
        desc[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        desc[0].raygen.module=module;
        desc[0].raygen.entryFunctionName="__raygen__snow";
        desc[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[2].hitgroup.moduleCH=module;
        desc[2].hitgroup.entryFunctionNameCH="__closesthit__facet";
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
        meshCheck(optixPipelineSetStackSize(pipeline,a,b,c,2));
        records.upload(headers,sizeof(headers));
        sbt.raygenRecord=records.address;
        sbt.missRecordBase=records.address+stride;
        sbt.hitgroupRecordBase=records.address+2*stride;
        sbt.missRecordCount=sbt.hitgroupRecordCount=1;
        sbt.missRecordStrideInBytes=sbt.hitgroupRecordStrideInBytes=stride;
    }

    void init(OptixDeviceContext ctx,const unsigned char* atlas) {
        context=ctx;
        compile();
        SnowBuffer counts,vertices,indices,scratch;
        unsigned totals[Variants];
        counts.reserve(sizeof(totals));
        meshCheck(cudaMemsetAsync(counts.as<void>(),0,sizeof(totals)));
        bakeFaces<<<dim3(Blocks,Variants),256>>>(atlas,counts.as<unsigned>(),nullptr);
        meshCheck(cudaMemcpy(totals,counts.as<void>(),sizeof(totals),cudaMemcpyDeviceToHost));
        vertices.reserve(2*Side*sizeof(float3));
        indices.reserve(*std::max_element(totals,totals+Variants)*sizeof(uint3));
        OptixAccelBuildOptions opts{};
        opts.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        opts.operation=OPTIX_BUILD_OPERATION_BUILD;
        OptixBuildInput input{};
        input.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& tris=input.triangleArray;
        unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        tris.flags=&flags;tris.numSbtRecords=1;
        tris.vertexBuffers=&vertices.address;
        tris.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
        tris.numVertices=2*Side;
        tris.indexBuffer=indices.address;
        tris.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        OptixAccelBufferSizes sizes[Variants]{};
        size_t offsets[Variants],bytes=0,temp=0;
        constexpr size_t align=OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
        for(int i=0;i<Variants;++i) {
            tris.numIndexTriplets=totals[i];
            meshCheck(optixAccelComputeMemoryUsage(context,&opts,&input,1,sizes+i));
            offsets[i]=bytes;
            bytes+=(sizes[i].outputSizeInBytes+align-1)&~(align-1);
            temp=std::max(temp,sizes[i].tempSizeInBytes);
        }
        scratch.reserve(temp);
        geometry.reserve(bytes);
        OptixTraversableHandle gas[Variants]{};
        for(int i=0;i<Variants;++i) {
            const auto* image=atlas+i*FlakeStride;
            meshCheck(cudaMemsetAsync(counts.as<void>(),0,sizeof(unsigned)));
            bakeVertices<<<Blocks,256>>>(image,vertices.as<float3>());
            bakeFaces<<<Blocks,256>>>(image,counts.as<unsigned>(),indices.as<uint3>());
            tris.numIndexTriplets=totals[i];
            meshCheck(optixAccelBuild(context,0,&opts,&input,1,scratch.address,temp,
                geometry.address+offsets[i],sizes[i].outputSizeInBytes,gas+i,nullptr,0));
        }
        SnowBuffer instances;
        instances.reserve(12*Variants*sizeof(OptixInstance));
        handles.upload(gas,sizeof(gas));
        placeSectors<<<Variants,12>>>(instances.as<OptixInstance>(),handles.as<OptixTraversableHandle>());
        OptixBuildInput sectors{};
        sectors.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        sectors.instanceArray.instances=instances.address;
        sectors.instanceArray.numInstances=12;
        OptixAccelBufferSizes top{};
        meshCheck(optixAccelComputeMemoryUsage(context,&opts,&sectors,1,&top));
        const size_t stride=(top.outputSizeInBytes+align-1)&~(align-1);
        scene.reserve(Variants*stride);
        scratch.reserve(top.tempSizeInBytes);
        OptixTraversableHandle crystals[Variants]{};
        for(int i=0;i<Variants;++i) {
            meshCheck(optixAccelBuild(context,0,&opts,&sectors,1,scratch.address,scratch.capacity,
                scene.address+i*stride,top.outputSizeInBytes,crystals+i,nullptr,0));
            sectors.instanceArray.instances+=12*sizeof(OptixInstance);
        }
        handles.upload(crystals,sizeof(crystals));
        params.reserve(sizeof(SnowWork));
    }
    void trace(SnowLaunch launch) {
        launch.crystals=handles.as<OptixTraversableHandle>();
        prepareSnow<<<1,CloseSnow::Capacity>>>(launch,params.as<SnowWork>());
        meshCheck(optixLaunch(pipeline,0,params.address,sizeof(SnowWork),&sbt,65536,1,1));
    }
};
} // namespace zeno::water
