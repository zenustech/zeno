#pragma once
#include "WeatherTracer.cuh"
#include "RainStreak.cuh"
#include "RainTrace.inc"

namespace zeno::water {
namespace rain_optics {
// A periodic, watertight drop. Keyframes describe capillary oscillations
// in the local frame. The event supplies the dominant flattening, tilt and
// azimuth separately at each shutter sample. The positive pole faces down.
inline void makeDrop(std::vector<uint3>& faces,std::vector<float3>& vertices,
                     std::vector<float3>& normals) {
    const auto ring=[](unsigned j,unsigned i){return 1+j*Slices+i%Slices;};
    for(unsigned i=0;i<Slices;++i) {
        faces.push_back({0,ring(0,i),ring(0,i+1)});
        for(unsigned j=1;j<Rings;++j) {
            const unsigned a=ring(j-1,i),b=ring(j-1,i+1),c=ring(j,i),d=ring(j,i+1);
            faces.push_back({a,c,b});
            faces.push_back({b,c,d});
        }
        faces.push_back({Vertices-1,ring(Rings-1,i+1),ring(Rings-1,i)});
    }
    vertices.resize(Keys*Vertices);
    normals.resize(Keys*Vertices);
    for(unsigned k=0;k<Keys;++k) {
        const float phase=2.f*Pi*(k%(Keys-1))/(Keys-1);
        auto* v=vertices.data()+k*Vertices;
        auto* n=normals.data()+k*Vertices;
        // A curved crown and a broad, flatter underside. Recenter the
        // enclosed volume below so changing curvature cannot move the drop.
        const float flatten=.238f+.037f*cosf(phase);
        v[0]={0,0,1.f-flatten};
        v[Vertices-1]={0,0,-1.f-flatten};
        for(unsigned j=0;j<Rings;++j) {
            const float lat=Pi*(j+1)/(Rings+1);
            const float z=cosf(lat),r=sinf(lat);
            for(unsigned i=0;i<Slices;++i) {
                const float a=2.f*Pi*i/Slices;
                // Polar and azimuthal modes bend the refracted image as
                // well as the silhouette. All modes vanish at the poles.
                const float wave=.040f*r*z*(5.f*z*z-2.f)*sinf(a-2.f*phase)
                    +.032f*r*r*(5.f*z*z-1.f)*cosf(2.f*a+phase)
                    +r*r*(.048f*cosf(2.f*a)*cosf(phase)+
                    r*(.029f*sinf(3.f*a+.8f)*sinf(2.f*phase)+
                    r*.010f*cosf(4.f*a-1.2f)*cosf(3.f*phase+.3f)));
                const float radius=r*(1.f+wave);
                v[ring(j,i)]={radius*cosf(a),radius*sinf(a),
                    z*(1.f+wave-flatten*z)+.064f*r*r*sinf(2.f*a+phase)};
            }
        }
        // Normalize each closed mesh to unit equivalent radius. Keep the
        // center of mass on the falling trajectory throughout the cycle.
        float volume6=0.f;
        float3 moment{};
        for(const auto& f:faces) {
            const auto a=v[f.x],b=v[f.y],c=v[f.z];
            const auto normal=cross(b-a,c-a);
            const float dv=dot(a,normal);
            volume6+=dv;
            moment+=dv*(a+b+c);
            n[f.x]+=normal;n[f.y]+=normal;n[f.z]+=normal;
        }
        const auto center=moment*(.25f/volume6);
        const float scale=cbrtf(8.f*Pi/volume6);
        for(unsigned i=0;i<Vertices;++i) {
            v[i]=(v[i]-center)*scale;
            n[i]=normalize(n[i]);
        }
    }
}

// Build the table exactly once on the GPU. OptiX and the CUDA exposure
// pass must agree on tile bounds and which drops they own.
__global__ void prepareLenses(RainLaunch launch,RainWork* work) {
    const unsigned k=threadIdx.x;
    if(!k)work->launch=launch;
    const auto& batch=launch.workspace->batch;
    const auto slot=batch.counts.largest[k];
    const float pixels=__uint_as_float(unsigned(slot>>32));
    auto& tile=work->tiles[k];
    tile.blend=0.f;
    if(pixels<=MeshRadius)return;
    const auto& f=batch.drops[unsigned(slot)];
    if(f.weight<=0.f)return;
    const auto m=motion(2000.f*f.radius,f.seed,f.untilImpact,f.duration());
    // Different pixels along a streak see different parts of the oscillation.
    // Keep time resolution independent of the projected length of the streak.
    const auto& p=launch.projection;
    const auto mid=.5f*(f.start+f.end());
    const float z=dot(mid,p.camera.front);
    const float resolved=f.radius/pixelFootprint(p,z);
    const float blend=rain::fade((resolved-MeshRadius)/10.f)*
        rain::fade((f.opticalDistance-length(mid))*4.f)*probeBlend(batch,pixels);
    if(blend<=0.f)return;
    const unsigned limit=k==0?512:(k==1?256:160);
    const unsigned offset=k==0?0:512*512+(k==1?0:256*256+(k-2)*160*160);
    const unsigned phases=m.phaseSpan<.10f?1u:min(12u,1u+unsigned(ceilf(m.phaseSpan*8.f)));
    const unsigned side=min(unsigned(sqrtf(float(limit*limit/phases))),unsigned(ceilf(pixels*4.5f)));
    const auto center=normalize(mid);
    const auto x=normalize(cross(center,launch.projection.camera.up));
    tile={launch.atlas+offset,side,phases,pixels,blend,x,cross(center,x)};
}
} // namespace rain_optics

struct RainMesh : WeatherTracer {
    OptixTraversableHandle gas{};
    WeatherBuffer geometry,indices,normals,atlas;

    void init(OptixDeviceContext ctx) {
        namespace ro=rain_optics;
        compile(ctx,rainPtx,sizeof(rainPtx),"rainLaunch","__raygen__rain","__closesthit__drop",true);
        std::vector<float3> v,n;
        std::vector<uint3> faces;
        ro::makeDrop(faces,v,n);
        WeatherBuffer vertices,scratch;
        vertices.upload(v.data(),v.size()*sizeof(float3));
        indices.upload(faces.data(),faces.size()*sizeof(uint3));
        normals.upload(n.data(),n.size()*sizeof(float3));
        CUdeviceptr keys[ro::Keys];
        for(unsigned i=0;i<ro::Keys;++i)
            keys[i]=vertices.address+i*ro::Vertices*sizeof(float3);
        OptixAccelBuildOptions opts{};
        opts.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        opts.operation=OPTIX_BUILD_OPERATION_BUILD;
        opts.motionOptions.numKeys=ro::Keys;
        opts.motionOptions.timeEnd=1.f;
        OptixBuildInput input{};
        input.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& tris=input.triangleArray;
        unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        tris.flags=&flags;tris.numSbtRecords=1;
        tris.vertexBuffers=keys;
        tris.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
        tris.numVertices=ro::Vertices;
        tris.indexBuffer=indices.address;
        tris.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        tris.numIndexTriplets=unsigned(faces.size());
        OptixAccelBufferSizes sizes{};
        meshCheck(optixAccelComputeMemoryUsage(context,&opts,&input,1,&sizes));
        geometry.reserve(sizes.outputSizeInBytes);
        scratch.reserve(sizes.tempSizeInBytes);
        meshCheck(optixAccelBuild(context,0,&opts,&input,1,scratch.address,scratch.capacity,
            geometry.address,geometry.capacity,&gas,nullptr,0));
        atlas.reserve(ro::MaxTexels*sizeof(ushort4));
        params.reserve(sizeof(ro::RainWork));
    }
    void trace(const snow::Projection& p,const RainWorkspace* w,cudaStream_t stream) {
        const rain_optics::RainLaunch launch{p,w,gas,indices.as<uint3>(),normals.as<float3>(),atlas.as<ushort4>()};
        rain_optics::prepareLenses<<<1,zeno_water_device::RainBatch::probes,0,stream>>>(launch,params.as<rain_optics::RainWork>());
        meshCheck(cudaGetLastError());
        meshCheck(optixLaunch(pipeline,stream,params.address,sizeof(rain_optics::RainWork),&sbt,
                              65536,1,1));
    }
};
} // namespace zeno::water
