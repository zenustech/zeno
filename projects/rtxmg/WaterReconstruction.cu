#include "WaterReconstruction.h"
#include "WaterDevice.h"
#include "../../zenovis/xinxinoptix/SurfaceMotion.h"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace zeno::water {
namespace {
// Each edge of the previous viewport has a strip of bins. Estimate the
// brightness error over a long distance along the edge and a short distance
// across it. Pixel-sized corrections would reintroduce Monte Carlo noise.
constexpr int Across = 80;
constexpr int AlongPixels = 32;
constexpr float BinPixels = 4.f;
constexpr unsigned Mixed = ~0u;

struct Bin {
    float raw, filtered, weight;
    unsigned owner;
};
struct Grid {
    Bin* bins;
    unsigned tiles;
    __host__ __device__ unsigned count() const { return tiles * 4 * Across; }
};
struct Frame {
    const SurfaceMotionHit* hits;
    const float2* motion;
    unsigned width, height;
    uint64_t slots;
};
struct Location {
    float across, along, fade;
    unsigned base, owner;
};

__device__ bool locate(const Frame& f, unsigned x, unsigned y, unsigned tiles, Location& z) {
    if (x >= f.width || y >= f.height) return false;
    const auto i = y*f.width + x;
    const auto& hit = f.hits[i];
    const unsigned slot = hit.object ^ SurfaceMotionWater;
    if (slot >= zeno_water_device::MaxSceneSurfaces || !(f.slots & (1ull << slot)) ||
        hit.instance != zeno_water_device::OceanGlassHit || hit.transform == SurfaceMotionInvalid)
        return false;
    const auto m = f.motion[i];
    const float speed = fmaxf(fabsf(m.x), fabsf(m.y));
    if (!isfinite(m.x) || !isfinite(m.y) || speed <= 1.f || speed >= 16384.f) return false;

    const float px = x+.5f+m.x, py = y+.5f+m.y;
    const float dx = fminf(px, f.width-px), dy = fminf(py, f.height-py);
    z.across = fminf(dx,dy)/BinPixels + (Across-1)*.5f;
    if (z.across < 0.f || z.across >= Across-1) return false;
    z.along = float(dx < dy ? y : x)/AlongPixels;
    const unsigned edge = dx < dy ? unsigned(px > f.width*.5f) : 2u+unsigned(py > f.height*.5f);
    z.base = edge * tiles * Across;
    // Avoid mixing distinct placements or surfaces even if their strips overlap.
    z.owner = hit.transform + 1;
    const float t = __saturatef(fminf(z.across, Across-1-z.across)/22.f) *
                    __saturatef((speed-1.f)/36.f);
    z.fade = t*t*(3.f-2.f*t);
    return true;
}

__device__ float luminance(float3 c) {
    return fmaxf(0.f, .2126f*c.x + .7152f*c.y + .0722f*c.z);
}
__global__ void collect(Frame f, Grid grid, const float4* raw, const float3* output) {
    const unsigned x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    Location z;
    if (!locate(f,x,y,grid.tiles,z)) return;
    const auto color = raw[y*f.width+x];
    const float a = luminance(make_float3(color.x,color.y,color.z));
    const float b = luminance(output[(f.height-1-y)*f.width+x]);
    if (!isfinite(a+b)) return;
    auto& bin = grid.bins[z.base + int(z.along+.5f)*Across + int(z.across+.5f)];
    const auto owner = atomicCAS(&bin.owner, 0u, z.owner);
    if (owner && owner != z.owner) atomicExch(&bin.owner, Mixed);
    atomicAdd(&bin.raw,a);
    atomicAdd(&bin.filtered,b);
    atomicAdd(&bin.weight,1.f);
}

// Separable Gaussian filter. Reject a neighborhood containing different
// placements instead of propagating an unrelated surface's correction.
template<bool Along>
__global__ void smooth(Grid grid) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const auto count = grid.count();
    if (i >= count) return;
    constexpr int radius = Along ? 16 : 4;
    constexpr int stride = Along ? Across : 1;
    constexpr float falloff = Along ? .01125f : (1.f/4.5f);
    const int pos = Along ? (i/Across)%grid.tiles : i%Across;
    const unsigned extent = Along ? grid.tiles : Across;
    const Bin* src = grid.bins + (Along ? 0 : count);
    Bin sum{};
    #pragma unroll
    for (int j=-radius; j<=radius; ++j) {
        if (unsigned(pos+j) >= extent) continue;
        const Bin b = src[i+j*stride];
        if (!b.owner) continue;
        if (!sum.owner) sum.owner = b.owner;
        else if (sum.owner != b.owner) sum.owner = Mixed;
        const float k = __expf(-falloff*j*j);
        sum.raw += b.raw*k;
        sum.filtered += b.filtered*k;
        sum.weight += b.weight*k;
    }
    if constexpr (Along) {
        grid.bins[count+i] = sum;
    } else {
        // Blend 60% of the estimated relative error. Limit outliers to
        // +/-9.6% and damp corrections in dark or sparsely covered bins.
        const float scale = 1.e-5f + sum.filtered + .0001f*sum.weight;
        sum.raw = .096f * __saturatef(sum.weight*.001f) *
                  tanhf((sum.raw-sum.filtered)/(.16f*scale));
        grid.bins[i] = sum;
    }
}

__device__ float lookup(const Bin* p, unsigned owner, float t) {
    const float a = p[0].owner == owner ? p[0].raw : 0.f;
    const float b = p[1].owner == owner ? p[1].raw : 0.f;
    return a+(b-a)*t;
}
__global__ void correct(Frame f, Grid grid, float3* output) {
    const unsigned x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    Location z;
    if (!locate(f,x,y,grid.tiles,z)) return;
    const int d = int(z.across), t = int(z.along);
    const Bin* bins = grid.bins + z.base + t*Across + d;
    const float a = lookup(bins,z.owner,z.across-d);
    const float b = lookup(bins+Across,z.owner,z.across-d);
    const float gain = 1.f + z.fade*(a+(b-a)*(z.along-t));
    auto& c = output[(f.height-1-y)*f.width+x];
    c.x *= gain;
    c.y *= gain;
    c.z *= gain;
}
void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Ocean reconstruction failed: ") + cudaGetErrorString(result));
}
}

void WaterReconstruction::clear() noexcept {
    if (storage) cudaFreeAsync(storage,0);
    storage = nullptr;
    capacity = 0;
}

void WaterReconstruction::apply(uint64_t slots, const SurfaceMotionHit* hits, const float2* motion,
                                const float4* raw, float3* output, unsigned width, unsigned height) {
    if (!width || !height || !slots || !hits || !motion || !raw || !output) return;
    Grid grid{nullptr, (std::max(width,height)+AlongPixels-1)/AlongPixels+2};
    const size_t bytes = grid.count()*sizeof(Bin);
    if (capacity < 2*bytes) {
        clear();
        check(cudaMallocAsync(&storage,2*bytes,0));
        capacity = 2*bytes;
    }
    grid.bins = static_cast<Bin*>(storage);
    const Frame frame{hits,motion,width,height,slots};
    const dim3 block(32,8), blocks((width+31)/32,(height+7)/8);
    const unsigned groups = (grid.count()+127)/128;
    check(cudaMemsetAsync(storage,0,bytes,0));
    collect<<<blocks,block>>>(frame,grid,raw,output);
    check(cudaGetLastError());
    smooth<true><<<groups,128>>>(grid);
    check(cudaGetLastError());
    smooth<false><<<groups,128>>>(grid);
    check(cudaGetLastError());
    correct<<<blocks,block>>>(frame,grid,output);
    check(cudaGetLastError());
}
} // namespace zeno::water
