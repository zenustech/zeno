#include "DenoiserDisplay.h"
#include "NvrtcWorker.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <sutil/Exception.h>
#include <sutil/sutil.h>

namespace xinxinoptix
{
namespace
{
void driverCheck(CUresult code)
{
    if (code == CUDA_SUCCESS)
        return;
    const char *message = nullptr;
    cuGetErrorString(code, &message);
    throw std::runtime_error(message ? message : "CUDA driver failure in denoiser display");
}
} // namespace

DenoiserDisplay::~DenoiserDisplay()
{
    if (module)
        cuModuleUnload(module);
}
void DenoiserDisplay::init()
{
    if (module)
        return;
    int device = 0, major = 0, minor = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    const std::string arch = "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);
    std::vector<const char *> options = {"--std=c++17", arch.c_str(), "--use_fast_math",
                                         "--device-as-default-execution-space"};
    auto result = zeno::nvrtc_worker::compile(sutil::lookupIncFile("DenoiserDisplay.cu"), "",
                                              "DenoiserDisplay.cu", options);
    if (!result.success)
        throw std::runtime_error("Denoiser display NVRTC: " + result.log);
    CUmodule loaded = nullptr;
    driverCheck(cuModuleLoadData(&loaded, result.data.c_str()));
    try
    {
        driverCheck(cuModuleGetFunction(&displayKernel, loaded, "denoiserDisplay"));
        driverCheck(cuModuleGetFunction(&unpackKernel, loaded, "dlssUnpack"));
        driverCheck(cuModuleGetFunction(&normalKernel, loaded, "dlssUploadNormals"));
    }
    catch (...)
    {
        cuModuleUnload(loaded);
        throw;
    }
    module = loaded;
}
void DenoiserDisplay::display(const float3 *color, uchar4 *pixels, unsigned w, unsigned h, float exposure,
                              bool aces, unsigned frameTime, unsigned sourceScale, const unsigned long long *rain,
                              unsigned rainWidth, unsigned rainHeight)
{
    init();
    int tone = aces ? 1 : 0;
    void *args[] = {&color, &pixels, &w, &h, &exposure, &tone, &frameTime, &sourceScale,
                    &rain, &rainWidth, &rainHeight};
    driverCheck(
        cuLaunchKernel(displayKernel, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, 0, args, nullptr));
}
void DenoiserDisplay::unpack(unsigned long long surface, float3 *color, unsigned w, unsigned h)
{
    init();
    void *args[] = {&surface, &color, &w, &h};
    driverCheck(
        cuLaunchKernel(unpackKernel, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, 0, args, nullptr));
}
void DenoiserDisplay::uploadNormals(const ushort4 *normal, unsigned long long surface, unsigned w, unsigned h)
{
    init();
    void *args[] = {&normal, &surface, &w, &h};
    driverCheck(cuLaunchKernel(normalKernel, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, 0, args, nullptr));
}
} // namespace xinxinoptix
