#pragma once
#include <cstdint>
#include <cstring>
#include <cuda.h>
#ifdef _WIN32
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace zeno::cluster {
// Match the process memory budget to the CUDA device, not the desktop
// adapter (which can differ under RDP or on multi-GPU machines).
class VideoMemoryProbe {
#ifdef _WIN32
    HMODULE library{};
    IDXGIAdapter3* adapter{};
    unsigned int node=0;
#endif
public:
    struct Sample {uint64_t budget=0,used=0;bool valid=false;};
    VideoMemoryProbe() {
#ifdef _WIN32
        CUdevice device{};char bytes[8];unsigned int mask=0;
        if(cuCtxGetDevice(&device)!=CUDA_SUCCESS||cuDeviceGetLuid(bytes,&mask,device)!=CUDA_SUCCESS)return;
        LUID luid{};std::memcpy(&luid,bytes,sizeof(luid));
        while(mask&&!(mask&1)){++node;mask>>=1;}
        library=LoadLibraryExW(L"dxgi.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!library)return;
        using CreateFactory=HRESULT(WINAPI*)(REFIID,void**);
        const auto create=reinterpret_cast<CreateFactory>(GetProcAddress(library,"CreateDXGIFactory1"));
        IDXGIFactory4* factory{};
        if(create&&SUCCEEDED(create(__uuidof(IDXGIFactory4),reinterpret_cast<void**>(&factory)))) {
            factory->EnumAdapterByLuid(luid,__uuidof(IDXGIAdapter3),reinterpret_cast<void**>(&adapter));
            factory->Release();
        }
#endif
    }
    ~VideoMemoryProbe(){
#ifdef _WIN32
        if(adapter)adapter->Release();if(library)FreeLibrary(library);
#endif
    }
    Sample sample() const {
        Sample result;
#ifdef _WIN32
        if(!adapter)return result;
        DXGI_QUERY_VIDEO_MEMORY_INFO local{};
        if(SUCCEEDED(adapter->QueryVideoMemoryInfo(node,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local))) {
            result.budget=local.Budget;result.used=local.CurrentUsage;result.valid=true;
        }
#endif
        return result;
    }
};
}
