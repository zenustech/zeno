#include "NvrtcCache.h"
#include <cryptopp/sha.h>
#include <nvrtc.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace zeno::nvrtc_cache { namespace {
namespace fs=std::filesystem;
using Digest=std::array<unsigned char,32>;
constexpr uint64_t MaxCode=64ull<<20,MaxLog=4ull<<20,TargetBytes=512ull<<20;
void bytes(CryptoPP::SHA256& hash,const void* data,size_t size) {
    hash.Update(static_cast<const unsigned char*>(data),size);
}
void number(CryptoPP::SHA256& hash,uint64_t n) {
    unsigned char data[8];for(auto& value:data){value=static_cast<unsigned char>(n);n>>=8;}bytes(hash,data,8);
}
void text(CryptoPP::SHA256& hash,std::string_view value) {number(hash,value.size());bytes(hash,value.data(),value.size());}
Digest finish(CryptoPP::SHA256& hash) {Digest d{};hash.Final(d.data());return d;}
std::string hex(const Digest& digest) {
    constexpr char digits[]="0123456789abcdef";std::string out;out.reserve(64);
    for(auto x:digest){out+=digits[x>>4];out+=digits[x&15];}return out;
}
bool fileHash(CryptoPP::SHA256& hash,const fs::path& file) {
    std::ifstream input(file,std::ios::binary);if(!input)return false;
    std::array<char,65536> buffer{};
    while(input){input.read(buffer.data(),buffer.size());bytes(hash,buffer.data(),size_t(input.gcount()));}
    return input.eof();
}
fs::path folder() {
    if(const auto* enabled=std::getenv("ZENO_NVRTC_CACHE");enabled&&std::strcmp(enabled,"0")==0)return {};
    if(const auto* custom=std::getenv("ZENO_NVRTC_CACHE_PATH");custom&&*custom)return fs::u8path(custom);
#ifdef _WIN32
    if(const auto* local=std::getenv("LOCALAPPDATA");local&&*local)return fs::u8path(local)/"zenoedit"/"shader-cache"/"nvrtc-v1";
#else
    if(const auto* cache=std::getenv("XDG_CACHE_HOME");cache&&*cache)return fs::u8path(cache)/"zeno"/"nvrtc-v1";
    if(const auto* home=std::getenv("HOME");home&&*home)return fs::u8path(home)/".cache"/"zeno"/"nvrtc-v1";
#endif
    return {};
}
bool validKey(std::string_view value) {
    return value.size()==64&&std::all_of(value.begin(),value.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
void writeNumber(std::ostream& output,uint64_t n) {for(int i=0;i<8;++i){output.put(char(n&255));n>>=8;}}
uint64_t readNumber(std::istream& input) {
    uint64_t n=0;for(int i=0;i<8;++i){const int c=input.get();if(c<0)throw std::runtime_error("Truncated NVRTC cache");n|=uint64_t(c)<<(8*i);}return n;
}
Digest payloadHash(const std::string& code,const std::string& log) {CryptoPP::SHA256 hash;text(hash,code);text(hash,log);return finish(hash);}
void trim(const fs::path& root,uint64_t added) {
    // Scan on the first publication, then at most once per second or per
    // 32 MiB written. The soft 512 MiB target avoids a scan for every callable.
    struct State {std::chrono::steady_clock::time_point last{};uint64_t added=0;};
    static std::mutex mutex;static std::map<fs::path,State> states;std::lock_guard<std::mutex> lock(mutex);
    auto& state=states[root];state.added+=added;const auto now=std::chrono::steady_clock::now();
    if(state.last!=decltype(state.last){}&&now-state.last<std::chrono::seconds(1)&&state.added<(32ull<<20))return;
    state={now,0};
    struct Entry {fs::path path;fs::file_time_type touched;uint64_t bytes;};
    std::vector<Entry> entries;uint64_t total=0;std::error_code error;
    for(fs::directory_iterator it(root,error),end;!error&&it!=end;it.increment(error)) {
        const auto filename=it->path().filename().u8string();
        if(filename.size()!=70||filename.substr(64)!=".nvrtc"||!validKey(std::string_view(filename).substr(0,64)))continue;
        if(!it->is_regular_file(error)||it->is_symlink(error))continue;
        const auto size=it->file_size(error);if(error){error.clear();continue;}
        const auto time=it->last_write_time(error);if(error){error.clear();continue;}
        entries.push_back({it->path(),time,size});total+=size;
    }
    std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){return a.touched<b.touched;});
    for(const auto& entry:entries) {
        if(total<=TargetBytes)break;
        error.clear();if(fs::remove(entry.path,error))total-=entry.bytes;
    }
}
} // namespace

std::string headersFingerprint(const std::vector<const char*>& names,const std::vector<const char*>& contents) {
    if(names.size()!=contents.size())return {};
    std::vector<size_t> order(names.size());std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return std::strcmp(names[a],names[b])<0;});
    CryptoPP::SHA256 hash;text(hash,"zeno-nvrtc-headers-v1");
    for(const auto i:order){text(hash,names[i]);text(hash,contents[i]);}return hex(finish(hash));
}
const std::string& compilerFingerprint() {
    static const auto identity=[]()->std::string {
        int major=0,minor=0;if(nvrtcVersion(&major,&minor)!=NVRTC_SUCCESS)return {};
        fs::path compiler;
#ifdef _WIN32
        HMODULE module{};wchar_t path[32768]{};
        // NVRTC's declaration can resolve to an executable import thunk.
        // Fingerprint the DLL export, never that thunk's containing EXE.
        const auto library=L"nvrtc64_"+std::to_wstring(major*10)+L"_0.dll";
        const auto loaded=GetModuleHandleW(library.c_str());
        const auto entry=loaded?GetProcAddress(loaded,"nvrtcVersion"):nullptr;
        if(!entry||!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(entry),&module))return {};
        const auto n=GetModuleFileNameW(module,path,32768);if(!n||n>=32768)return {};compiler=path;
        auto builtins=compiler.parent_path()/("nvrtc-builtins64_"+std::to_string(major)+std::to_string(minor)+".dll");
#else
        Dl_info info{};const auto entry=dlsym(RTLD_DEFAULT,"nvrtcVersion");
        if(!entry||!dladdr(entry,&info)||!info.dli_fname)return {};compiler=info.dli_fname;
        auto builtins=compiler.parent_path()/("libnvrtc-builtins.so."+std::to_string(major)+"."+std::to_string(minor));
#endif
        if(const auto* directory=std::getenv("NVRTC_BUILTINS_DIR");directory&&*directory)builtins=fs::u8path(directory)/builtins.filename();
        CryptoPP::SHA256 hash;text(hash,"zeno-nvrtc-compiler-v1");number(hash,major);number(hash,minor);
        if(!fileHash(hash,compiler)||!fileHash(hash,builtins))return {};return hex(finish(hash));
    }();return identity;
}
std::string key(const char* source,const char* name,const std::vector<const char*>& options,const std::string& headers) {
    // The key also serves the always-on RAM cache. Disk-cache policy belongs
    // in load/store, so disabling disk I/O never disables in-process reuse.
    if(!source||headers.empty()||compilerFingerprint().empty())return {};
    if(std::strstr(source,"__DATE__")||std::strstr(source,"__TIME__")||std::strstr(source,"__TIMESTAMP__"))return {};
    for(const auto* option:options) {
        const std::string_view value=option?option:"";
        // Files outside the embedded bundle have their own invalidation rules.
        if(value.substr(0,2)=="-I"||value.substr(0,14)=="--include-path"||value.substr(0,13)=="--pre-include")return {};
    }
    CryptoPP::SHA256 hash;text(hash,"zeno-nvrtc-code-cache-v1");text(hash,compilerFingerprint());text(hash,headers);
    text(hash,source);text(hash,name?name:"");number(hash,options.size());
    for(const auto* option:options)text(hash,option?option:"");return hex(finish(hash));
}
bool load(const std::string& cacheKey,std::string& code,std::string& log) {
    try {
        const auto root=folder();if(root.empty()||!validKey(cacheKey))return false;
        const auto path=root/(cacheKey+".nvrtc");std::error_code error;const auto size=fs::file_size(path,error);
        if(error||size<120||size>120+MaxCode+MaxLog)return false;
        std::ifstream input(path,std::ios::binary);char header[72]{};input.read(header,sizeof(header));
        if(!input||std::memcmp(header,"ZNCIR001",8)||std::memcmp(header+8,cacheKey.data(),64))return false;
        const auto codeBytes=readNumber(input),logBytes=readNumber(input);
        if(!codeBytes||codeBytes>MaxCode||logBytes>MaxLog||120+codeBytes+logBytes!=size)return false;
        Digest expected{};input.read(reinterpret_cast<char*>(expected.data()),expected.size());
        std::string cachedCode(size_t(codeBytes),'\0'),cachedLog(size_t(logBytes),'\0');
        input.read(cachedCode.data(),std::streamsize(codeBytes));input.read(cachedLog.data(),std::streamsize(logBytes));
        if(!input||payloadHash(cachedCode,cachedLog)!=expected)return false;
        code=std::move(cachedCode);log=std::move(cachedLog);fs::last_write_time(path,fs::file_time_type::clock::now(),error);return true;
    } catch(...) {return false;}
}
void store(const std::string& cacheKey,const std::string& code,const std::string& log) {
    fs::path temporary;
    try {
        const auto root=folder();if(root.empty()||!validKey(cacheKey)||code.empty()||code.size()>MaxCode||log.size()>MaxLog)return;
        std::error_code error;fs::create_directories(root,error);if(error)return;
        static std::atomic<uint64_t> sequence{0};
#ifdef _WIN32
        const auto pid=GetCurrentProcessId();
#else
        const auto pid=getpid();
#endif
        const auto destination=root/(cacheKey+".nvrtc");
        temporary=root/(cacheKey+"."+std::to_string(pid)+"."+std::to_string(++sequence)+".tmp");
        const auto digest=payloadHash(code,log);
        {std::ofstream output(temporary,std::ios::binary|std::ios::trunc);output.write("ZNCIR001",8);output.write(cacheKey.data(),64);
         writeNumber(output,code.size());writeNumber(output,log.size());output.write(reinterpret_cast<const char*>(digest.data()),digest.size());
         output.write(code.data(),code.size());output.write(log.data(),log.size());output.close();if(!output)throw std::runtime_error("Cannot write NVRTC cache");}
#ifdef _WIN32
        const bool published=MoveFileExW(temporary.c_str(),destination.c_str(),MOVEFILE_REPLACE_EXISTING)!=0;
#else
        fs::rename(temporary,destination,error);const bool published=!error;
#endif
        if(published){temporary.clear();trim(root,120+code.size()+log.size());}
    } catch(...) {}
    if(!temporary.empty()){std::error_code error;fs::remove(temporary,error);}
}
} // namespace zeno::nvrtc_cache
