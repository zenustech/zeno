#pragma once
#include <string>
#include <vector>

namespace zeno::nvrtc_cache {
// Identities include embedded header contents and the actual loaded compiler
// and builtins, rather than the editor's build timestamp.
std::string headersFingerprint(const std::vector<const char*>& names,
                               const std::vector<const char*>& contents);
const std::string& compilerFingerprint();
std::string key(const char* source,const char* name,const std::vector<const char*>& options,
                const std::string& headers);
// ZENO_NVRTC_CACHE=0 disables these disk operations only; RAM reuse stays on.
bool load(const std::string& key,std::string& code,std::string& log);
void store(const std::string& key,const std::string& code,const std::string& log);
}
