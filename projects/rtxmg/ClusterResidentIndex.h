#pragma once
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace zeno::cluster {
// The traversal receipt is positional. Keep its order and age in a compact
// array, leaving GPU allocation ownership and parent counts in the map.
// Only the candidate builder mutates this index between build fences.
class ClusterResidentIndex {
    static constexpr uint32_t Permanent = ~0u, Removed = Permanent - 1;
    struct Entry {
        uint32_t id, idle;
        bool operator<(const Entry& other) const { return id < other.id; }
    };
    std::vector<Entry> entries, added, merged;
    bool removed = false;
public:
    void admit(uint32_t id, bool permanent) {
        added.push_back({id, permanent ? Permanent : 0u});
    }
    void snapshot(std::vector<uint32_t>& ids) {
        if (removed) {
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                [](const Entry& e) { return e.idle == Removed; }), entries.end());
            removed = false;
        }
        if (!added.empty()) {
            std::sort(added.begin(), added.end());
            merged.clear();
            if (merged.capacity() < entries.size() + added.size())
                merged.reserve(entries.size() + added.size() + entries.size() / 4);
            std::merge(entries.begin(), entries.end(), added.begin(), added.end(), std::back_inserter(merged));
            entries.swap(merged);
            added.clear();
        }
        ids.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) ids[i] = entries[i].id;
    }
    void observe(const std::vector<uint32_t>& ids, const uint32_t* wanted,
                 uint32_t& unused, uint32_t& refinable) {
        if (ids.size() != entries.size()) throw std::runtime_error("CLAS receipt size mismatch");
        unused = refinable = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            auto& entry = entries[i];
            if (entry.id != ids[i] || entry.idle == Removed)
                throw std::runtime_error("CLAS receipt order mismatch");
            if (entry.idle == Permanent) continue;
            if (wanted[i] & 1u) {
                entry.idle = 0;
                ++refinable;
            } else {
                entry.idle = std::min(entry.idle + 1, Removed - 1);
                ++unused;
            }
        }
    }
    // A page only leaves the index after the owner verifies it has no live
    // descendants. Its physical backing still follows the last-use fence.
    template<class Retire>
    void retire(uint32_t minIdle, uint32_t limit, Retire retireLeaf) {
        if (!limit) return;
        for (auto& entry : entries) {
            if (!entry.idle || entry.idle < minIdle || entry.idle >= Removed || !retireLeaf(entry.id))
                continue;
            entry.idle = Removed;
            removed = true;
            if (!--limit) break;
        }
    }
};
} // namespace zeno::cluster
