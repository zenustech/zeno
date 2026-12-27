#pragma once

#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xinxinoptix::surface {

using ChannelInputs = std::map<std::string, unsigned>;

// The graph stays in its direct callable. The shared hit shader reads fixed
// BSDF slots from uniforms. Each slot contains either the exact float bits or
// a lane index into the callable result. Only finite literals enter this path.
struct Program {
    std::string source;
    std::vector<unsigned> values;
    std::string layout;
    std::string reduced;
    std::string channels;
    ChannelInputs input;
    std::vector<unsigned> uniforms;
    bool retryFull = false;
};

inline unsigned word(float value)
{
    static_assert(sizeof(value) == sizeof(unsigned));
    unsigned bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline std::string read(unsigned width, size_t offset)
{
    std::string args;
    for (unsigned i = 0; i < width; ++i) {
        if (i) args += ',';
        args += "__uint_as_float(materialValues[" + std::to_string(offset + i) + "])";
    }
    return args;
}

struct Constant {
    size_t offset;
    unsigned width;
};

inline bool indexOf(std::string_view expr, std::string_view prefix, size_t& index)
{
    if (expr.substr(0, prefix.size()) != prefix) return false;
    auto end = expr.data() + expr.size();
    auto result = std::from_chars(expr.data() + prefix.size(), end, index);
    return result.ec == std::errc{} && result.ptr == end;
}

// Pass a small set of components by value when all attribute reads are plain
// generated casts. Sort by name so graph traversal order cannot change the ABI.
inline ChannelInputs channelInputs(std::string_view graph, unsigned limit = 4)
{
    if (graph.find("attrs") != graph.npos || graph.find("zenotex") != graph.npos ||
        graph.find("parallaxCall") != graph.npos || graph.find('#') != graph.npos) return {};
    constexpr std::string_view identifier = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
    ChannelInputs inputs;
    unsigned components = 0;
    for (auto start = graph.find("att_"); start != graph.npos; start = graph.find("att_", start + 4)) {
        const auto end = graph.find_first_not_of(identifier, start);
        if (end == graph.npos || graph[end] != ')') return {};
        auto cast = [&](std::string_view type) {
            return start >= type.size() && graph.substr(start - type.size(), type.size()) == type &&
                (start == type.size() || identifier.find(graph[start - type.size() - 1]) == identifier.npos);
        };
        const unsigned width = cast("float(") ? 1 : cast("vec3(") ? 3 : 0;
        if (!width) return {};
        const auto [it, added] = inputs.try_emplace(std::string(graph.substr(start, end - start)), width);
        if (it->second != width) return {};
        if (added) components += width;
        if (components > limit) return {};
    }
    return inputs;
}

// Disable lobes only when the whole set of switches, scalar weights and
// normal overrides agrees. A material edit can select the unrestricted
// layout with exactly the same callable and parameter block.
inline bool controlsBsdfFeature(std::string_view name)
{
    for (auto field : {"mat_metallic", "mat_anisotropic", "mat_subsurface", "mat_sheen",
                       "mat_clearcoat", "mat_diffraction", "mat_flatness", "mat_shadowReceiver",
                       "mat_shadowTerminatorOffset", "mat_thin", "mat_doubleSide", "mat_isHair",
                       "mat_smoothness", "mat_opacity", "mat_normal"})
        if (name == field) return true;
    return false;
}

// Consume ShaderFinalize declarations only. The resolver never includes graph
// math or common functions. Unsupported layouts retain the full callable.
inline void splitOutputs(Program& result, std::string_view code, const std::vector<Constant>& constants,
                         unsigned inputLimit = 4)
{
    size_t pos = code.find("float mat_base = ");
    if (pos == std::string_view::npos) return;
    const auto graph = code.substr(0, pos);
    std::vector<unsigned> uniforms(2); // switch bits, return width, then one word per component
    std::string assignments, reduced;
    bool canReduce = true;
    std::vector<std::string> channels;
    std::map<std::pair<size_t, unsigned>, unsigned> firstLane;
    unsigned switches = 0;
    while (pos != std::string_view::npos) {
        const auto end = code.find(';', pos);
        if (end == std::string_view::npos) return;
        const auto line = code.substr(pos, end - pos);
        const auto eq = line.find(" = ");
        const auto space = line.find(' ');
        if (eq == std::string_view::npos || space >= eq) return;
        const std::string type(line.substr(0, space));
        const std::string name(line.substr(space + 1, eq - space - 1));
        auto expr = line.substr(eq + 3);
        if ((name.compare(0, 4, "mat_") && name != "sssFxiedRadius") ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != name.npos)
            return;
        const auto firstChar = assignments.size();
        const bool fold = controlsBsdfFeature(name);
        const auto decl = type + " " + name + " = ";
        assignments += decl;
        if (type == "bool") {
            if ((expr != "true" && expr != "false") || switches == 32) return;
            const unsigned bit = 1u << switches++;
            if (expr == "true") uniforms[0] |= bit;
            if (fold) {
                canReduce &= expr == "false";
                reduced += decl + "false;\n";
            }
            assignments += "(materialValues[0] & " + std::to_string(bit) + "u) != 0u;\n";
        } else {
            if ((type != "float" && type != "vec3") || expr.substr(0, type.size()+1) != type + "(" ||
                expr.back() != ')') return;
            expr.remove_prefix(type.size() + 1);
            expr.remove_suffix(1);
            size_t slot;
            const unsigned width = type == "float" ? 1 : 3;
            assignments += type + "(";
            for (unsigned i = 0; i < width; ++i) {
                if (i) assignments += ',';
                assignments += "channels.get(materialValues[" + std::to_string(uniforms.size() + i) + "])";
            }
            if (indexOf(expr, "constmp", slot) && slot < constants.size()) {
                const auto& c = constants[slot];
                if (c.width != 1 && c.width != width) return;
                auto first = result.values.begin() + c.offset;
                for (unsigned i = 0; i < width; ++i)
                    uniforms.push_back(first[c.width == 1 ? 0 : i]);
                if (fold) {
                    if (name == "mat_normal") {
                        canReduce &= c.width == 3 && first[0] == word(0.f) &&
                                     first[1] == word(0.f) && first[2] == word(1.f);
                        reduced += decl + "vec3(0.f,0.f,1.f);\n";
                    } else {
                        const bool smooth = name == "mat_smoothness";
                        canReduce &= first[0] == word(smooth ? 1.f : 0.f);
                        reduced += decl + (smooth ? "1.f;\n" : "0.f;\n");
                    }
                }
            } else if (indexOf(expr, "tmp", slot)) {
                // A varying feature cannot be folded, even if the current
                // frame happens to evaluate to zero everywhere.
                if (fold) canReduce = false;
                // Reuse one result for a graph output wired to multiple inputs.
                // A scalar and its vec3 broadcast have different conversions.
                const auto [lane, added] = firstLane.try_emplace({slot, width}, unsigned(channels.size()));
                if (lane->second + width > 16) return;
                for (unsigned i = 0; i < width; ++i) {
                    uniforms.push_back(0xfffffff0u | (lane->second + i));
                    if (added) channels.push_back(width == 1 ? name : name + "." + "xyz"[i]);
                }
            } else return;
            assignments += ");\n";
        }
        if (!fold) reduced.append(assignments, firstChar, std::string::npos);
        const auto next = code.find_first_not_of(" \t\r\n", end + 1);
        // A custom postamble could override any field. Only split complete
        // ShaderFinalize outputs ending in the final SSS flag.
        if (name == "sssFxiedRadius") {
            if (type != "bool" || next != code.npos) return;
            break;
        }
        pos = next;
    }
    if (pos == code.npos || !switches) return;

    const unsigned width = channels.empty() ? 0 : channels.size() <= 2 ? 2 :
                           channels.size() <= 4 ? 4 : channels.size() <= 8 ? 8 : 16;
    uniforms[1] = width;
    result.input = channelInputs(graph, inputLimit);
    // A zero-width material needs a valid SBT entry, but never calls it.
    const auto type = "MaterialChannels<" + std::to_string(width ? width : 2) + ">";
    std::string args;
    for (const auto& name : channels) args += (args.empty() ? "" : ",") + name;
    result.channels = "#define ZENO_MATERIAL_CHANNELS 1\n#define ZENO_CHANNEL_TYPE " + type +
                      "\n#define ZENO_CHANNEL_RESULT " + type + "{{" + args + "}}\n";
    if (canReduce) result.reduced = std::move(reduced);
    result.uniforms = std::move(uniforms);
    result.layout = std::move(assignments);
}

// Graphs sharing a decoder must agree on the argument list.
struct ChannelGroup {
    ChannelInputs input;
    unsigned capacity = 0;
    unsigned widths = 0; // supported widths are themselves powers of two
    void include(const Program& p) {
        const unsigned width = p.uniforms[1];
        if (!width) return;
        if (!capacity) input = p.input;
        else if (input != p.input) input.clear();
        widths |= width;
        if (width > capacity) capacity = width;
    }
    bool singleScalar() const { return input.size() == 1 && input.begin()->second == 1; }
    bool accepts(const Program& p) const {
        const unsigned width = p.uniforms[1];
        return !width || ((singleScalar() || (widths & width)) && (input.empty() || p.input == input));
    }
};

inline void bindChannels(Program& p, const ChannelGroup& group)
{
    std::string args = ", cudaTextureObject_t[], MatInput&>(binding->dc_index, binding->textures, attrs)";
    if (!group.input.empty()) {
        std::string parameters, types, values;
        for (const auto& [name, width] : group.input) {
            const std::string type = width == 1 ? "float" : "vec3";
            if (!parameters.empty()) parameters += ", ";
            parameters += type + " " + name;
            types += ", " + type;
            values += ", " + type + "(" + name + ")";
        }
        if (p.uniforms[1]) p.channels += "#define ZENO_CHANNEL_INPUT " + parameters + "\n";
        args = types + ">(binding->dc_index" + values + ")";
    }
    // Avoid paying for a callable and its stack in constant-only groups.
    // The scalar ABI can accommodate all widths without an attribute spill.
    const unsigned capacity = group.singleScalar() ? 16 : group.capacity;
    std::string call = "MaterialChannels<" + std::to_string(capacity ? capacity : 2) + "> channels{};\n";
    if (capacity) {
        call += "switch (materialValues[1]) {\n";
        for (unsigned n = 2; n <= capacity; n *= 2) {
            if (!group.singleScalar() && !(group.widths & n)) continue;
            const auto width = std::to_string(n);
            call += "case " + width + ": channels.load(optixDirectCall<MaterialChannels<" +
                    width + ">" + args + "); break;\n";
        }
        call += "}\n";
    }
    p.layout.insert(0, call);
    if (!p.reduced.empty()) p.reduced.insert(0, call);
}

// Move editable constants into a per-material GPU block without changing
// their bit patterns. Unknown code generation formats use the original shader.
inline Program prepare(std::string_view source, unsigned inputLimit = 4)
{
    constexpr std::string_view marker = "#elif defined(ZENO_MATERIAL_VALUES)";
    auto pos = source.find(marker);
    if (pos == source.npos) return {};
    pos = source.find(" constmp0 = ", pos + marker.size());
    if (pos == source.npos) return {};
    pos = source.find_last_of(" \t\r\n", pos - 1);
    if (pos == source.npos) return {};
    ++pos;
    Program result;
    result.values.push_back(0u); // packed boolean inputs
    result.source = "#define ZENO_MATERIAL_VALUES 1\n";
    result.source.append(source.substr(0, pos));
    std::vector<Constant> constants;
    auto rest = source.substr(pos);
    for (size_t slot = 0; !rest.empty(); ++slot) {
        const auto end = rest.find(';');
        if (end == rest.npos) return {};
        const auto decl = rest.substr(0, end + 1);
        const auto type = decl.substr(0, decl.find(' '));
        const auto name = "constmp" + std::to_string(slot);
        const auto start = std::string(type) + " " + name + " = " + std::string(type) + "(";
        if (decl.substr(0, start.size()) != start) {
            if (decl.find(" constmp") != decl.npos) return {};
            break;
        }
        if (type != "float" && type != "vec2" && type != "vec3" && type != "vec4") return {};
        const unsigned count = type == "float" ? 1 : type.back() - '0';
        const auto next = rest.find_first_not_of("\r\n", end + 1);
        if (next == rest.npos) return {};
        constants.push_back({result.values.size(), count});
        result.source += start + read(count, result.values.size()) + ");\n";
        const char* cursor = decl.data() + start.size();
        const char* const limit = decl.data() + decl.size();
        for (unsigned i = 0; i < count; ++i) {
            float value;
            const auto parsed = std::from_chars(cursor, limit, value);
            if (parsed.ec != std::errc{} || !std::isfinite(value) || parsed.ptr == limit ||
                *parsed.ptr != (i + 1 == count ? ')' : ',')) return {};
            cursor = parsed.ptr + 1;
            result.values.push_back(word(value));
        }
        if (cursor != limit - 1) return {};
        rest.remove_prefix(next);
    }
    // Old cached fragments have scalar switches. Keep those callables as
    // authored until the graph next emits a typed set of material outputs.
    if (constants.empty()) return {};
    const auto tail = rest.find("#ifdef ZENO_MATERIAL_CHANNELS");
    if (tail == rest.npos) return {};
    const auto suffix = rest.substr(tail);
    rest = rest.substr(0, tail);
    if (rest.find("bool mat_") == rest.npos) return {};
    splitOutputs(result, rest, constants, inputLimit);

    // Keep literal switches editable without changing the compiled source.
    // Skip temporary bool variables emitted by connected graph expressions.
    unsigned bit = 1;
    while (true) {
        const auto begin = rest.find("bool ");
        if (begin == rest.npos) break;
        const auto end = rest.find(';', begin);
        if (end == rest.npos) break;
        const auto decl = rest.substr(begin, end - begin);
        const auto eq = decl.find(" = ");
        if (eq == decl.npos || (decl.substr(0, 9) != "bool mat_" && decl.substr(0, eq) != "bool sssFxiedRadius")) {
            result.source.append(rest.substr(0, end + 1));
            rest.remove_prefix(end + 1);
            continue;
        }
        const auto expr = decl.substr(eq + 3);
        if (expr == "true" || expr == "false") {
            if (!bit) return {};
            if (expr == "true") result.values[0] |= bit;
            result.source.append(rest.substr(0, begin + eq + 3));
            result.source += "(materialValues[0] & " + std::to_string(bit) + "u) != 0u";
            bit <<= 1;
        } else {
            result.source.append(rest.substr(0, end));
        }
        rest.remove_prefix(end);
    }
    result.source.append(rest);
    result.source.append(suffix);
    return result;
}

} // namespace xinxinoptix::surface
