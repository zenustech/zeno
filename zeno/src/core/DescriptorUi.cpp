#include <zeno/core/DescriptorUi.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

namespace zeno {
namespace {
using Writer = rapidjson::Writer<rapidjson::StringBuffer>;
void condition(Writer& out, const UiCondition& rule) {
    static const char* names[] = {"equal", "less", "atLeast", "nonEmpty", "connected", "all", "any", "not"};
    out.StartObject();
    out.Key("op"); out.String(names[static_cast<int>(rule.op)]);
    if (!rule.parameter.empty()) { out.Key("parameter"); out.String(rule.parameter.c_str()); }
    out.Key("value");
    if (auto text = std::get_if<std::string>(&rule.value)) out.String(text->c_str());
    else if (auto number = std::get_if<double>(&rule.value)) out.Double(*number);
    else out.Bool(std::get<bool>(rule.value));
    if (!rule.terms.empty()) {
        out.Key("terms"); out.StartArray();
        for (const auto& term : rule.terms) condition(out, term);
        out.EndArray();
    }
    out.EndObject();
}
void items(Writer& out, const std::vector<std::string>& values) {
    out.StartArray();
    for (const auto& value : values) out.String(value.c_str());
    out.EndArray();
}
}

std::string DescriptorUi::toJson() const {
    rapidjson::StringBuffer buffer;
    Writer out(buffer);
    out.StartArray();
    for (const auto& rule : rules) {
        out.StartObject();
        if (const auto choices = std::get_if<ChoicesBy>(&rule)) {
            out.Key("kind"); out.String("choices");
            if (!choices->when) {
                out.Key("parameter"); out.String(choices->parameter.c_str());
                out.Key("cases"); out.StartObject();
                for (const auto& entry : choices->cases) { out.Key(entry.first.c_str()); items(out, entry.second); }
                out.EndObject();
            } else {
                out.Key("when"); condition(out, *choices->when);
                out.Key("items"); items(out, choices->items);
            }
        } else {
            const auto& enabled = std::get<EnabledWhen>(rule);
            out.Key("kind"); out.String("enabled");
            out.Key("when"); condition(out, enabled.condition);
            out.Key("reason"); out.String(enabled.reason.c_str());
        }
        out.EndObject();
    }
    out.EndArray();
    return buffer.GetString();
}
}
