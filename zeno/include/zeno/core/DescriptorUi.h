#pragma once

#include <zeno/utils/api.h>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace zeno {

// Serializable presentation metadata. No Qt types or executable callbacks.
struct UiCondition {
    enum class Op { Equal, Less, AtLeast, NonEmpty, Connected, All, Any, Not };
    using Value = std::variant<std::string, double, bool>;
    Op op;
    std::string parameter;
    Value value = false;
    std::vector<UiCondition> terms;
};

inline UiCondition Equal(std::string parameter, std::string value) {
    return {UiCondition::Op::Equal, std::move(parameter), std::move(value), {}};
}
inline UiCondition Equal(std::string parameter, const char* value) { return Equal(std::move(parameter), std::string(value)); }
inline UiCondition Equal(std::string parameter, bool value) { return {UiCondition::Op::Equal, std::move(parameter), value, {}}; }
inline UiCondition Equal(std::string parameter, double value) { return {UiCondition::Op::Equal, std::move(parameter), value, {}}; }
template<class Integer, std::enable_if_t<std::is_integral_v<Integer> && !std::is_same_v<Integer, bool>, int> = 0>
inline UiCondition Equal(std::string parameter, Integer value) { return Equal(std::move(parameter), double(value)); }
inline UiCondition Less(std::string parameter, double value) { return {UiCondition::Op::Less, std::move(parameter), value, {}}; }
inline UiCondition AtLeast(std::string parameter, double value) { return {UiCondition::Op::AtLeast, std::move(parameter), value, {}}; }
inline UiCondition NonEmpty(std::string parameter) { return {UiCondition::Op::NonEmpty, std::move(parameter), false, {}}; }
inline UiCondition Connected(std::string parameter) { return {UiCondition::Op::Connected, std::move(parameter), false, {}}; }
inline UiCondition AllOf(std::initializer_list<UiCondition> terms) { return {UiCondition::Op::All, {}, false, terms}; }
inline UiCondition AnyOf(std::initializer_list<UiCondition> terms) { return {UiCondition::Op::Any, {}, false, terms}; }
inline UiCondition Not(UiCondition term) { return {UiCondition::Op::Not, {}, false, {std::move(term)}}; }

struct ChoicesBy {
    std::string parameter;
    std::map<std::string, std::vector<std::string>> cases;
    std::optional<UiCondition> when;
    std::vector<std::string> items;

    ChoicesBy(std::string parameter, std::map<std::string, std::vector<std::string>> cases)
        : parameter(std::move(parameter)), cases(std::move(cases)) {}
    // A conditional restriction can be combined with a value-based mapping.
    ChoicesBy(UiCondition condition, std::vector<std::string> items)
        : when(std::move(condition)), items(std::move(items)) {}
};

struct EnabledWhen {
    UiCondition condition;
    std::string reason;
    EnabledWhen(UiCondition condition, std::string reason = {})
        : condition(std::move(condition)), reason(std::move(reason)) {}
};

struct DescriptorUi {
    using Rule = std::variant<ChoicesBy, EnabledWhen>;
    std::vector<Rule> rules;
    DescriptorUi() = default;
    DescriptorUi(ChoicesBy rule) : rules{std::move(rule)} {}
    DescriptorUi(EnabledWhen rule) : rules{std::move(rule)} {}
    DescriptorUi(std::initializer_list<Rule> rules) : rules(rules) {}
    ZENO_API std::string toJson() const;
};

}
