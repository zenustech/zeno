#include <zenomodel/include/parameterrules.h>
#include <cmath>

namespace ParameterRules {
namespace {
enum class Truth { False, True, Unknown };
Truth condition(const QVariantMap& rule, const Lookup& lookup) {
    const auto op = rule.value("op").toString();
    const auto terms = rule.value("terms").toList();
    if (op == "all" || op == "any") {
        bool unknown = false;
        for (const auto& term : terms) {
            const auto result = condition(term.toMap(), lookup);
            if (op == "all" && result == Truth::False) return Truth::False;
            if (op == "any" && result == Truth::True) return Truth::True;
            unknown |= result == Truth::Unknown;
        }
        if (unknown) return Truth::Unknown;
        return op == "all" ? Truth::True : Truth::False;
    }
    if (op == "not") {
        if (terms.size() != 1) return Truth::Unknown;
        const auto result = condition(terms.front().toMap(), lookup);
        return result == Truth::Unknown ? result : result == Truth::True ? Truth::False : Truth::True;
    }
    const auto input = lookup(rule.value("parameter").toString());
    if (op == "connected") return input.connected ? Truth::True : Truth::False;
    if (!input.known) return Truth::Unknown;
    bool result = false;
    const auto expected = rule.value("value");
    if (op == "nonEmpty") result = !input.value.toString().isEmpty();
    else if (op == "equal") result = input.value == expected;
    else if (op == "less" || op == "atLeast") {
        bool valid = false;
        const auto number = input.value.toDouble(&valid);
        if (!valid || !std::isfinite(number)) return Truth::Unknown;
        result = op == "less" ? number < expected.toDouble() : number >= expected.toDouble();
    } else return Truth::Unknown;
    return result ? Truth::True : Truth::False;
}
void references(const QVariantMap& rule, QSet<QString>& result) {
    const auto name = rule.value("parameter").toString();
    if (!name.isEmpty()) result.insert(name);
    for (const auto& term : rule.value("terms").toList()) references(term.toMap(), result);
}
QStringList strings(const QVariant& value) {
    QStringList result;
    for (const auto& item : value.toList()) result.append(item.toString());
    return result;
}
}

QSet<QString> dependencies(const QVariantList& rules) {
    QSet<QString> result;
    for (const auto& value : rules) {
        const auto rule = value.toMap();
        references(rule, result);
        if (rule.contains("when")) references(rule.value("when").toMap(), result);
    }
    return result;
}

QVariantMap evaluate(const QVariantList& rules, const Lookup& lookup, const QStringList& allChoices) {
    if (rules.isEmpty()) return {};
    bool enabled = true, pending = false, hasChoices = false;
    QString reason;
    auto choices = allChoices;
    for (const auto& value : rules) {
        const auto rule = value.toMap();
        if (rule.value("kind") == "enabled") {
            const auto result = condition(rule.value("when").toMap(), lookup);
            pending |= result == Truth::Unknown;
            if (result == Truth::False) {
                enabled = false;
                if (reason.isEmpty()) reason = rule.value("reason", "Disabled by a parameter condition.").toString();
            }
        } else if (rule.value("kind") == "choices") {
            hasChoices = true;
            QStringList allowed;
            if (rule.contains("when")) {
                const auto result = condition(rule.value("when").toMap(), lookup);
                pending |= result == Truth::Unknown;
                if (result != Truth::True) continue;
                allowed = strings(rule.value("items"));
            } else {
                const auto input = lookup(rule.value("parameter").toString());
                const auto cases = rule.value("cases").toMap();
                if (input.known) allowed = strings(cases.value(input.value.toString()));
                else {
                    pending = true;
                    for (const auto& branch : cases) allowed.append(strings(branch));
                }
            }
            for (int i = choices.size()-1; i >= 0; --i)
                if (!allowed.contains(choices[i])) choices.removeAt(i);
        }
    }
    QVariantMap result{{"enabled", enabled}, {"reason", reason}, {"pending", pending}};
    if (hasChoices) result.insert("choices", choices);
    return result;
}
}
