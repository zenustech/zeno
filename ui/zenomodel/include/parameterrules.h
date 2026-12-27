#pragma once
#include <QSet>
#include <QStringList>
#include <QVariant>
#include <functional>

namespace ParameterRules {
inline constexpr const char* metadataKey = "descriptorUi";
struct Input {
    QVariant value;
    bool known = false;
    bool connected = false;
};
using Lookup = std::function<Input(const QString&)>;
QSet<QString> dependencies(const QVariantList& rules);
QVariantMap evaluate(const QVariantList& rules, const Lookup& lookup, const QStringList& allChoices);
}
