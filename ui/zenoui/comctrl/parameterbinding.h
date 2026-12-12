#pragma once
#include <QPersistentModelIndex>

class QWidget;
class QGraphicsObject;
namespace zenoui {
// Bind an editor to evaluated descriptor state, independently of node type.
void bindParameterUi(const QPersistentModelIndex& parameter, QWidget* editor);
void bindParameterUi(const QPersistentModelIndex& parameter, QGraphicsObject* editor);
}
