#include "parameterbinding.h"
#include <QtWidgets>
#include <zenomodel/include/modeldata.h>
#include <zenomodel/include/modelrole.h>

namespace zenoui {
namespace {
class ParameterBinding final : public QObject {
public:
    ParameterBinding(QPersistentModelIndex parameter, QObject* editor, QWidget* widget, QGraphicsObject* item)
        : QObject(editor), m_parameter(parameter), m_widget(widget), m_item(item) {
        connect(parameter.model(), &QAbstractItemModel::dataChanged, this,
            [this](const QModelIndex& first, const QModelIndex& last, const QVector<int>& roles) {
                if (first.parent()!=m_parameter.parent() || first.row()>m_parameter.row() || last.row()<m_parameter.row()) return;
                if (roles.isEmpty() || roles.contains(ROLE_VPARAM_CTRL_PROPERTIES) || roles.contains(ROLE_PARAM_TYPE)) m_haveChoices=false;
                schedule();
            });
        schedule();
    }
private:
    void schedule() {
        if (m_pending) return;
        m_pending=true;
        QTimer::singleShot(0, this, [this]() {m_pending=false; update();});
    }
    void update() {
        if (!m_parameter.isValid()) return;
        const auto state=m_parameter.data(ROLE_PARAM_UI_STATE).toMap();
        if (state.isEmpty()) return;
        const bool linked=!m_parameter.data(ROLE_PARAM_LINKS).value<PARAM_LINKS>().isEmpty() ||
            !m_parameter.data(ROLE_PARAM_NETLABEL).toString().isEmpty();
        const auto node=m_parameter.data(ROLE_NODE_IDX).toModelIndex();
        const bool active=state.value("enabled", true).toBool() && !linked &&
            !(m_parameter.data(ROLE_PARAM_SOCKPROP).toInt()&SOCKPROP_LEGACY) &&
            node.data(ROLE_NODETYPE).toInt()!=NO_VERSION_NODE;
        QString tip=m_parameter.data(ROLE_VPARAM_TOOLTIP).toString();
        const auto reason=state.value("reason").toString();
        if (!reason.isEmpty()) tip+="\n"+reason;
        else if (state.value("pending").toBool()) tip+="\n"+tr("Some dependencies are connected; their values are known when the graph runs.");
        if (linked) tip+="\n"+tr("Value comes from an incoming connection.");
        if (m_item) {
            m_item->setEnabled(active); m_item->setOpacity(active?1.:.4); m_item->setToolTip(tip);
        } else if (m_widget) {
            m_widget->setEnabled(active); m_widget->setToolTip(tip);
            auto effect=qobject_cast<QGraphicsOpacityEffect*>(m_widget->graphicsEffect());
            if (!effect) {effect=new QGraphicsOpacityEffect(m_widget); m_widget->setGraphicsEffect(effect);}
            effect->setOpacity(active?1.:.35);
        }
        if (!m_widget || !state.contains("choices")) return;
        auto combo=qobject_cast<QComboBox*>(m_widget);
        if (!combo) combo=m_widget->findChild<QComboBox*>();
        if (!combo) return;
        const auto choices=state.value("choices").toStringList();
        const auto value=m_parameter.data(ROLE_PARAM_VALUE).toString();
        if (m_haveChoices && choices==m_choices && value==m_value) return;
        m_haveChoices=true; m_choices=choices; m_value=value;
        // A presentation update must not generate an edit/undo command.
        const QSignalBlocker block(combo);
        combo->setEditable(false); combo->clear();
        for (const auto& choice : choices) combo->addItem(choice, choice);
        int row=choices.indexOf(value);
        if (row<0) {
            row=combo->count(); combo->addItem(value+tr(" (unsupported)"), value);
            if (auto model=qobject_cast<QStandardItemModel*>(combo->model())) model->item(row)->setEnabled(false);
        }
        combo->setCurrentIndex(row);
    }
    QPersistentModelIndex m_parameter;
    QPointer<QWidget> m_widget;
    QPointer<QGraphicsObject> m_item;
    QStringList m_choices;
    QString m_value;
    bool m_haveChoices=false;
    bool m_pending=false;
};
}

void bindParameterUi(const QPersistentModelIndex& parameter, QWidget* editor) {
    if (!editor) return;
    if (editor->objectName().isEmpty()) editor->setObjectName("parameter-"+parameter.data(ROLE_PARAM_NAME).toString());
    if (!parameter.data(ROLE_PARAM_UI_STATE).toMap().isEmpty()) new ParameterBinding(parameter, editor, editor, nullptr);
}
void bindParameterUi(const QPersistentModelIndex& parameter, QGraphicsObject* editor) {
    if (!editor) return;
    if (editor->objectName().isEmpty()) editor->setObjectName("parameter-"+parameter.data(ROLE_PARAM_NAME).toString());
    if (parameter.data(ROLE_PARAM_UI_STATE).toMap().isEmpty()) return;
    auto proxy=qobject_cast<QGraphicsProxyWidget*>(editor);
    new ParameterBinding(parameter, editor, proxy?proxy->widget():nullptr, editor);
}
}
