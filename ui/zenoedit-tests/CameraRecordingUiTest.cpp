#include "dialog/zpreferencesdlg.h"
#include "zenomainwindow.h"
#include <zenomodel/include/graphsmanagment.h>
#include <zenoio/writer/zsgwriter.h>
#include <zenovis/CameraSession.h>
#include <QPushButton>
#include <QToolButton>
#include <QLabel>
#include <QJsonDocument>
#include <QJsonObject>
#include <QScopeGuard>
#include <QFile>
#include <QDir>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
unsigned checks = 0;
void check(bool ok, const char *message) {
    ++checks;
    if (!ok)
        throw std::runtime_error(message);
}
QJsonObject readJson(const QString &path) {
    QFile file(path);
    check(file.open(QIODevice::ReadOnly), "Missing camera recording JSON");
    QJsonParseError error;
    auto doc = QJsonDocument::fromJson(file.readAll(), &error);
    check(error.error == QJsonParseError::NoError && doc.isObject(), "Invalid camera recording JSON");
    return doc.object();
}
} // namespace
int runCameraRecordingUiTest(ZenoMainWindow &window) {
    namespace cr = zenovis::camera_session;
    auto &graphs = GraphsManagment::instance();
    // The graph manager outlives QApplication. Destroy its scenes and proxy
    // widgets while the test window and the GUI thread are still available.
    const auto clearGraph = qScopeGuard([&] { graphs.clear(); });
    try {
        auto model = graphs.openZsgFile(qEnvironmentVariable("ZENO_TEST_CAMERA_RECORDING_GRAPH"));
        check(model != nullptr, "Test graph could not be loaded");
        auto pane = std::make_unique<ZRayTracingPane>();
        auto diagnostics = pane->findChild<QToolButton *>("streamingDiagnostics");
        check(diagnostics && !diagnostics->isChecked(), "Streaming diagnostics should start collapsed");
        diagnostics->click();
        auto button = pane->findChild<QPushButton *>("recordCameraSession");
        check(button && button->isVisibleTo(pane.get()), "Recording button is missing");
        auto mark = pane->findChild<QPushButton *>("markCameraHitch");
        check(mark && mark->isHidden(), "Hitch marker should only appear while recording");
        std::puts("[camera recording UI] clicking Start with loaded graph");
        std::fflush(stdout);
        button->click();
        auto s = cr::status();
        check(s.active && s.error.empty(), "Start button did not start recording");
        const auto folder = QString::fromStdString(s.directory);
        const auto snapshot = readJson(folder + "/graph.zsg");
        check(snapshot.value("graph").toObject().contains("main"), "Graph snapshot is incomplete");
        check(snapshot.value("settings").toObject().value("layoutinfo").isNull(),
              "Layout-free snapshot should encode a null layout");
        check(readJson(folder + "/graph-info.json").value("snapshot_kind").toString() == "live_graph",
              "Snapshot provenance missing");
        check(readJson(folder + "/schema.json").value("version").toInt() == 1, "Recording schema missing");
        const auto markedLabel = ZRayTracingPane::tr("Mark hitch (%1)").arg(1);
        check(mark->isVisibleTo(pane.get()) && mark->isEnabled(), "Hitch marker control is unavailable");
        auto statusLabel = pane->findChild<QLabel *>("cameraRecordingStatus");
        check(statusLabel != nullptr, "Missing recording status");
        auto previousStatus = statusLabel->text();
        mark->click();
        check(cr::status().markers == 1 && mark->text() == markedLabel,
              "Hitch marker has no immediate button feedback");
        check(statusLabel->text() != previousStatus && statusLabel->text().contains("1"),
              "Hitch marker has no status feedback");
        // Closing/reopening preferences must keep the writer alive. A worker
        // thread hands rows to the writer created by the GUI Start button.
        pane.reset();
        check(cr::active(), "Closing preferences stopped recording");
        std::thread worker([] {
            cr::Frame f;
            f[cr::width] = 1920;
            f[cr::height] = 1080;
            f[cr::samples] = 1;
            f[cr::max_bounce] = 4;
            f[cr::right_x] = f[cr::up_y] = 1;
            f[cr::front_z] = -1;
            f[cr::focal_length] = .03;
            f[cr::focal_distance] = 2;
            f[cr::sensor_width] = .036;
            f[cr::sensor_height] = .024;
            f[cr::history_limit] = 16;
            for (int i = 0; i < 8; ++i) {
                cr::publishRender(f);
                cr::finishViewport(i * 33., 30., 1920, 1080, 1);
            }
        });
        worker.join();
        pane = std::make_unique<ZRayTracingPane>();
        diagnostics = pane->findChild<QToolButton *>("streamingDiagnostics");
        check(diagnostics && diagnostics->isChecked(), "Active recording controls must reopen expanded");
        button = pane->findChild<QPushButton *>("recordCameraSession");
        check(button && button->text() == ZRayTracingPane::tr("Stop camera recording"),
              "Reopened preferences lost recording state");
        mark = pane->findChild<QPushButton *>("markCameraHitch");
        check(mark && mark->text() == markedLabel, "Reopening preferences lost marker feedback");
        button->click();
        check(mark->isHidden(), "Hitch marker stayed visible after recording stopped");
        s = cr::status();
        check(!s.active && s.frames == 8 && !s.droppedBatches && s.error.empty(),
              "Stop button did not finish recording");
        const auto status = readJson(folder + "/status.json");
        check(status.value("complete").toBool(), "Recording failed to close cleanly");
        check(status.value("markers").toInt() == 1, "Hitch marker count was not saved");
        const auto csv = QDir(folder).entryList({"camera-*.csv"}, QDir::Files);
        check(csv.size() == 1, "Expected one numeric recording");
        QFile frames(folder + "/" + csv.front());
        check(frames.open(QIODevice::ReadOnly), "Could not inspect numeric recording");
        const auto text = frames.readAll();
        check(text.contains("# dropped_batches=0") && text.count('\n') == 10, "Numeric rows were lost");
        check(text.split('\n').value(1).split(',').value(3 + cr::marker) == "1",
              "Hitch marker did not reach recorded frames");
        // Default settings are also used by other graph-only writer callers.
        APP_SETTINGS settings{};
        settings.timeline = window.timelineInfo();
        const auto graph = ZsgWriter::getInstance().dumpProgramStr(model, settings).toUtf8();
        check(QJsonDocument::fromJson(graph).object().value("settings").toObject().value("layoutinfo").isNull(),
              "Default-settings graph serialization failed");
        // Full authored layout serialization must keep its existing behavior.
        settings.layoutInfo = graphs.layoutInfo();
        settings.layoutInfo.cbDumpTabsToZsg = nullptr;
        const auto withLayout = ZsgWriter::getInstance().dumpProgramStr(model, settings).toUtf8();
        check(QJsonDocument::fromJson(withLayout).isObject(), "Authored layout serialization failed");
        std::printf("%u camera recording UI checks passed\n", checks);
        std::fflush(stdout);
        return 0;
    } catch (const std::exception &e) {
        cr::stop();
        std::fprintf(stderr, "Camera recording UI check failed: %s\n", e.what());
        return 1;
    }
}
