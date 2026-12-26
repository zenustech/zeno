#include "optixviewport.h"
#include "viewportframemailbox.h"
#include "zenovis.h"
#include "zenoapplication.h"
#include "zenomainwindow.h"
#include "cameracontrol.h"
#include <zenovis/DrawOptions.h>
#include <zeno/extra/GlobalComm.h>
#include "settings/zenosettingsmanager.h"
#include "launch/corelaunch.h"
#include <zeno/core/Session.h>
#include <zenovis/Camera.h>
#include <zeno/funcs/ParseObjectFromUi.h>
#include "viewport/displaywidget.h"
#include <zenovis/RenderEngine.h>
#include <zenomodel/include/api.h>
#include <zenomodel/include/nodesmgr.h>
#include <zeno/utils/string.h>
#include <zeno/utils/FrameCapture.h>
#include <zenovis/CameraSession.h>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QDir>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <QtMath>

#include "viewport/zoptixviewport.h"
#include "nodesview/zenographseditor.h"
#include "nodesys/zenosubgraphscene.h"
#include <zenomodel/include/nodeparammodel.h>
#include <zenomodel/include/uihelper.h>


#include "tinygltf/json.hpp"
using Json = nlohmann::json;

static void initializeCameraSessionFromEnvironment() {
    static const bool initialized=[] {
        const auto directory=qEnvironmentVariable("ZENO_OPTIX_CAMERA_RECORD");
        if(!directory.isEmpty()&&!zenovis::camera_session::start(directory.toStdString()))
            zeno::log_warn("Camera recording could not start: {}",zenovis::camera_session::status().error);
        return true;
    }();
    (void)initialized;
}

static void applyDenoiserSettings()
{
    const QString choice = ZenoSettingsManager::GetInstance().rayTracingDenoiser();
    auto& userData = zeno::getSession().userData();
    userData.set2("optix-dlss", choice != "optix");
    // NGX's RR preset IDs: D=4, E=5, F=6.
    userData.set2("optix-dlss-preset", choice == "dlss-d" ? 4 : choice == "dlss-f" ? 6 : 5);
}

static void add_set_node_xform(
        ZENO_HANDLE hGraph
        , std::optional<std::string> &cur_output_uuid
        , std::string const &outline_node_name
        , Json const &mat
        , std::unordered_map<std::string, std::string> &outline_node_to_uuid
) {
//    zeno::log_info("outline_node_name: {}", outline_node_name);
    if (mat["Mode"] == "Set") {
        if (outline_node_to_uuid.count(outline_node_name) == 0) {
            auto node = Zeno_GetNode(hGraph, cur_output_uuid.value());
            if (!node.has_value()) {
                return;
            }

            auto new_node_handle = Zeno_AddNode(hGraph, "SetNodeXform");
//            Zeno_SetView(hGraph, new_node_handle, true);
//            auto& node_sync = zeno::NodeSyncMgr::GetInstance();
//            auto node_loc = node_sync.searchNode(cur_output_uuid.value());
//            if (node_loc.has_value()) {
//                node_sync.updateNodeVisibility(node_loc.value());
//                zeno::log_info("node_loc.has_value");
//            }
            auto pos = Zeno_GetPos(hGraph, node.value());
            if (pos.has_value()) {
                zeno::vec2f npos = pos.value();
                npos += zeno::vec2f(500, 0);
                Zeno_SetPos(hGraph, new_node_handle, {npos[0], npos[1]});
            }
            std::string node_uuid;
            auto err = Zeno_GetNodeUuid(hGraph, new_node_handle, node_uuid);
            if (err != 0) {
                return;
            }
            outline_node_to_uuid[outline_node_name] = node_uuid;
            cur_output_uuid = node_uuid;
            err = Zeno_SetInputDefl(hGraph, new_node_handle, "node", outline_node_name);
            if (err != 0) {
                return;
            }
            Zeno_AddLink(hGraph, node.value(), "scene", new_node_handle, "scene");
//            Zeno_SetView(hGraph, new_node_handle, true);
            Zeno_SetView(hGraph, node.value(), false);
        }
        auto output_uuid = outline_node_to_uuid[outline_node_name];
        auto node = Zeno_GetNode(hGraph, output_uuid);
        if (!node.has_value()) {
            return;
        }
        auto const &r0 = mat["r0"];
        auto const &r1 = mat["r1"];
        auto const &r2 = mat["r2"];
        auto const &t  = mat["t"];
        Zeno_SetInputDefl(hGraph, node.value(), "r0", zeno::vec3f(r0[0], r0[1], r0[2]));
        Zeno_SetInputDefl(hGraph, node.value(), "r1", zeno::vec3f(r1[0], r1[1], r1[2]));
        Zeno_SetInputDefl(hGraph, node.value(), "r2", zeno::vec3f(r2[0], r2[1], r2[2]));
        Zeno_SetInputDefl(hGraph, node.value(),  "t", zeno::vec3f( t[0],  t[1],  t[2]));
    }
}

static void initializeOptixRenderSettings(Zenovis* vis)
{
    auto scene = vis->getSession()->get_scene();
    auto& settings = ZenoSettingsManager::GetInstance();
    // Integration tests use a real INI preferences file without touching the
    // user's registry. QSettings can return persisted Booleans as strings.
    std::unique_ptr<QSettings> testSettings;
    const auto testFile = qEnvironmentVariable("ZENO_OPTIX_TEST_PREFERENCES_FILE");
    if (!testFile.isEmpty())
        testSettings = std::make_unique<QSettings>(testFile, QSettings::IniFormat);
    auto settingOr = [&settings, &testSettings](const char* name, const QVariant& fallback) {
        const QVariant value = testSettings ? testSettings->value(name) : settings.getValue(name);
        return value.isValid() ? value : fallback;
    };
    scene->drawOptions->denoise = settingOr(zsRayTracingDenoise, false).toBool();
    auto& userData = zeno::getSession().userData();
    applyDenoiserSettings();
    userData.set2("optix-max-bounce", settingOr(zsRayTracingMaxBounce, 4).toInt());
    auto clasSetting = [&](const char* env, const char* setting, int fallback) {
        return qEnvironmentVariableIsSet(env) ? qEnvironmentVariableIntValue(env) : settingOr(setting, fallback).toInt();
    };
    auto clasBoolSetting = [&](const char* env, const char* setting, bool fallback) {
        return qEnvironmentVariableIsSet(env) ? qEnvironmentVariableIntValue(env) != 0 : settingOr(setting, fallback).toBool();
    };
    userData.set2("optix-clas-debug-view", std::clamp(clasSetting("ZENO_OPTIX_CLAS_DEBUG_VIEW", zsClasDebugView, 0), 0, 7));
    userData.set2("optix-clas-keep-history", clasBoolSetting("ZENO_OPTIX_CLAS_KEEP_HISTORY", zsClasKeepHistory, false));
    userData.set2("optix-clas-history-limit", std::clamp(clasSetting("ZENO_OPTIX_CLAS_HISTORY_LIMIT", zsClasHistoryLimit, 16), 4, 256));
    userData.set2("optix-clas-two-sided-opaque", clasBoolSetting("ZENO_OPTIX_CLAS_TWO_SIDED_OPAQUE", zsClasTwoSidedOpaque, true));
    userData.set2("optix-clas-adaptive-lod", clasBoolSetting("ZENO_OPTIX_CLAS_ADAPTIVE_LOD", zsClasAdaptiveLod, true));
    userData.set2("optix-clas-log-updates", clasBoolSetting("ZENO_OPTIX_CLAS_LOG_UPDATES", zsClasLogUpdates, false));
    userData.set2("optix-clas-pixel-error", std::max(0.f,settingOr(zsClasPixelError,0.f).toFloat()));
    userData.set2("optix-sharc", qEnvironmentVariableIsSet("ZENO_OPTIX_SHARC") ? qEnvironmentVariableIntValue("ZENO_OPTIX_SHARC") != 0 : settingOr(zsEnableSharc, true).toBool());
    userData.set2("optix-sharc-update-spacing", settingOr(zsSharcDownscaleFactor, 5).toInt());
    userData.set2("optix-sharc-scene-scale", settingOr(zsSharcSceneScale, 50.0).toFloat());
    userData.set2("optix-sharc-accumulation-frames", settingOr(zsSharcAccumulationFrameNum, 20).toInt());
    userData.set2("optix-sharc-stale-frames", settingOr(zsSharcStaleFrameNum, 60).toInt());
    userData.set2("optix-sharc-roughness-min", settingOr(zsSharcRoughnessMin, 0.4).toFloat());
    userData.set2("optix-sharc-debug", settingOr(zsSharcDebugMode, false).toBool());
    userData.set2("optix-sharc-material-demodulation", settingOr(zsSharcMaterialDemodulation, false).toBool());
    userData.set2("optix-sharc-sh-encoding", settingOr(zsSharcSHEncoding, false).toBool());
    if (qEnvironmentVariableIntValue("ZENO_OPTIX_RENDER_TIMING") == 1) {
        const QVariant storedKeep = settingOr(zsClasKeepHistory, false);
        zeno::log_info("CLAS startup settings: view={}, keepHistory={}, historyLimit={}, twoSidedOpaque={}",
            userData.get2<int>("optix-clas-debug-view"), userData.get2<bool>("optix-clas-keep-history"),
            userData.get2<int>("optix-clas-history-limit"), userData.get2<bool>("optix-clas-two-sided-opaque"));
        zeno::log_info("CLAS stored history: type={}, bool={}, int={}, envOverride={}",
            storedKeep.typeName(), storedKeep.toBool(), storedKeep.toInt(),
            qEnvironmentVariableIsSet("ZENO_OPTIX_CLAS_KEEP_HISTORY"));
        zeno::log_info("CLAS startup LOD: adaptive={}, pixelErrorOverride={}",
            userData.get2<bool>("optix-clas-adaptive-lod"),userData.get2<float>("optix-clas-pixel-error"));
    }
}

OptixWorker::OptixWorker(Zenovis *pzenoVis)
    : QObject(nullptr)
    , m_zenoVis(pzenoVis)
    , m_bRecording(false)
    , m_pTimer(nullptr)
{
    m_pTimer = new QTimer(this);
    // Avoid an extra playback interval after a frame overruns its deadline.
    m_pTimer->setTimerType(Qt::PreciseTimer);
    connect(m_pTimer, SIGNAL(timeout()), this, SLOT(updateFrame()));

    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);
    initializeOptixRenderSettings(m_zenoVis);
    // Both viewport types use this worker. Logging must not reset accumulation
    // or schedule a render when the preference changes.
    connect(&ZenoSettingsManager::GetInstance(), &ZenoSettingsManager::valueChanged, this,
            [](const QString& key) {
                if (key == zsClasLogUpdates && !qEnvironmentVariableIsSet("ZENO_OPTIX_CLAS_LOG_UPDATES"))
                    zeno::getSession().userData().set2("optix-clas-log-updates",
                        ZenoSettingsManager::GetInstance().getValue(key).toBool());
            }, Qt::QueuedConnection);

    auto engin = scene->renderMan->getEngine("optx");
    engin->fun = [this](std::string content) {
        Json json = Json::parse(content);
        if (json["MessageType"] == "SetNodeXform") {
            emit sig_sendToXformPanel(QString::fromStdString(content));
//            ZENO_HANDLE hGraph = Zeno_GetGraph("main");
//            auto outline_node_name = std::string(json["NodeName"]);
//            if (!this->cur_node_uuid.has_value()) {
//                auto node_key = std::string(json["NodeKey"]);
//                cur_node_uuid = zeno::split_str(node_key, ':')[0];
//            }
//            if (this->cur_node_uuid.has_value()) {
//                add_set_node_xform(hGraph, this->cur_node_uuid, outline_node_name, json, this->outline_node_to_uuid);
//            }
        }
        else if (json["MessageType"] == "XformPanelInitFeedback") {
            emit sig_sendToXformPanel(QString::fromStdString(content));
        }
        else if (json["MessageType"] == "SetSceneXform") {
			emit sig_sendToXformPanel(QString::fromStdString(content));
        }
        else if (json["MessageType"] == "CleanupAssets") {
            emit sig_sendToOptixViewport(QString::fromStdString(content));
            emit sig_sendToOutline(QString::fromStdString(content));
        }
        else if (json["MessageType"] == "SetGizmoAxis") {
            emit sig_sendToOptixViewport(QString::fromStdString(content));
        }
        else if (json["MessageType"] == "SetHDRSky2") {
            emit sig_sendToOptixViewport(QString::fromStdString(content));
        }
        else {
            emit sig_sendToOutline(QString::fromStdString(content));
        }
    };

}

OptixWorker::~OptixWorker()
{
    zenovis::camera_session::stop();
}

OptixWorker::OptixWorker(QObject* parent)
    : QObject(parent)
    , m_zenoVis(nullptr)
    , m_pTimer(nullptr)
    , m_bRecording(false)
{
    m_offline = true;
    m_pTimer = new QTimer(this);
    m_pTimer->setTimerType(Qt::PreciseTimer);
    m_zenoVis = new Zenovis(this);

    //fake GL
    m_zenoVis->initializeGL();
    m_zenoVis->setCurrentFrameId(0);    //correct frame automatically.

    m_zenoVis->m_camera_control = new CameraControl(m_zenoVis, nullptr, nullptr, this);
    m_zenoVis->getSession()->set_render_engine("optx");
    initializeOptixRenderSettings(m_zenoVis);
}

bool OptixWorker::copyViewportImage(const void *data, int w, int h)
{
    if (!data || w <= 0 || h <= 0)
        return false;
    // The mailbox and Qt can retain earlier frames. Reuse a buffer only
    // after its last reader has released it, without detaching a shared image.
    if (!m_viewportSpare.isDetached() || m_viewportSpare.size() != QSize(w, h) ||
        m_viewportSpare.format() != QImage::Format_RGBA8888)
        m_viewportSpare = QImage(w, h, QImage::Format_RGBA8888);
    if (m_viewportSpare.isNull())
        return false;

    const size_t rowBytes = size_t(w) * 4;
    const size_t stride = m_viewportSpare.bytesPerLine();
    auto *dst = m_viewportSpare.bits();
    const auto *src = static_cast<const uchar *>(data);
    for (int y = 0; y < h; ++y)
        std::memcpy(dst + size_t(h - 1 - y) * stride, src + size_t(y) * rowBytes, rowBytes);
    m_renderImg.swap(m_viewportSpare);
    return true;
}

void OptixWorker::updateFrame()
{
    //avoid conflict.
    if (m_bRecording)
        return;
    initializeCameraSessionFromEnvironment();
    // An offline export finishes its timeline on the last frame. Starting
    // playback prefetch then can leave a worker running at DLL teardown.
    if (!m_offline) zeno::getSession().globalComm->requestPlaybackFrames();

    const char* timing=std::getenv("ZENO_OPTIX_RENDER_TIMING");
    const bool verbose=timing && timing[0]=='1';
    const bool capture=zeno::framecapture::enabled();
    const bool cameraRecord=zenovis::camera_session::active();
    if(capture&&m_frameMailbox)m_captureCameraInputMs=m_frameMailbox->inputTime();
    const bool profile=verbose||capture||cameraRecord;
    const double cameraRecordStart=cameraRecord?zeno::framecapture::nowMs():0;
    const double captureStart=capture?zeno::framecapture::nowMs():0;
    const double threadStart=capture?zeno::framecapture::threadMs():0;
    QElapsedTimer frameTimer;
    if(profile)frameTimer.start();
    m_zenoVis->paintGL();
    const double paintMs=profile?frameTimer.nsecsElapsed()/1.e6:0;
    const double postThreadStart=cameraRecord?zeno::framecapture::threadMs():0;
    int w = 0, h = 0;
    void *data = m_zenoVis->getSession()->get_scene()->getOptixImg(w, h);
    const double readbackEndMs=profile?frameTimer.nsecsElapsed()/1.e6:0;
    if (!copyViewportImage(data, w, h)) return;
    const double imageEndMs=cameraRecord?frameTimer.nsecsElapsed()/1.e6:0;

    if(capture) {
        m_renderImg.setText("zeno-frame-ready-ms",QString::number(zeno::framecapture::nowMs(),'f',6));
        m_renderImg.setText("zeno-camera-input-ms",QString::number(m_captureCameraInputMs,'f',6));
    }
    const auto camera = m_zenoVis->getSession()->get_window_size();
    publishViewportImage(QSize(std::get<0>(camera), std::get<1>(camera)));
    if(cameraRecord) {
        const double totalMs=frameTimer.nsecsElapsed()/1.e6;
        const auto* cam=m_zenoVis->getSession()->get_scene()->camera.get();
        zenovis::camera_session::finishViewport(cameraRecordStart,frameTimer.nsecsElapsed()/1.e6,cam->m_nx,cam->m_ny,std::max(cam->zOptixCameraSettingInfo.renderRatio,1));
        if(totalMs>=100.)zeno::log_info(
            "OptiX recorded viewport hitch: start={}, phase={}, paint={} ms, getimg={} ms, image={} ms, publish={} ms, post-thread CPU={} ms",
            std::to_string(cameraRecordStart),zeno::getSession().userData().get2<int>("optix-test-phase",-1),paintMs,readbackEndMs-paintMs,imageEndMs-readbackEndMs,totalMs-imageEndMs,
            zeno::framecapture::threadMs()-postThreadStart);
    }
    if(capture) {
        static thread_local zeno::framecapture::Recorder recorder("worker","phase,thread_ms,paint_ms,readback_ms,image_emit_ms,width,height,input_ms");
        const double total=frameTimer.nsecsElapsed()/1.e6;
        recorder.record(captureStart,total,{double(zeno::getSession().userData().get2<int>("optix-test-phase",-1)),
            zeno::framecapture::threadMs()-threadStart,paintMs,readbackEndMs-paintMs,total-readbackEndMs,double(w),double(h),m_captureCameraInputMs});
    }
    if(verbose) {
        const auto* scene=m_zenoVis->getSession()->get_scene();
        const double totalMs=frameTimer.nsecsElapsed()/1.e6;
        zeno::log_info("OptiX viewport: {}x{}, viewportSamples={}, cameraSamples={}, paint={} ms, readback={} ms, image/emit={} ms, total={} ms",
            w,h,scene->drawOptions->num_samples,scene->camera->zOptixCameraSettingInfo.num_samples,
            paintMs,readbackEndMs-paintMs,totalMs-readbackEndMs,totalMs);
    }
}

void OptixWorker::onPlayToggled(bool bToggled)
{
    if(bToggled)zeno::getSession().globalComm->requestPlaybackFrames();
    if (bToggled && !m_zenoVis->isPlaying()) {
        // Start animation with the same clean RR history as a preset switch,
        // instead of carrying reconstruction from a converged static view.
        zeno::getSession().userData().set2("optix-dlss-reset", true);
    }
    m_zenoVis->startPlay(bToggled);
    if (bToggled) {
        m_pTimer->start(m_slidFeq);
    }
    else {
        m_pTimer->start(m_sampleFeq);
    }
    //setRenderSeparately(RunALL);
}

void OptixWorker::onSetSlidFeq(int feq)
{
    m_slidFeq = feq;
}

void OptixWorker::onModifyLightData(UI_VECTYPE posvec, UI_VECTYPE scalevec, UI_VECTYPE rotatevec, UI_VECTYPE colorvec, float intensity, QString nodename, UI_VECTYPE skipParam)
{
    std::string name = nodename.toStdString();
    zeno::vec3f pos = zeno::vec3f(posvec[0], posvec[1], posvec[2]);
    zeno::vec3f scale = zeno::vec3f(scalevec[0], scalevec[1], scalevec[2]);
    zeno::vec3f rotate = zeno::vec3f(rotatevec[0], rotatevec[1], rotatevec[2]);
    zeno::vec3f color = zeno::vec3f(colorvec[0], colorvec[1], colorvec[2]);
    auto verts = ZenoLights::computeLightPrim(pos, rotate, scale);

    auto scene = m_zenoVis->getSession()->get_scene();
    ZASSERT_EXIT(scene);

    std::shared_ptr<zeno::IObject> obj;
    for (auto const& [key, ptr] : scene->objectsMan->lightObjects) {
        if (key.find(name) != std::string::npos) {
            obj = ptr;
            name = key;
        }
    }
    auto prim_in = dynamic_cast<zeno::PrimitiveObject*>(obj.get());

    if (prim_in) {
        auto& prim_verts = prim_in->verts;
        prim_verts[0] = verts[0];
        prim_verts[1] = verts[1];
        prim_verts[2] = verts[2];
        prim_verts[3] = verts[3];

        if (skipParam[0])
            pos = prim_in->userData().get2<zeno::vec3f>("pos");
        if (skipParam[1])
            scale = prim_in->userData().get2<zeno::vec3f>("scale");
        if (skipParam[2])
            rotate = prim_in->userData().get2<zeno::vec3f>("rotate");
        if (skipParam[3])
            color = prim_in->userData().get2<zeno::vec3f>("color");
        if (skipParam[4])
            intensity = prim_in->userData().get2<float>("intensity");

        prim_in->verts.attr<zeno::vec3f>("clr")[0] = color * intensity;

        prim_in->userData().setLiterial<zeno::vec3f>("pos", std::move(pos));
        prim_in->userData().setLiterial<zeno::vec3f>("scale", std::move(scale));
        prim_in->userData().setLiterial<zeno::vec3f>("rotate", std::move(rotate));
        if (prim_in->userData().has("intensity")) {
            prim_in->userData().setLiterial<zeno::vec3f>("color", std::move(color));
            prim_in->userData().setLiterial<float>("intensity", std::move(intensity));
        }

        scene->objectsMan->needUpdateLight = true;
        //pDisplay->setSimpleRenderOption();
    }
    else {
        zeno::log_info("modifyLightData not found {}", name);
    }
}

void OptixWorker::onUpdateCameraProp(float aperture, float disPlane, UI_VECTYPE skipParam)
{
    if (skipParam.size() == 0 || !skipParam[0])
        m_zenoVis->m_camera_control->setAperture(aperture);
    if (skipParam.size() == 0 || !skipParam[1])
        m_zenoVis->m_camera_control->setDisPlane(disPlane);
    m_zenoVis->m_camera_control->updatePerspective();
}

void OptixWorker::onFrameSwitched(int frame)
{
    //ui switch.
    m_zenoVis->setCurrentFrameId(frame);
    m_zenoVis->startPlay(false);
    m_pTimer->start(m_sampleFeq);
}

void OptixWorker::cancelRecording()
{
    m_bRecording = false;
}

void OptixWorker::setRenderSeparately(int runtype) {
    auto scene = m_zenoVis->getSession()->get_scene();
    scene->drawOptions->updateLightCameraOnly = (runType)runtype == RunLightCamera;
    scene->drawOptions->updateMatlOnly = (runType)runtype == RunMaterial;
    scene->drawOptions->updateMatrixOnly = (runType)runtype == RunMatrix;
}

void OptixWorker::onSetSafeFrames(bool bLock, int nx, int ny) {
    auto scene = m_zenoVis->getSession()->get_scene();
    const bool fixed = bLock && nx > 0 && ny > 0;
    scene->camera->set_safe_frames(fixed, qMax(nx, 1), qMax(ny, 1));
}

void OptixWorker::onSetViewportResolution(QSize resolution)
{
    if (resolution.width() <= 0 || resolution.height() <= 0) return;
    auto session = m_zenoVis->getSession();
    const auto oldSize = session->get_window_size();
    if (std::get<0>(oldSize) != resolution.width() || std::get<1>(oldSize) != resolution.height()) {
        session->set_window_size(resolution.width(), resolution.height(), zeno::vec2i{0, 0});
        session->get_scene()->drawOptions->needRefresh = true;
    }
    session->look_perspective();
}

void OptixWorker::recordVideo(VideoRecInfo recInfo)
{
    //for the case about recording after run.
    zeno::scope_exit sp([=] {
        m_bRecording = false;
        m_pTimer->start(m_sampleFeq);
    });

    m_bRecording = true;
    m_pTimer->stop();

    for (int frame = recInfo.frameRange.first; frame <= recInfo.frameRange.second;)
    {
        if (!m_bRecording)
        {
            emit sig_recordCanceled();
            return;
        }
#ifdef ZENO_OPTIX_PROC
        QString cachePath = QString::fromStdString(zeno::getSession().globalComm->cachePath());
        QString frameDir = cachePath + "/" + QString::number(1000000 + frame).right(6);
        if (!QDir(frameDir).exists())
        {
            QThread::sleep(0);
            continue;
        }
        QString sLockFile = QString("%1/%2%3.lock").arg(cachePath).arg(zeno::iotags::sZencache_lockfile_prefix).arg(frame);
        QLockFile lckFile(sLockFile);
        bool ret = lckFile.tryLock();
        if (!ret)
        {
            QThread::sleep(0);
            continue;
        }
        lckFile.unlock();
#endif
        bool bSucceed = recordFrame_impl(recInfo, frame);
        if (bSucceed)
        {
            frame++;
        }
        else
        {
            QThread::sleep(0);
        }
    }
    emit sig_recordFinished();
}

void OptixWorker::screenShoot(QString path, QString type, int resx, int resy)
{
    bool exr = zeno::getSession().userData().has("output_exr") ? zeno::getSession().userData().get2<bool>("output_exr") : false;
    zeno::scope_exit sp([=]() {
        zeno::getSession().userData().set2("output_exr", exr);
        });
    zeno::getSession().userData().set2("output_exr", path.right(4) == ".exr" ? true : false);
    auto [x, y] = m_zenoVis->getSession()->get_window_size();
    if (!m_zenoVis->getSession()->is_lock_window())
        resx = x, resy = y;
    m_zenoVis->getSession()->set_window_size(resx, resy);
    m_zenoVis->getSession()->do_screenshot(path.toStdString(), type.toStdString(), true);
    m_zenoVis->getSession()->set_window_size(x, y);
}

bool OptixWorker::recordFrame_impl(VideoRecInfo recInfo, int frame)
{
    auto record_file = zeno::format("{}/P/{:07d}.jpg", recInfo.record_path.toStdString(), frame);
    auto extname = QFileInfo(QString::fromStdString(record_file)).suffix().toStdString();

    auto scene = m_zenoVis->getSession()->get_scene();
    auto old_num_samples = scene->drawOptions->num_samples;
    scene->drawOptions->num_samples = recInfo.numOptix;
    scene->drawOptions->denoise = recInfo.needDenoise;

    zeno::scope_exit sp([=]() {scene->drawOptions->num_samples = old_num_samples;});
    //it seems that msaa is used by opengl, but opengl has been removed from optix.
    scene->drawOptions->msaa_samples = recInfo.numMSAA;

    auto [x, y] = m_zenoVis->getSession()->get_window_size();

    auto &globalComm = zeno::getSession().globalComm;
    int numOfFrames = globalComm->numOfFinishedFrame();
    if (numOfFrames == 0)
        return false;

    std::pair<int, int> frameRg = globalComm->frameRange();
    int beginFrame = frameRg.first;
    int endFrame = frameRg.first + numOfFrames - 1;
    if (frame < beginFrame || frame > endFrame)
        return false;

    if (globalComm->isFrameBroken(frame))
    {
        /*
        QImage img(QSize((int)recInfo.res.x(), (int)recInfo.res.y()), QImage::Format_RGBA8888);
        img.fill(Qt::black);
        QPainter painter(&img);
        painter.setPen(Qt::white);
        QFont fnt = zenoApp->font();
        fnt.setPointSize(16);
        painter.setFont(fnt);
        painter.drawText(img.rect(), Qt::AlignCenter, QString(tr("the zencache of this frame has been removed")));
        img.save(QString::fromStdString(record_file), "JPG");
        */
        zeno::log_warn("The zencache of frame {} has been removed.", frame);
        return true;
    }

    int actualFrame = m_zenoVis->setCurrentFrameId(frame);
    m_zenoVis->doFrameUpdate();
    if (recInfo.bAutoRemoveCache)
        zeno::getSession().globalComm->removeCache(frame);

    m_zenoVis->getSession()->set_window_size((int)recInfo.res.x(), (int)recInfo.res.y());
    if (qEnvironmentVariableIntValue("ZENO_OPTIX_CLAS_DIAGNOSTIC_SWEEP") == 1)
        zeno::getSession().userData().set2("optix-clas-debug-view", frame % 8);
    const bool interactiveOnly = qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_SKIP_RECORD_CAPTURE") == 1;
    if (!interactiveOnly) {
        if (qEnvironmentVariableIntValue("ZENO_OPTIX_LINEAR_CAPTURE") == 1)
            zeno::getSession().userData().set2("optix-test-linear-output", record_file + ".pfm");
        m_zenoVis->getSession()->do_screenshot(record_file, extname, true);
    }
    // Opt-in integration check: use the same worker slots as Preferences,
    // without evaluating or replacing any graph/scene snapshot.
    if (qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_TEST_RUNTIME_SWITCHES") == 1) {
        auto& options = zeno::getSession().userData();
        const int oldView = options.get2<int>("optix-clas-debug-view", 0);
        const int oldRatio = scene->camera->zOptixCameraSettingInfo.renderRatio;
        scene->camera->zOptixCameraSettingInfo.renderRatio = 1;
        zeno::log_info("[viewport regression] quality baseline");
        scene->drawOptions->simpleRender = false; updateFrame(); updateFrame();
        zeno::log_info("[viewport regression] quality simple ratio=1");
        scene->drawOptions->simpleRender = true; updateFrame(); updateFrame();
        zeno::log_info("[viewport regression] quality idle ratio=1");
        scene->drawOptions->simpleRender = false; updateFrame(); updateFrame();
        zeno::log_info("[viewport regression] runtime debug views");
        for (int view = 0; view < 8; ++view) onSetClasDebugView(view);
        zeno::log_info("[viewport regression] restore debug view");
        onSetClasDebugView(oldView);
        zeno::log_info("[viewport regression] runtime history options");
        const bool oldKeep = options.get2<bool>("optix-clas-keep-history", false);
        const int oldLimit = options.get2<int>("optix-clas-history-limit", 16);
        onSetClasHistorySettings(!oldKeep, oldLimit == 8 ? 16 : 8);
        onSetClasHistorySettings(oldKeep, oldLimit);
        zeno::log_info("[viewport regression] runtime opaque sidedness");
        const bool oldTwoSided = options.get2<bool>("optix-clas-two-sided-opaque", true);
        onSetClasTwoSidedOpaque(!oldTwoSided);
        onSetClasTwoSidedOpaque(oldTwoSided);
        zeno::log_info("[viewport regression] runtime LOD policy");
        const bool oldAdaptive=options.get2<bool>("optix-clas-adaptive-lod",true);
        const float oldError=options.get2<float>("optix-clas-pixel-error",0.f);
        onSetClasLodSettings(false,8.);
        onSetClasLodSettings(true,4.);
        onSetClasLodSettings(oldAdaptive,oldError);
        zeno::log_info("[viewport regression] quality simple ratio=2");
        scene->camera->zOptixCameraSettingInfo.renderRatio = 2;
        scene->drawOptions->simpleRender = true; updateFrame(); updateFrame();
        zeno::log_info("[viewport regression] quality idle ratio=2");
        scene->drawOptions->simpleRender = false; updateFrame(); updateFrame();
        scene->camera->zOptixCameraSettingInfo.renderRatio = oldRatio;
        zeno::log_info("[viewport regression] complete");
    }
    const auto scriptedViews = qEnvironmentVariable("ZENO_OPTIX_VIEWPORT_SCRIPT");
    if (!scriptedViews.isEmpty()) {
        QFile input(scriptedViews);
        if (!input.open(QIODevice::ReadOnly)) throw std::runtime_error("Cannot open viewport script");
        const auto script = Json::parse(input.readAll().toStdString());
        const bool cameraSession=script.value("cameraSessionVersion",0)!=0;
        if(cameraSession&&(script.at("cameraSessionVersion")!=1||script.at("cameraSessionFields").get<std::vector<std::string>>()!=zenovis::camera_session::fields()))
            throw std::runtime_error("Camera session version/field layout does not match this build");
        struct ClearReplay {~ClearReplay(){zenovis::camera_session::clearReplay();}} clearReplay;
        const auto replayClock=std::chrono::steady_clock::now();double maxReplayLateMs=0;uint64_t replayFrames=0;
        const int cycles = script.value("cycles", 1);
        if (cycles < 1 || cycles > 100) throw std::runtime_error("Viewport script cycles out of range");
        int totalTicks = 0;
        for (const auto& step : script.at("steps")) {
            const int ticks = step.at("ticks").get<int>();
            if (ticks < 1 || ticks > 5000) throw std::runtime_error("Viewport script ticks out of range");
            totalTicks += ticks;
        }
        if (uint64_t(totalTicks) * cycles > 200000) throw std::runtime_error("Viewport script too long");
        auto& options = zeno::getSession().userData();
        const auto directory = QFileInfo(QString::fromStdString(record_file)).absoluteDir();
        for (int cycle = 0; cycle < cycles; ++cycle) {
            int stepIndex = 0;
            for (const auto& step : script.at("steps")) {
                const auto label = QString("cycle-%1-step-%2").arg(cycle,3,10,QChar('0')).arg(stepIndex++,2,10,QChar('0'));
                if(step.contains("adaptiveLod") || step.contains("lodPixelError")) {
                    options.set2("optix-clas-adaptive-lod",step.value("adaptiveLod",options.get2<bool>("optix-clas-adaptive-lod",true)));
                    options.set2("optix-clas-pixel-error",step.value("lodPixelError",options.get2<float>("optix-clas-pixel-error",0.f)));
                }
                if (step.value("reload", false)) {
                    onCleanUpScene();
                    if (!m_zenoVis->getSession()->load_objects())
                        throw std::runtime_error("Viewport script could not reload descriptor scene");
                }
                const auto original = *scene->camera;
                auto target = original;
                if (step.value("reset", false)) target.reset();
                if (step.contains("view")) {
                    const auto& view = step.at("view");
                    const auto p = view.at("position").get<std::array<float,3>>();
                    const auto l = view.at("lookat").get<std::array<float,3>>();
                    const auto u = view.at("up").get<std::array<float,3>>();
                    const glm::vec3 pos(p[0],p[1],p[2]), up(u[0],u[1],u[2]);
                    const auto direction = glm::normalize(glm::vec3(l[0],l[1],l[2])-pos);
                    target.placeCamera(pos,direction,glm::normalize(glm::cross(glm::normalize(glm::cross(direction,up)),direction)));
                    target.m_fov = view.at("fov").get<float>();
                }
                if (step.contains("pixels")) {
                    const auto pixels = step.at("pixels").get<std::array<int,2>>();
                    if (pixels[0]<16 || pixels[1]<16 || pixels[0]>4096 || pixels[1]>4096)
                        throw std::runtime_error("Viewport script resolution out of range");
                    m_zenoVis->getSession()->set_window_size(pixels[0],pixels[1]);
                }
                if (step.value("resume", false)) { work(); stop(); }
                if(script.value("logSteps",true))
                    zeno::log_info("[viewport script] begin {} reload={}",label.toStdString(),step.value("reload",false));
                options.set2("optix-test-phase",stepIndex-1);
                if (step.contains("pathSampler"))
                    options.set2("optix-path-sampler", step.at("pathSampler").get<int>());
                options.set2("optix-test-freeze-geometry",step.value("freezeGeometry",false));
                options.set2("optix-test-freeze-textures",step.value("freezeTextures",false));
                const int ticks = step.at("ticks").get<int>();
                if(step.contains("samples"))
                    scene->drawOptions->num_samples=std::clamp(step.at("samples").get<int>(),1,64);
                if(step.value("clearTextures",false)&&!step.contains("cameraRecord"))onClearTextureResidency();
                for (int tick = 1; tick <= ticks; ++tick) {
                    if(step.contains("cameraRecord")) {
                        namespace cr=zenovis::camera_session;
                        if(!cameraSession||ticks!=1)throw std::runtime_error("Camera session rows must represent one frame");
                        cr::Frame f;f.values=step.at("cameraRecord").get<std::array<double,cr::Count>>();cr::setReplay(f);
                        const double start=step.at("recordedStartMs").get<double>();
                        if(!std::isfinite(start)||start<0)throw std::runtime_error("Invalid camera session timestamp");
                        if(script.value("paced",true)) {
                            const auto deadline=replayClock+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double,std::milli>(start));
                            std::this_thread::sleep_until(deadline);
                            maxReplayLateMs=std::max(maxReplayLateMs,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-deadline).count());
                        }
                        ++replayFrames;
                        scene->drawOptions->num_samples=int(f[cr::samples]);scene->drawOptions->simpleRender=f[cr::simple_render]!=0;scene->drawOptions->denoise=f[cr::denoise]!=0;
                        scene->camera->zOptixCameraSettingInfo.renderRatio=int(f[cr::render_ratio]);
#define REPLAY_INT(key,field) options.set2(key,int(f[cr::field]));
#define REPLAY_BOOL(key,field) options.set2(key,f[cr::field]!=0);
#define REPLAY_FLOAT(key,field) options.set2(key,float(f[cr::field]));
                        REPLAY_INT("optix-max-bounce",max_bounce) REPLAY_BOOL("optix-sharc",sharc) REPLAY_INT("optix-clas-debug-view",debug_view)
                        REPLAY_BOOL("optix-clas-adaptive-lod",adaptive_lod) REPLAY_FLOAT("optix-clas-pixel-error",lod_pixel_error)
                        REPLAY_BOOL("optix-clas-keep-history",keep_history) REPLAY_INT("optix-clas-history-limit",history_limit) REPLAY_BOOL("optix-clas-two-sided-opaque",two_sided)
                        REPLAY_BOOL("optix-clas-clear-textures",clear_textures) REPLAY_BOOL("output_aov",need_aov) REPLAY_BOOL("optix_show_background",show_background)
                        REPLAY_INT("optix-sharc-update-spacing",sharc_spacing) REPLAY_FLOAT("optix-sharc-scene-scale",sharc_scale)
                        REPLAY_INT("optix-sharc-accumulation-frames",sharc_accumulation) REPLAY_INT("optix-sharc-stale-frames",sharc_stale)
                        REPLAY_FLOAT("optix-sharc-roughness-min",sharc_roughness) REPLAY_BOOL("optix-sharc-debug",sharc_debug)
                        REPLAY_BOOL("optix-sharc-material-demodulation",sharc_demodulation) REPLAY_BOOL("optix-sharc-sh-encoding",sharc_sh)
#undef REPLAY_INT
#undef REPLAY_BOOL
#undef REPLAY_FLOAT
                        if(f[cr::picking]!=0) {
                            ClickPosInfo info{};info.eventCamx=float(f[cr::click_x]+.5)/float(f[cr::width]);info.eventCamy=float(f[cr::height]-f[cr::click_y]-.5)/float(f[cr::height]);
                            info.eventType=QEvent::MouseButtonPress;info.eventButtons=f[cr::picking]==1?Qt::MiddleButton:Qt::LeftButton;
                            on_send_clickinfo_to_optix(info);
                        }
                    } else zenovis::camera_session::clearReplay();
                    const float t = step.value("interpolate", false) ? float(tick)/ticks : 1.f;
                    scene->camera->placeCamera(glm::mix(original.m_pos,target.m_pos,t),glm::slerp(original.m_rotation,target.m_rotation,t));
                    scene->camera->m_fov = glm::mix(original.m_fov,target.m_fov,t);
                    const int pickEvery=step.value("pickEvery",0);
                    if(pickEvery>0 && (tick-1)%pickEvery==0) {
                        ClickPosInfo info{};info.eventCamx=.5f;info.eventCamy=.5f;
                        info.eventType=QEvent::MouseButtonPress;info.eventButtons=Qt::MiddleButton;
                        on_send_clickinfo_to_optix(info);
                    }
                    if (step.value("resourceCheckpoint",script.value("resourceCheckpoints",true)) && (tick == 1 || tick == ticks))
                        options.set2("optix-test-resource-checkpoint", label.toStdString()+"-"+std::to_string(tick));
                    if (step.contains("capture") && std::find(step.at("capture").begin(),step.at("capture").end(),tick)!=step.at("capture").end())
                        options.set2("optix-test-linear-output",directory.filePath(label+QString("-tick-%1.pfm").arg(tick)).toStdString());
                    updateFrame();
                }
                if(script.value("logSteps",true))zeno::log_info("[viewport script] end {}",label.toStdString());
            }
        }
        if(cameraSession)zeno::log_info("[camera session replay] frames={}, paced={}, maxLateMs={}",replayFrames,script.value("paced",true),maxReplayLateMs);
        if (interactiveOnly) m_renderImg.save(QString::fromStdString(record_file));
    }
    // Opt-in regression harness: exercise the actual interactive worker,
    // including readback and QImage conversion, with optional camera panning.
    const int viewportIterations=qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_BENCHMARK_FRAMES");
    if(viewportIterations>0 && viewportIterations<=1000) {
        scene->drawOptions->needRefresh=true;
        const float panStep=qEnvironmentVariable("ZENO_OPTIX_VIEWPORT_PAN_STEP").toFloat();
        const float dollyStep=qEnvironmentVariable("ZENO_OPTIX_VIEWPORT_DOLLY_STEP").toFloat();
        const auto originalPosition=scene->camera->m_pos;
        const auto originalRotation=scene->camera->m_rotation;
        const float originalFov=scene->camera->m_fov;
        auto targetCamera=*scene->camera;
        const auto endCamera=qEnvironmentVariable("ZENO_OPTIX_VIEWPORT_CAMERA_END");
        if (!endCamera.isEmpty()) {
            const auto view=Json::parse(endCamera.toStdString());
            const auto p=view.at("position").get<std::array<float,3>>();
            const auto l=view.at("lookat").get<std::array<float,3>>();
            const auto u=view.at("up").get<std::array<float,3>>();
            const glm::vec3 pos(p[0],p[1],p[2]), up(u[0],u[1],u[2]);
            const auto direction=glm::normalize(glm::vec3(l[0],l[1],l[2])-pos);
            targetCamera.placeCamera(pos,direction,glm::normalize(glm::cross(glm::normalize(glm::cross(direction,up)),direction)));
            targetCamera.m_fov=view.at("fov").get<float>();
        }
        const auto right=scene->camera->m_rotation*glm::vec3(1,0,0);
        const auto backward=scene->camera->m_rotation*glm::vec3(0,0,1);
        zeno::log_info("[viewport benchmark] motion ticks={}", viewportIterations);
        for(int iteration=0;iteration<viewportIterations;++iteration) {
            if (!endCamera.isEmpty()) {
                const float t=float(iteration+1)/float(viewportIterations);
                scene->camera->placeCamera(glm::mix(originalPosition,targetCamera.m_pos,t),
                    glm::slerp(originalRotation,targetCamera.m_rotation,t));
                scene->camera->m_fov=glm::mix(originalFov,targetCamera.m_fov,t);
            } else if(panStep!=0 || dollyStep!=0)
                scene->camera->setPos(originalPosition+(right*panStep+backward*dollyStep)*float(iteration+1));
            updateFrame();
            if (qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_CAPTURE_MOTION") == 1 &&
                (iteration % 20 == 0 || iteration == viewportIterations - 1))
                m_renderImg.save(QFileInfo(QString::fromStdString(record_file)).absoluteDir().filePath(
                    QString("motion-%1.png").arg(iteration, 4, 10, QChar('0'))));
        }
        const int settleIterations=qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_SETTLE_FRAMES");
        zeno::log_info("[viewport benchmark] hold ticks={}", settleIterations);
        for(int iteration=0;iteration<std::clamp(settleIterations,0,1000);++iteration) {
            updateFrame();
            if (qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_CAPTURE_HISTORY") == 1 &&
                (iteration == 0 || iteration == 1 || iteration == 4 || iteration == 15 || iteration == 31 || iteration == 63 || iteration == settleIterations - 1))
                m_renderImg.save(QFileInfo(QString::fromStdString(record_file)).absoluteDir().filePath(
                    QString("history-%1.png").arg(iteration, 4, 10, QChar('0'))));
        }
        zeno::log_info("[viewport benchmark] complete");
        if (interactiveOnly) m_renderImg.save(QString::fromStdString(record_file));
    }
    // Exercise the same reset() used by Alt+G, then return to the saved view.
    // Opt-in only; ordinary interactive camera handling does not enter here.
    if (qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_TEST_CAMERA_RESET") == 1) {
        const auto savedCamera = *scene->camera;
        const int count = std::clamp(qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_RESET_TICKS"), 1, 1000);
        const auto exercise = [&](const char* label) {
            zeno::log_info("[camera reset regression] {}", label);
            scene->drawOptions->needRefresh = true;
            for (int i = 0; i < count; ++i) updateFrame();
            m_renderImg.save(QFileInfo(QString::fromStdString(record_file)).absoluteDir().filePath(
                QString("camera-%1.png").arg(label)));
        };
        scene->camera->reset();
        exercise("reset");
        *scene->camera = savedCamera;
        exercise("restore");
        zeno::log_info("[camera reset regression] complete");
    }
    // Opt-in lifecycle regression: switch a live demand loader to strict
    // offline retries, then resume its interactive submission policy.
    if (qEnvironmentVariableIntValue("ZENO_OPTIX_VIEWPORT_TEST_OFFLINE_SWITCH") == 1) {
        zeno::log_info("[viewport offline switch] begin");
        const auto path=record_file+".post-viewport."+extname;
        if (qEnvironmentVariableIntValue("ZENO_OPTIX_LINEAR_CAPTURE") == 1)
            zeno::getSession().userData().set2("optix-test-linear-output",path+".pfm");
        m_zenoVis->getSession()->do_screenshot(path,extname,true);
        zeno::log_info("[viewport offline switch] resume");
        updateFrame();
        zeno::log_info("[viewport offline switch] complete");
    }
    m_zenoVis->getSession()->set_window_size(x, y);

    //todo: emit some signal to main thread(ui)
    emit sig_frameRecordFinished(frame);

    int w = 0, h = 0;
    const void *data = m_zenoVis->getSession()->get_scene()->getOptixImg(w, h);
    if (copyViewportImage(data, w, h))
        publishViewportImage(QSize(w, h), true);
    return true;
}

void OptixWorker::onSetLoopPlaying(bool enbale)
{
    m_zenoVis->setLoopPlaying(enbale);
}

void OptixWorker::stop()
{
    m_pTimer->stop();
}

void OptixWorker::work()
{
    // Match persisted Preferences when starting/resuming after graph runs.
    initializeOptixRenderSettings(m_zenoVis);
    initializeCameraSessionFromEnvironment();
    m_pTimer->start(m_sampleFeq);
}

QImage OptixWorker::renderImage() const
{
    return m_renderImg;
}

void OptixWorker::publishViewportImage(QSize renderResolution, bool recording)
{
    const auto lodStatus=QString::fromStdString(zeno::getSession().userData().get2<std::string>("optix-clas-lod-status","No CLAS asset"));
    if(!m_frameMailbox) { emit clasLodStatus(lodStatus);emit renderIterate(m_renderImg,renderResolution,recording);return; }
    const double start=zeno::framecapture::enabled()?zeno::framecapture::nowMs():0;
    if(m_frameMailbox->publish(m_renderImg,lodStatus,renderResolution,recording))emit viewportFrameReady();
    if(zeno::framecapture::enabled()) {
        const auto s=m_frameMailbox->stats();
        static thread_local zeno::framecapture::Recorder recorder("qt-frame-publication","published,delivered,replaced,notifications,pending",true);
        recorder.record(start,zeno::framecapture::nowMs()-start,
            {double(s.published),double(s.delivered),double(s.replaced),double(s.notifications),double(s.pending)});
    }
}

void OptixWorker::needUpdateCamera()
{
    //todo: update reason.
    //m_zenoVis->getSession()->get_scene()->drawOptions->needUpdateGeo = false;	//just for teset.
    m_zenoVis->getSession()->get_scene()->drawOptions->needRefresh = true;
    m_pTimer->start(m_sampleFeq);
}
void OptixWorker::onCaptureCameraInput(double timestamp) {
    m_captureCameraInputMs=timestamp;
    static thread_local zeno::framecapture::Recorder recorder("camera-queue","input_ms",true);
    const double now=zeno::framecapture::nowMs();recorder.record(now,now-timestamp,{timestamp});
}

void OptixWorker::onCleanUpScene()
{
    m_zenoVis->cleanUpScene();
}

void OptixWorker::onCleanUpView()
{
    m_zenoVis->cleanupView();
}

void OptixWorker::onSetBackground(bool bShowBg)
{
    auto& ud = zeno::getSession().userData();
    ud.set2("optix_show_background", bShowBg);

    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);
    //scene->objectsMan->needUpdateLight = true;
    //scene->drawOptions->simpleRender = true;

    if (auto engine = scene->renderMan->getEngine("optx")) {
		engine->showBackground(bShowBg);
	}

    //updateFrame();
}

void OptixWorker::onSetSampleNumber(int sample_number) {
    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);
    scene->drawOptions->num_samples = sample_number;
    updateFrame();
}

void OptixWorker::onResetSharcCache()
{
    zeno::getSession().userData().set2("optix-sharc-reset", true);
    zeno::getSession().userData().set2("optix-dlss-reset", true);
    if (m_zenoVis) {
        if (auto session = m_zenoVis->getSession()) {
            if (auto scene = session->get_scene()) {
                scene->drawOptions->needRefresh = true;
            }
        }
    }
    updateFrame();
}

void OptixWorker::onSetClasDebugView(int view)
{
    auto& ud = zeno::getSession().userData();
    ud.set2("optix-clas-debug-view", std::clamp(view, 0, 7));
    updateFrame();
}

void OptixWorker::onClearTextureResidency()
{
    zeno::getSession().userData().set2("optix-clas-clear-textures",true);
    if(m_zenoVis && m_zenoVis->getSession()->get_scene())
        m_zenoVis->getSession()->get_scene()->drawOptions->needRefresh=true;
    updateFrame();
}

void OptixWorker::onSetClasHistorySettings(bool keep, int samples)
{
    auto& ud = zeno::getSession().userData();
    ud.set2("optix-clas-keep-history", keep);
    ud.set2("optix-clas-history-limit", std::clamp(samples, 4, 256));
    updateFrame();
}

void OptixWorker::onSetClasTwoSidedOpaque(bool enabled)
{
    zeno::getSession().userData().set2("optix-clas-two-sided-opaque", enabled);
    updateFrame();
}

void OptixWorker::onSetClasLodSettings(bool adaptive, double pixelError)
{
    auto& ud = zeno::getSession().userData();
    ud.set2("optix-clas-adaptive-lod",adaptive);
    ud.set2("optix-clas-pixel-error",float(std::clamp(pixelError,0.,1024.)));
    zeno::log_info("CLAS runtime LOD: adaptive={}, pixelErrorOverride={}",adaptive,pixelError);
    updateFrame();
}

void OptixWorker::onSetDenoise(bool enabled)
{
    ZASSERT_EXIT(m_zenoVis);
    auto scene = m_zenoVis->getSession()->get_scene();
    ZASSERT_EXIT(scene);
    if (scene->drawOptions->denoise == enabled) {
        return;
    }
    scene->drawOptions->denoise = enabled;
    scene->drawOptions->needRefresh = true;
    zeno::getSession().userData().set2("optix-dlss-reset", true);
    updateFrame();
}

void OptixWorker::onSetRayTracingSettings(
    bool denoise,
    int maxBounce,
    bool enableSharc,
    bool sharcResetCache,
    int sharcDownscaleFactor,
    float sharcSceneScale,
    int sharcAccumulationFrameNum,
    int sharcStaleFrameNum,
    float sharcRoughnessMin,
    bool sharcDebugMode,
    bool sharcMaterialDemodulation,
    bool sharcSHEncoding)
{
    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);

    scene->drawOptions->denoise = denoise;
    scene->drawOptions->needRefresh = true;

    auto& userData = zeno::getSession().userData();
    applyDenoiserSettings();
    userData.set2("optix-dlss-reset",true);
    userData.set2("optix-max-bounce", maxBounce);
    userData.set2("optix-sharc", enableSharc);
    if (sharcResetCache) {
        userData.set2("optix-sharc-reset", true);
    }
    userData.set2("optix-sharc-update-spacing", sharcDownscaleFactor);
    userData.set2("optix-sharc-scene-scale", sharcSceneScale);
    userData.set2("optix-sharc-accumulation-frames", sharcAccumulationFrameNum);
    userData.set2("optix-sharc-stale-frames", sharcStaleFrameNum);
    userData.set2("optix-sharc-roughness-min", sharcRoughnessMin);
    userData.set2("optix-sharc-debug", sharcDebugMode);
    userData.set2("optix-sharc-material-demodulation", sharcMaterialDemodulation);
    userData.set2("optix-sharc-sh-encoding", sharcSHEncoding);
    updateFrame();
}

void OptixWorker::onSendOptixMessage(QString msg_str) {
    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);
    if(auto engine = scene->renderMan->getEngine("optx")) {
        std::string msg_std_str = msg_str.toStdString();
        Json msg = Json::parse(msg_std_str);
        if (msg["MessageType"] == "Xform" && !msg.contains("Resolution")) {
            auto res = m_zenoVis->m_camera_control->res();
            msg["Resolution"] = {res.x(), res.y()};
        }
        engine->outlineInit(msg);
    }
}

void OptixWorker::on_send_clickinfo_to_optix(ClickPosInfo posinfo)
{
    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);
    if (auto engine = scene->renderMan->getEngine("optx")) {
        if (posinfo.eventType == QEvent::MouseButtonDblClick || posinfo.eventType == QEvent::MouseButtonPress && posinfo.eventButtons & Qt::LeftButton)
        {
            engine->getClickedId(posinfo.eventCamx, posinfo.eventCamy, [this, scene, posinfo](std::tuple<std::string, std::string, uint32_t> ids) {
                emit sig_sendClickId(ids, posinfo);
            });
        }
        else {
            engine->getClickedPos(posinfo.eventCamx, posinfo.eventCamy, [this, scene, posinfo](glm::vec3 posWS) {
                auto const& cam = *scene->camera;
                if (posWS == glm::vec3()) {
                    emit sig_sendClickPos({}, posinfo);
                } else {
                    posWS += cam.m_pos;
                    emit sig_sendClickPos(posWS, posinfo);
                }
            });
        }
    }
}

static void modify_hdrsky_value(const std::string &node_uuid, glm::vec3 rot_value) {
    if (node_uuid.empty()) {
        return;
    }
    auto main = zenoApp->getMainWindow();
    ZASSERT_EXIT(main);
    auto editor = main->getAnyEditor();
    ZASSERT_EXIT(editor);
    auto view = editor->getCurrentSubGraphView();
    ZASSERT_EXIT(view);
    auto scene = view->scene();
    ZASSERT_EXIT(scene);

    IGraphsModel* pModel = GraphsManagment::instance().currentModel();
    ZASSERT_EXIT(pModel);
    QModelIndex subgIdx = scene->subGraphIndex();
    ZASSERT_EXIT(subgIdx.isValid());
    QModelIndex multilinestrIdx = pModel->index(QString::fromStdString(node_uuid), subgIdx);
    if (!multilinestrIdx.isValid()) {
        return;
    }
    zeno::scope_exit scope([=]() { pModel->endTransaction(); });
    INPUT_SOCKETS inputs = multilinestrIdx.data(ROLE_INPUTS).value<INPUT_SOCKETS>();
    PARAM_UPDATE_INFO info;
    UI_VECTYPE vec({
       rot_value[0]
       , rot_value[1]
       , rot_value[2]
    });
    INPUT_SOCKET rotation3d = inputs["rotation3d"];
    info.name = "rotation3d";
    info.oldValue = rotation3d.info.defaultValue;
    info.newValue = QVariant::fromValue(vec);
    pModel->updateSocketDefl(QString::fromStdString(node_uuid), info, subgIdx, true);
}

void OptixWorker::onSetData(
    float aperture,
    float shutter_speed,
    float iso,
    int renderRatio,
    bool aces,
    bool exposure,
    bool panorama_camera,
    bool panorama_vr180,
    float pupillary_distance
) {
//    zeno::log_info("I am in optix thread, now I want to set value {}", iso);
    auto scene = m_zenoVis->getSession()->get_scene();
    scene->camera->zOptixCameraSettingInfo.aperture = aperture;
    scene->camera->zOptixCameraSettingInfo.shutter_speed = shutter_speed;
    scene->camera->zOptixCameraSettingInfo.iso = iso;
    scene->camera->zOptixCameraSettingInfo.renderRatio = renderRatio;
    scene->camera->zOptixCameraSettingInfo.aces = aces;
    scene->camera->zOptixCameraSettingInfo.exposure = exposure;
    scene->camera->zOptixCameraSettingInfo.panorama_camera = panorama_camera;
    scene->camera->zOptixCameraSettingInfo.panorama_vr180 = panorama_vr180;
    scene->camera->zOptixCameraSettingInfo.pupillary_distance = pupillary_distance;
    scene->drawOptions->needRefresh = true;
}

ZOptixViewport::ZOptixViewport(QWidget* parent)
    : QWidget(parent)
    , m_zenovis(nullptr)
    , m_camera(nullptr)
    , updateLightOnce(false)
    , m_bMovingCamera(false)
    , m_worker(nullptr)
    , m_pauseRenderDally(new QTimer)
{
    setMouseTracking(true);
    m_zenovis = new Zenovis(this);

    setFocusPolicy(Qt::ClickFocus);

    connect(m_zenovis, &Zenovis::objectsUpdated, this, [=](int frameid) {
        auto mainWin = zenoApp->getMainWindow();
        //if (mainWin)
        //    emit mainWin->visObjectsUpdated(this, frameid);
    });

    // The GUI can be waiting for this worker during a graph switch or close.
    // Timeline notifications must never wait for the GUI to dispatch them.
    connect(m_zenovis, &Zenovis::frameUpdated, this, [=](int frameid) {
        if (!m_thdOptix.isRunning())
            return;
        auto mainWin = zenoApp->getMainWindow();
        if (mainWin) {
            bool hasglViewport = false;
            for (auto view: mainWin->viewports()) {
                if (view->isGLViewport() && view->isVisible()) {
                    hasglViewport = true;
                    break;
                }
            }
            if (!hasglViewport) {//有visible的gl窗口，则不更新timeline
                emit mainWin->visFrameUpdated(false, frameid);
            }
        }
    }, Qt::QueuedConnection);
    
    //初始化timeline置为起始帧
    auto mainWin = zenoApp->getMainWindow();
    ZASSERT_EXIT(mainWin);
    mainWin->onSetTimelineValue();

    //fake GL
    m_zenovis->initializeGL();
    m_zenovis->setCurrentFrameId(0);    //correct frame automatically.

    m_camera = new CameraControl(m_zenovis, nullptr, nullptr, this);
    m_zenovis->m_camera_control = m_camera;

    const char *e = "optx";
    m_zenovis->getSession()->set_render_engine(e);

    auto scene = m_zenovis->getSession()->get_scene();

    m_worker = new OptixWorker(m_zenovis);
    m_frameMailbox=std::make_shared<ViewportFrameMailbox>();
    m_worker->setFrameMailbox(m_frameMailbox);
    m_worker->moveToThread(&m_thdOptix);
    connect(&m_thdOptix, &QThread::finished, m_worker, &QObject::deleteLater);
    connect(&m_thdOptix, &QThread::started, m_worker, &OptixWorker::work);
    connect(m_worker, &OptixWorker::viewportFrameReady, this, [this]() {
        const double start=zeno::framecapture::enabled()?zeno::framecapture::nowMs():0;
        auto frame=m_frameMailbox->take();
        if(!frame)return;
        // A frame published before a resize may arrive after the new menu choice.
        if (!frame->recording && m_targetRenderResolution.isValid() && frame->renderResolution != m_targetRenderResolution) return;
        m_renderImage = std::move(frame->image);
        m_clasLodStatus=std::move(frame->lodStatus);
        m_frameRenderResolution = frame->renderResolution;
        m_recordingFrame = frame->recording;
        gizmo_id_buffer = QImage();
        update();
        if(zeno::framecapture::enabled()) {
            const double ready=m_renderImage.text("zeno-frame-ready-ms").toDouble();
            static thread_local zeno::framecapture::Recorder recorder("qt-frame-delivery","frame_sequence,ready_ms,age_ms",true);
            recorder.record(start,zeno::framecapture::nowMs()-start,
                {double(frame->sequence),ready,ready>0?start-ready:0.});
        }
    });
    connect(m_worker, &OptixWorker::sig_sendToOptixViewport, this, [=](QString const &content) {
        Json message = Json::parse(content.toStdString());
        if (message["MessageType"] == "SetGizmoAxis") {
            glm::mat4 mat = glm::mat4(1);
            auto const &r0 = message["r0"];
            auto const &r1 = message["r1"];
            auto const &r2 = message["r2"];
            auto const &t  = message["t"];
            mat[0] = {r0[0], r0[1], r0[2], 0.0f};
            mat[1] = {r1[0], r1[1], r1[2], 0.0f};
            mat[2] = {r2[0], r2[1], r2[2], 0.0f};
            mat[3] = { t[0],  t[1],  t[2], 1.0f};
            this->axis_coord = mat;
        }
        else if (message["MessageType"] == "HDRSky2") {
            this->hdr_sky_2 = message["Content"];
        }
        else if (message["MessageType"] == "SetHDRSky2") {
            auto x = float(message["Content"][0]);
            auto y = float(message["Content"][1]);
            auto z = float(message["Content"][2]);
            if (hdr_sky_2.size()) {
                modify_hdrsky_value(hdr_sky_2, {x, y, z});
            }
        }
        else if (message["MessageType"] == "CleanupAssets") {
            this->mode = "";
            this->axis = "";
            this->try_axis = "";
            this->hdr_sky_2 = "";
            this->local_space = true;
            this->axis_coord = std::nullopt;
            this->selected_item = "";
        }
    });

    connect(m_pauseRenderDally, &QTimer::timeout, [&](){
//        zeno::log_info("time out\n");
        auto scene = m_zenovis->getSession()->get_scene();
        scene->drawOptions->simpleRender = false;
        m_pauseRenderDally->stop();
        //std::cout << "SR: SimpleRender false, Active " << m_pauseRenderDally->isActive() << "\n";
    });

    connect(this, &ZOptixViewport::cameraAboutToRefresh, m_worker, &OptixWorker::needUpdateCamera);
    connect(this, &ZOptixViewport::captureCameraInput, m_worker, &OptixWorker::onCaptureCameraInput);
    connect(this, &ZOptixViewport::stopRenderOptix, m_worker, &OptixWorker::stop, Qt::BlockingQueuedConnection);
    connect(this, &ZOptixViewport::resumeWork, m_worker, &OptixWorker::work, Qt::BlockingQueuedConnection);
    connect(this, &ZOptixViewport::sigRecordVideo, m_worker, &OptixWorker::recordVideo, Qt::QueuedConnection);
    connect(this, &ZOptixViewport::sigscreenshoot, m_worker, &OptixWorker::screenShoot, Qt::QueuedConnection);
    connect(this, &ZOptixViewport::sig_setSafeFrames, m_worker, &OptixWorker::onSetSafeFrames);
    connect(this, &ZOptixViewport::sig_setViewportResolution, m_worker, &OptixWorker::onSetViewportResolution);

    connect(m_worker, &OptixWorker::sig_recordFinished, this, &ZOptixViewport::sig_recordFinished);
    connect(m_worker, &OptixWorker::sig_frameRecordFinished, this, &ZOptixViewport::sig_frameRecordFinished);
    connect(m_worker, &OptixWorker::sig_sendToOutline, this, &ZOptixViewport::sig_viewportSendToOutline);
    connect(m_worker, &OptixWorker::sig_sendToNodeEditor, this, &ZOptixViewport::sig_viewportSendToOutline);
    connect(m_worker, &OptixWorker::sig_sendToXformPanel, this, &ZOptixViewport::sig_viewportSendToXformPanel);

    connect(this, &ZOptixViewport::sig_switchTimeFrame, m_worker, &OptixWorker::onFrameSwitched);
    connect(this, &ZOptixViewport::sig_togglePlayButton, m_worker, &OptixWorker::onPlayToggled);
    connect(this, &ZOptixViewport::sig_setRunType, m_worker, &OptixWorker::setRenderSeparately);
    connect(this, &ZOptixViewport::sig_setLoopPlaying, m_worker, &OptixWorker::onSetLoopPlaying);
    connect(this, &ZOptixViewport::sig_setSlidFeq, m_worker, &OptixWorker::onSetSlidFeq);
    connect(this, &ZOptixViewport::sig_modifyLightData, m_worker, &OptixWorker::onModifyLightData);
    connect(this, &ZOptixViewport::sig_updateCameraProp, m_worker, &OptixWorker::onUpdateCameraProp);
    connect(this, &ZOptixViewport::sig_cleanUpScene, m_worker, &OptixWorker::onCleanUpScene);
    connect(this, &ZOptixViewport::sig_cleanUpView, m_worker, &OptixWorker::onCleanUpView);
    connect(this, &ZOptixViewport::sig_setBackground, m_worker, &OptixWorker::onSetBackground);
    connect(this, &ZOptixViewport::sig_setSampleNumber, m_worker, &OptixWorker::onSetSampleNumber);
    connect(this, &ZOptixViewport::sig_resetSharcCache, m_worker, &OptixWorker::onResetSharcCache);
    connect(this, &ZOptixViewport::sig_clearTextureResidency, m_worker, &OptixWorker::onClearTextureResidency);
    connect(this, &ZOptixViewport::sig_setClasDebugView, m_worker, &OptixWorker::onSetClasDebugView);
    connect(this, &ZOptixViewport::sig_setClasHistorySettings, m_worker, &OptixWorker::onSetClasHistorySettings);
    connect(this, &ZOptixViewport::sig_setClasTwoSidedOpaque, m_worker, &OptixWorker::onSetClasTwoSidedOpaque);
    connect(this, &ZOptixViewport::sig_setClasLodSettings, m_worker, &OptixWorker::onSetClasLodSettings);
    connect(m_worker, &OptixWorker::clasLodStatus, this, [this](const QString& status) { m_clasLodStatus=status; });
    connect(this, &ZOptixViewport::sig_setDenoise, m_worker, &OptixWorker::onSetDenoise);
    connect(this, &ZOptixViewport::sig_setRayTracingSettings, m_worker, &OptixWorker::onSetRayTracingSettings);
    connect(this, &ZOptixViewport::sig_setdata_on_optix_thread, m_worker, &OptixWorker::onSetData);

    connect(this, &ZOptixViewport::sig_sendOptixMessage, m_worker, &OptixWorker::onSendOptixMessage, Qt::QueuedConnection);

    connect(this, &ZOptixViewport::sig_send_clickinfo_to_optix, m_worker, &OptixWorker::on_send_clickinfo_to_optix, Qt::QueuedConnection);
    connect(m_worker, &OptixWorker::sig_sendClickId, this, &ZOptixViewport::on_sendClickId_received, Qt::QueuedConnection);
    connect(m_worker, &OptixWorker::sig_sendClickPos, this, &ZOptixViewport::on_sendClickPos_received, Qt::QueuedConnection);

    setRenderSeparately(RunALL);
    m_thdOptix.start();
}

ZOptixViewport::~ZOptixViewport()
{
    m_thdOptix.quit();
    m_thdOptix.wait();
}

zenovis::ZOptixCameraSettingInfo ZOptixViewport::getdata_from_optix_thread()
{
    auto scene = m_zenovis->getSession()->get_scene();
    return scene->camera->zOptixCameraSettingInfo;
}

void ZOptixViewport::setdata_on_optix_thread(zenovis::ZOptixCameraSettingInfo value)
{
//    zeno::log_info("setdata_on_optix_thread {}", value.iso);
    emit sig_setdata_on_optix_thread(
            value.aperture,
            value.shutter_speed,
            value.iso,
            value.renderRatio,
            value.aces,
            value.exposure,
            value.panorama_camera,
            value.panorama_vr180,
            value.pupillary_distance
    );
}

void ZOptixViewport::setSimpleRenderOption()
{
    auto scene = m_zenovis->getSession()->get_scene();
    scene->drawOptions->simpleRender = true;
    m_pauseRenderDally->stop();
    m_pauseRenderDally->start(3*1000);  // Second to millisecond
}

void ZOptixViewport::setRenderSeparately(runType runtype) {
    emit sig_setRunType((int)runtype);
}

void ZOptixViewport::cameraLookTo(zenovis::CameraLookToDir dir)
{
    m_camera->lookTo(dir);
}

Zenovis* ZOptixViewport::getZenoVis() const
{
    return m_zenovis;
}

bool ZOptixViewport::isCameraMoving() const
{
    return m_bMovingCamera;
}

void ZOptixViewport::updateCamera()
{
    if(zeno::framecapture::enabled()) {
        const double now=zeno::framecapture::nowMs();
        setProperty("zeno-camera-input-ms",now);
        emit captureCameraInput(now);
    }
    emit cameraAboutToRefresh();
}

void ZOptixViewport::noteCameraInput(int kind)
{
    if(!zeno::framecapture::enabled())return;
    const double now=zeno::framecapture::nowMs();
    setProperty("zeno-camera-input-ms",now);
    m_frameMailbox->noteInput(now);
    static thread_local zeno::framecapture::Recorder recorder("camera-input","kind",true);
    recorder.record(now,0,{double(kind)});
}

void ZOptixViewport::killThread()
{
    // Quitting the event loop also stops the worker's timer. A blocking
    // stop request cannot be delivered once that loop has exited.
    m_thdOptix.quit();
    m_thdOptix.wait();
}

void ZOptixViewport::setSlidFeq(int feq)
{
    emit sig_setSlidFeq(feq);
}

void ZOptixViewport::cleanUpScene()
{
    emit sig_cleanUpScene();
}

void ZOptixViewport::cleanupView()
{
    emit sig_cleanUpView();
}

void ZOptixViewport::modifyLightData(UI_VECTYPE pos, UI_VECTYPE scale, UI_VECTYPE rotate, UI_VECTYPE color, float intensity, QString name, UI_VECTYPE skipParam)
{
    emit sig_modifyLightData(pos, scale, rotate, color, intensity, name, skipParam);
}

void ZOptixViewport::stopRender()
{
    emit stopRenderOptix();
}

void ZOptixViewport::resumeRender()
{
    emit resumeWork();
}

void ZOptixViewport::recordVideo(VideoRecInfo recInfo)
{
    emit sigRecordVideo(recInfo);
}

void ZOptixViewport::screenshoot(QString path, QString type, int resx, int resy)
{
    std::string sType = type.toStdString();
    // bool ret = m_renderImage.save(path, sType.c_str());
    // if (!ret)
    // {
        //meet some unsupported type by QImage.
        emit sigscreenshoot(path, type, resx, resy);
    // }
}

void ZOptixViewport::cancelRecording(VideoRecInfo recInfo)
{
    m_worker->cancelRecording();
}

void ZOptixViewport::onFrameRunFinished(int frame)
{
    emit sig_frameRunFinished(frame);
}

void ZOptixViewport::on_sendClickId_received(const OPTIX_CLICKID& ids, ClickPosInfo posinfo)
{
    if (QEvent::MouseButtonPress && posinfo.eventButtons & Qt::LeftButton) {
        m_camera->click_id_prim_selected(ids);
    }
    else if (posinfo.eventType == QEvent::MouseButtonDblClick) {
        m_camera->click_id_activate_matnode(ids);
    }
}

void ZOptixViewport::on_sendClickPos_received(const std::optional<glm::vec3>& pos, ClickPosInfo posinfo)
{
    if (posinfo.eventType == QEvent::Wheel)
    {
        m_camera->click_pos_wheel(pos, posinfo);
    }
    else if (QEvent::MouseButtonPress && ((posinfo.eventButtons & Qt::LeftButton) == 0))
    {
        m_camera->click_pos_set_pivot(pos);
    }
}

void ZOptixViewport::updateCameraProp(float aperture, float disPlane, UI_VECTYPE skipParam)
{
    emit sig_updateCameraProp(aperture, disPlane, skipParam);
}

void ZOptixViewport::updatePerspective()
{
    m_camera->updatePerspective();
}
void ZOptixViewport::setCameraScale(const int scale)
{
    m_camera->setScale(scale);
}
void ZOptixViewport::setCameraRes(const QVector2D& res)
{
    m_camera->setRes(res);
}

void ZOptixViewport::setSafeFrames(bool bLock, int nx, int ny)
{
    m_fixedRenderResolution = bLock && nx > 0 && ny > 0 ? QSize(nx, ny) : QSize();
    gizmo_id_buffer = QImage();
    emit sig_setSafeFrames(bLock, nx, ny);
    requestRenderSize();
    update();
}

void ZOptixViewport::requestRenderSize()
{
    const qreal ratio = devicePixelRatioF();
    m_targetRenderResolution = m_fixedRenderResolution.isValid() ? m_fixedRenderResolution :
        QSize(qMax(1, qRound(width() * ratio)), qMax(1, qRound(height() * ratio)));
    if (m_worker) {
        emit sig_setViewportResolution(m_targetRenderResolution);
    } else if (m_zenovis && m_zenovis->getSession()) {
        // CameraControl also calls this during construction, before the worker exists.
        m_zenovis->getSession()->set_window_size(m_targetRenderResolution.width(), m_targetRenderResolution.height());
        m_zenovis->getSession()->look_perspective();
    }
}

ViewportImageMapping ZOptixViewport::imageMapping() const
{
    return ViewportImageMapping(size(), m_frameRenderResolution, devicePixelRatioF());
}

bool ZOptixViewport::imageReady() const
{
    return !m_recordingFrame && !m_renderImage.isNull() && m_frameRenderResolution == m_targetRenderResolution;
}

QColor ZOptixViewport::gizmoAt(QPointF position) const
{
    const qreal ratio = gizmo_id_buffer.devicePixelRatioF();
    const QPoint pixel(qFloor(position.x() * ratio), qFloor(position.y() * ratio));
    if (gizmo_id_buffer.isNull() || !gizmo_id_buffer.rect().contains(pixel)) return QColor(Qt::black);
    return gizmo_id_buffer.pixelColor(pixel);
}

void ZOptixViewport::setNumSamples(int samples)
{
    auto scene = m_zenovis->getSession()->get_scene();
    if (scene) {
        scene->drawOptions->num_samples = samples;
    }
}

void ZOptixViewport::showBackground(bool bShow)
{
    emit sig_setBackground(bShow);
}

void ZOptixViewport::setSampleNumber(int sample_number)
{
    emit sig_setSampleNumber(sample_number);
}

void ZOptixViewport::resetSharcCache()
{
    emit sig_resetSharcCache();
}

void ZOptixViewport::setClasDebugView(int view)
{
    emit sig_setClasDebugView(view);
}

void ZOptixViewport::clearTextureResidency()
{
    emit sig_clearTextureResidency();
}

void ZOptixViewport::setClasHistorySettings(bool keep, int samples)
{
    emit sig_setClasHistorySettings(keep, samples);
}

void ZOptixViewport::setClasTwoSidedOpaque(bool enabled)
{
    emit sig_setClasTwoSidedOpaque(enabled);
}

void ZOptixViewport::setClasLodSettings(bool adaptive, double pixelError)
{
    emit sig_setClasLodSettings(adaptive,pixelError);
}

void ZOptixViewport::setDenoise(bool enabled)
{
    emit sig_setDenoise(enabled);
}

void ZOptixViewport::setRayTracingSettings(
    bool denoise,
    int maxBounce,
    bool enableSharc,
    bool sharcResetCache,
    int sharcDownscaleFactor,
    float sharcSceneScale,
    int sharcAccumulationFrameNum,
    int sharcStaleFrameNum,
    float sharcRoughnessMin,
    bool sharcDebugMode,
    bool sharcMaterialDemodulation,
    bool sharcSHEncoding)
{
    emit sig_setRayTracingSettings(
        denoise,
        maxBounce,
        enableSharc,
        sharcResetCache,
        sharcDownscaleFactor,
        sharcSceneScale,
        sharcAccumulationFrameNum,
        sharcStaleFrameNum,
        sharcRoughnessMin,
        sharcDebugMode,
        sharcMaterialDemodulation,
        sharcSHEncoding);
}

void ZOptixViewport::resizeEvent(QResizeEvent* event)
{
    QWidget::resizeEvent(event);
    QSize sz = event->size();

    int nx = sz.width();
    int ny = sz.height();

    float ratio = devicePixelRatioF();
    zeno::log_trace("nx={}, ny={}, dpr={}", nx, ny, ratio);
    m_camera->setRes(QVector2D(nx * ratio, ny * ratio));
    m_camera->updatePerspective();
    gizmo_id_buffer = QImage();
}

void ZOptixViewport::mousePressEvent(QMouseEvent* event)
{
    if (!imageReady() || !imageMapping().contains(event->localPos())) { event->ignore(); return; }
    if(event->button()==Qt::MidButton||event->button()==Qt::RightButton)noteCameraInput(0);
    if (event->button() == Qt::MidButton) {
        m_bMovingCamera = true;
        setSimpleRenderOption();
    }
    else if (event->button() == Qt::LeftButton) {
        m_bMovingNode = true;
        auto currentPos = event->localPos();
        start_pos = zeno::vec2f(currentPos.x(), currentPos.y());
        last_pos = start_pos;
        try_axis = {};
        axis.clear();

        if (!gizmo_id_buffer.isNull()) {
            auto gizmo_id = gizmoAt(currentPos);
            if (gizmo_id.isValid()) {
                auto gizmo_painted = gizmo_id.red();
                auto gizmo_mode = gizmo_id.green();
                auto gizmo_type = gizmo_id.blue();
                const auto found = gizmo_type_to_axis.find(gizmo_type);
                axis = found == gizmo_type_to_axis.end() ? "" : found->second;
                try_axis = axis;
            }
        }
        m_bMovingNode = !axis.empty();
        setSimpleRenderOption();
    } else if(event->button() == Qt::RightButton) {
        setSimpleRenderOption();
    }
    _base::mousePressEvent(event);
    if (!m_bMovingNode) m_camera->fakeMousePressEvent(event, this);
    update();
}

void ZOptixViewport::mouseReleaseEvent(QMouseEvent* event)
{
    if (event->button() == Qt::MidButton) {
        m_bMovingCamera = false;
    }
    else if (event->button() == Qt::LeftButton) {
        m_bMovingNode = false;
        start_pos = {};
        last_pos = {};
        try_axis = {};
    }
    _base::mouseReleaseEvent(event);
    m_camera->fakeMouseReleaseEvent(event);
    update();
}

void ZOptixViewport::mouseMoveEvent(QMouseEvent* event)
{
    if (!imageReady()) return;
    if (event->buttons() == Qt::NoButton) {
        if (!m_bMovingNode) {
            auto currentPos = event->localPos();
            if (!gizmo_id_buffer.isNull()) {
                auto gizmo_id = gizmoAt(currentPos);
                if (gizmo_id.isValid()) {
                    auto gizmo_painted = gizmo_id.red();
                    auto gizmo_mode = gizmo_id.green();
                    auto gizmo_type = gizmo_id.blue();
                    auto old_try_axis = try_axis;
                    const auto found = gizmo_type_to_axis.find(gizmo_type);
                    try_axis = found == gizmo_type_to_axis.end() ? "" : found->second;
                    if (old_try_axis != try_axis) {
                        update();
                    }
                }
            }
        }
        return;
    }
    if (m_bMovingNode) {
        auto currentPos = event->localPos();
        auto cur_pos = zeno::vec2f(currentPos.x(), currentPos.y());
        if (!last_pos.has_value()) {
            start_pos = cur_pos;
            last_pos = cur_pos;
            return;
        }
        auto delta = cur_pos - last_pos.value();
        Json msg;
        msg["MessageType"] = "Xform";
        msg["Mode"] = mode;
        msg["Axis"] = axis;
        msg["LocalSpace"] = local_space;
        msg["Delta"] = {delta[0], delta[1]};
        const auto imageRect = imageMapping().imageRect();
        msg["LastPos"] = {last_pos.value()[0] - imageRect.left(), last_pos.value()[1] - imageRect.top()};
        msg["CurPos"] = {cur_pos[0] - imageRect.left(), cur_pos[1] - imageRect.top()};
        msg["Resolution"] = {imageRect.width(), imageRect.height()};
        last_pos = cur_pos;
        auto msg_str = msg.dump();
        emit sig_sendOptixMessage(QString::fromStdString(msg_str));

        update();
        return;
    }
    if (event->button() == Qt::MidButton) {
        m_bMovingCamera = true;
    }
    setSimpleRenderOption();

    _base::mouseMoveEvent(event);
    if(event->buttons()&(Qt::MiddleButton|Qt::RightButton))noteCameraInput(1);
    m_camera->fakeMouseMoveEvent(event);
    update();
}

void ZOptixViewport::mouseDoubleClickEvent(QMouseEvent* event)
{
    if (!imageReady() || !imageMapping().contains(event->localPos())) { event->ignore(); return; }
    _base::mouseReleaseEvent(event);
    m_camera->fakeMouseDoubleClickEvent(event, this);
    update();
}

void ZOptixViewport::wheelEvent(QWheelEvent* event)
{
    if (!imageReady() || !imageMapping().contains(event->posF())) { event->ignore(); return; }
    m_bMovingCamera = true;
    //m_wheelEventDally->start(100);
    setSimpleRenderOption();

    _base::wheelEvent(event);
    noteCameraInput(2);
    m_camera->fakeWheelEvent(event, this);
    update();
}

void ZOptixViewport::keyPressEvent(QKeyEvent* event)
{
    _base::keyPressEvent(event);
    //qInfo() << event->key();
    ZenoSettingsManager &settings = ZenoSettingsManager::GetInstance();
    int key = settings.getShortCut(ShortCut_MovingHandler);
    int uKey = event->key();
    Qt::KeyboardModifiers modifiers = event->modifiers();
    if (modifiers & Qt::ShiftModifier) {
        uKey += Qt::SHIFT;
    }
    if (modifiers & Qt::ControlModifier) {
        uKey += Qt::CTRL;
    }
    if (modifiers & Qt::AltModifier) {
        uKey += Qt::ALT;
    }
    if (m_camera->fakeKeyPressEvent(uKey)) {
        noteCameraInput(3);
        zenoApp->getMainWindow()->updateViewport();
        return;
    }
    /*
    if (uKey == key)
        this->changeTransformOperation(0);
    key = settings.getShortCut(ShortCut_RevolvingHandler);
    if (uKey == key)
        this->changeTransformOperation(1);
    key = settings.getShortCut(ShortCut_ScalingHandler);
    if (uKey == key)
        this->changeTransformOperation(2);
    key = settings.getShortCut(ShortCut_CoordSys);
    if (uKey == key)
        this->changeTransformCoordSys();
    */

    key = settings.getShortCut(ShortCut_FrontView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::front_view);
    key = settings.getShortCut(ShortCut_RightView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::right_view);
    key = settings.getShortCut(ShortCut_VerticalView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::top_view);
    key = settings.getShortCut(ShortCut_InitViewPos);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::back_to_origin);

    key = settings.getShortCut(ShortCut_BackView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::back_view);
    key = settings.getShortCut(ShortCut_LeftView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::left_view);
    key = settings.getShortCut(ShortCut_UpwardView);
    if (uKey == key)
        this->cameraLookTo(zenovis::CameraLookToDir::bottom_view);

    key = settings.getShortCut(ShortCut_InitHandler);
    if (uKey == key)
        m_camera->resizeTransformHandler(0);
    key = settings.getShortCut(ShortCut_AmplifyHandler);
    if (uKey == key)
        m_camera->resizeTransformHandler(1);
    key = settings.getShortCut(ShortCut_ReduceHandler);
    if (uKey == key)
        m_camera->resizeTransformHandler(2);
    {
        auto old_mode = mode;
        if (uKey == Qt::Key_Escape) {
            mode = "";
        }
        else if(uKey == Qt::Key_E) {
            mode = (mode != "EasyScale")? "EasyScale": "Scale";
        }
        else if(uKey == Qt::Key_R) {
            if (selected_item.find("HDRSky") != std::string::npos) {
                mode = "SkyRot";
            }
            else {
                mode = (mode == "Rotate")? "RotateScreen": "Rotate";
            }
        }
        else if(uKey == Qt::Key_T) {
            mode = "Translate";
        }
        else if (uKey == Qt::Key_H) {
            mode = "SkyRot";
        }
//        zeno::log_info("{} -> {}", old_mode, mode);
    }
}

void ZOptixViewport::keyReleaseEvent(QKeyEvent* event)
{
    _base::keyReleaseEvent(event);
    int uKey = event->key();
    if (m_camera->fakeKeyReleaseEvent(uKey)) {
        return;
    }
}

void ZOptixViewport::paintEvent(QPaintEvent* event)
{
    const double start=zeno::framecapture::enabled()?zeno::framecapture::nowMs():0;
    QPainter painter(this);
    painter.fillRect(rect(), Qt::black);
    if (!m_renderImage.isNull())
    {
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(imageMapping().imageRect(), m_renderImage);
        if (imageReady()) {
            const qreal ratio = devicePixelRatioF();
            const QSize pixels(qMax(1, qRound(width() * ratio)), qMax(1, qRound(height() * ratio)));
            if (m_overlayImage.size() != pixels || m_overlayImage.devicePixelRatioF() != ratio) {
                m_overlayImage = QImage(pixels, QImage::Format_ARGB32_Premultiplied);
                m_overlayImage.setDevicePixelRatio(ratio);
            }
            m_overlayImage.fill(Qt::transparent);
            drawAxis(m_overlayImage);
            painter.drawImage(QPointF(0, 0), m_overlayImage);
        }
    }
    if(zeno::framecapture::enabled()&&!m_renderImage.isNull()) {
        static thread_local zeno::framecapture::Recorder recorder("qt-paint","ready_ms,input_ms,latest_input_ms",true);
        recorder.record(start,zeno::framecapture::nowMs()-start,{m_renderImage.text("zeno-frame-ready-ms").toDouble(),
            m_renderImage.text("zeno-camera-input-ms").toDouble(),property("zeno-camera-input-ms").toDouble()});
    }
}

std::tuple<std::string, std::string, bool> ZOptixViewport::get_srt_mode_axis() {
    return {mode, axis, local_space};
}

void ZOptixViewport::set_srt_mode_axis(const std::string &_mode, const std::string &_axis, bool _local_space) {
    mode = _mode;
    axis = _axis;
    local_space = _local_space;
    if (mode.size()) {
        zenoApp->getMainWindow()->statusbarShowMessage(zeno::format("Mode: {}, Axis: {}, local: {}", mode, axis, local_space));
    }
    else {
        zenoApp->getMainWindow()->statusbarShowMessage("");
    }
}

static glm::vec2 pos_ws2ss(glm::vec3 pos_WS, glm::mat4 const &vp_mat, glm::vec2 resolution) {

    auto pivot_CS = vp_mat * glm::vec4(pos_WS, 1.0f);
    glm::vec2 pivot_SS = (pivot_CS / pivot_CS[3]);
    pivot_SS = pivot_SS * 0.5f + 0.5f;
    pivot_SS[1] = 1 - pivot_SS[1];
    pivot_SS = pivot_SS * resolution;
    return pivot_SS;
}
static bool is_valid(glm::vec3 pos_WS, glm::mat4 const &vp_mat, glm::vec2 resolution) {

    auto pivot_CS = vp_mat * glm::vec4(pos_WS, 1.0f);
    float value = pivot_CS.z/pivot_CS.w;
    return value>-1 && value<1;
}
void draw_3d_segment_to_screen(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 p1_WS, glm::vec3 p2_WS, QColor color, float line_width, QColor color_id) {
    bool p1_valid = is_valid(p1_WS, vp_mat, resolution);
    bool p2_valid = is_valid(p1_WS, vp_mat, resolution);
    auto p1_SS = pos_ws2ss(p1_WS, vp_mat, resolution);
    auto p2_SS = pos_ws2ss(p2_WS, vp_mat, resolution);
    if(p1_valid==false || p2_valid==false)
        return;

    painter.setPen(QPen(color, line_width));
    painter.drawLine(p1_SS.x, p1_SS.y, p2_SS.x, p2_SS.y);
    painter2.setPen(QPen(color_id, line_width * 5));
    painter2.drawLine(p1_SS.x, p1_SS.y, p2_SS.x, p2_SS.y);
}

void draw_3d_point_to_screen(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 p1_WS, QColor color, float half_width, QColor color_id) {
    auto p1_SS = pos_ws2ss(p1_WS, vp_mat, resolution);
    if(is_valid(p1_WS, vp_mat, resolution)==false)
        return;
    painter.fillRect(p1_SS.x - half_width, p1_SS.y - half_width, half_width * 2, half_width * 2, color);
    painter2.fillRect(p1_SS.x - half_width, p1_SS.y - half_width, half_width * 2, half_width * 2, color_id);
}

void draw_2d_circle(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 p1_WS, QColor color, float radius, float line_width, QColor color_id) {
    auto p1_SS = pos_ws2ss(p1_WS, vp_mat, resolution);
    if(is_valid(p1_WS, vp_mat, resolution)==false)
        return;
    painter.setPen(QPen(color, line_width));
    painter.drawEllipse(QPointF(p1_SS.x, p1_SS.y), radius, radius);
    painter2.setPen(QPen(color_id, line_width * 2));
    painter2.drawEllipse(QPointF(p1_SS.x, p1_SS.y), radius, radius);
}

void draw_2d_circle_with_filled_id(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 p1_WS, QColor color, float radius, float line_width, QColor color_id) {
    auto p1_SS = pos_ws2ss(p1_WS, vp_mat, resolution);
    if(is_valid(p1_WS, vp_mat, resolution)==false)
        return;
    painter.setPen(QPen(color, line_width));
    painter.drawEllipse(QPointF(p1_SS.x, p1_SS.y), radius, radius);
    painter2.setBrush(QBrush(color_id));
    painter2.setPen(QPen(color_id, line_width * 2));
    painter2.drawEllipse(QPointF(p1_SS.x, p1_SS.y), radius, radius);
}
static void draw_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat
               , glm::vec3 center_WS, glm::vec3 e0, glm::vec3 e1, glm::vec3 e2
               , float axis_len, const std::string &try_axis, QColor id1, QColor id2, QColor id3
)
{
    auto x_axis_tip_WS = center_WS + e0 * axis_len;
    auto y_axis_tip_WS = center_WS + e1 * axis_len;
    auto z_axis_tip_WS = center_WS + e2 * axis_len;
    auto r_color = QColor(200, 50, 50);
    auto g_color = QColor(50, 200, 50);
    auto b_color = QColor(50, 50, 200);
    auto gray_color = QColor(200, 200, 200);
    auto l_r_color = QColor(255, 50, 50);
    auto l_g_color = QColor(50, 255, 50);
    auto l_b_color = QColor(50, 50, 255);
    auto white_color = QColor(255, 255, 255);
    for(int i=0;i<10;i++) {
        float t0 = ((float)i)/10.0f;
        float t1 = ((float)i + 1.0)/10.0f;
        glm::vec3 dir0 = x_axis_tip_WS - center_WS;
        glm::vec3 dir1 = y_axis_tip_WS - center_WS;
        glm::vec3 dir2 = z_axis_tip_WS - center_WS;
        auto px0 = center_WS + t0 * dir0;
        auto px1 = center_WS + t1 * dir0;
        auto py0 = center_WS + t0 * dir1;
        auto py1 = center_WS + t1 * dir1;
        auto pz0 = center_WS + t0 * dir2;
        auto pz1 = center_WS + t1 * dir2;
        draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, px0, px1,
                                  try_axis == "X" ? l_r_color : r_color, 2, id1);
        draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, py0, py1,
                                  try_axis == "Y" ? l_g_color : g_color, 2, id2);
        draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, pz0, pz1,
                                  try_axis == "Z" ? l_b_color : b_color, 2, id3);
    }

}
static void draw_translate_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat
               , glm::vec3 center_WS, glm::vec3 e0, glm::vec3 e1, glm::vec3 e2
               , float axis_len, const std::string &try_axis
) {
    auto x_axis_tip_WS = center_WS + e0 * axis_len;
    auto y_axis_tip_WS = center_WS + e1 * axis_len;
    auto z_axis_tip_WS = center_WS + e2 * axis_len;

    auto r_color = QColor(200, 50, 50);
    auto g_color = QColor(50, 200, 50);
    auto b_color = QColor(50, 50, 200);
    auto gray_color = QColor(200, 200, 200);

    auto l_r_color = QColor(255, 50, 50);
    auto l_g_color = QColor(50, 255, 50);
    auto l_b_color = QColor(50, 50, 255);
    auto white_color = QColor(255, 255, 255);
    draw_axis(painter, painter2, resolution, vp_mat, center_WS, e0, e1, e2, axis_len, try_axis,QColor(1, 1, 1), QColor(1, 1, 2),QColor(1, 1, 3));

    draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, center_WS, try_axis == "XYZ"? white_color: gray_color, 5, QColor(1, 1, 4));

    auto x_plane_tip_WS = center_WS + e1 * axis_len + e2 * axis_len;
    auto y_plane_tip_WS = center_WS + e0 * axis_len + e2 * axis_len;
    auto z_plane_tip_WS = center_WS + e0 * axis_len + e1 * axis_len;

    draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, x_plane_tip_WS, try_axis == "YZ"? l_r_color: r_color, 5, QColor(1, 1, 5));
    draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, y_plane_tip_WS, try_axis == "XZ"? l_g_color: g_color, 5, QColor(1, 1, 6));
    draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, z_plane_tip_WS, try_axis == "XY"? l_b_color: b_color, 5, QColor(1, 1, 7));
}

static void draw_display_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat
               , glm::vec3 center_WS, glm::vec3 e0, glm::vec3 e1, glm::vec3 e2
               , float axis_len
) {
    auto x_axis_tip_WS = center_WS + e0 * axis_len;
    auto y_axis_tip_WS = center_WS + e1 * axis_len;
    auto z_axis_tip_WS = center_WS + e2 * axis_len;

    auto r_color = QColor(200, 50, 50);
    auto g_color = QColor(50, 200, 50);
    auto b_color = QColor(50, 50, 200);
    draw_axis(painter, painter2, resolution, vp_mat, center_WS, e0, e1, e2, axis_len, "",QColor(0, 0, 0), QColor(0, 0, 0),QColor(0, 0, 0));
//    draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, center_WS, x_axis_tip_WS, r_color, 2, QColor(0, 0, 0));
//    draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, center_WS, y_axis_tip_WS, g_color, 2, QColor(0, 0, 0));
//    draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, center_WS, z_axis_tip_WS, b_color, 2, QColor(0, 0, 0));
}

static void draw_scale_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat
               , glm::vec3 center_WS, glm::vec3 e0, glm::vec3 e1, glm::vec3 e2
               , float axis_len, const std::string &try_axis, bool easy
) {
    auto x_axis_tip_WS = center_WS + e0 * axis_len;
    auto y_axis_tip_WS = center_WS + e1 * axis_len;
    auto z_axis_tip_WS = center_WS + e2 * axis_len;

    auto r_color = QColor(200, 50, 50);
    auto g_color = QColor(50, 200, 50);
    auto b_color = QColor(50, 50, 200);
    auto gray_color = QColor(200, 200, 200);

    auto l_r_color = QColor(255, 50, 50);
    auto l_g_color = QColor(50, 255, 50);
    auto l_b_color = QColor(50, 50, 255);
    auto white_color = QColor(255, 255, 255);
    if (!easy) {
        draw_axis(painter, painter2, resolution, vp_mat, center_WS, e0, e1, e2, axis_len, try_axis,QColor(1, 3, 1), QColor(1, 3, 2),QColor(1, 3, 3));

        auto x_plane_tip_WS = center_WS + e1 * axis_len + e2 * axis_len;
        auto y_plane_tip_WS = center_WS + e0 * axis_len + e2 * axis_len;
        auto z_plane_tip_WS = center_WS + e0 * axis_len + e1 * axis_len;

        draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, x_plane_tip_WS, try_axis == "YZ"? l_r_color: r_color, 5, QColor(1, 3, 5));
        draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, y_plane_tip_WS, try_axis == "XZ"? l_g_color: g_color, 5, QColor(1, 3, 6));
        draw_3d_point_to_screen(painter, painter2, resolution, vp_mat, z_plane_tip_WS, try_axis == "XY"? l_b_color: b_color, 5, QColor(1, 3, 7));
    }

    draw_2d_circle(painter, painter2, resolution, vp_mat, center_WS, try_axis == "XYZ"? white_color: gray_color, 50, 4, QColor(1, 3, 4));
}
void draw_circle(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 center, glm::vec3 e0, glm::vec3 e1, float radius, QColor color, int segment, QColor color_id) {
    float dtheta = glm::radians(360.0f / float(segment));
    for (int i = 0; i < segment; i++) {
        float theta0 = float(i) * dtheta;
        float theta1 = float(i + 1) * dtheta;
        glm::vec3 p0 = cosf(theta0) * e0 * radius + sinf(theta0) * e1 * radius + center;
        glm::vec3 p1 = cosf(theta1) * e0 * radius + sinf(theta1) * e1 * radius + center;
        draw_3d_segment_to_screen(painter, painter2, resolution, vp_mat, p0, p1, color, 2, color_id);
    }
}
void draw_rotation_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 center, glm::vec3 e0, glm::vec3 e1, glm::vec3 e2, float radius, const std::string &try_axis)
{
    auto r_color = QColor(200, 50, 50);
    auto g_color = QColor(50, 200, 50);
    auto b_color = QColor(50, 50, 200);

    auto l_r_color = QColor(255, 50, 50);
    auto l_g_color = QColor(50, 255, 50);
    auto l_b_color = QColor(50, 50, 255);

    draw_circle(painter, painter2, resolution, vp_mat, center, e1, e2, radius, try_axis == "X"? l_r_color: r_color, 30, QColor(1, 2, 1));
    draw_circle(painter, painter2, resolution, vp_mat, center, e0, e2, radius, try_axis == "Y"? l_g_color: g_color, 30, QColor(1, 2, 2));
    draw_circle(painter, painter2, resolution, vp_mat, center, e0, e1, radius, try_axis == "Z"? l_b_color: b_color, 30, QColor(1, 2, 3));
}

void draw_rotation_screen_axis(QPainter &painter, QPainter &painter2, glm::vec2 resolution, glm::mat4 vp_mat, glm::vec3 center, const std::string &try_axis)
{
    auto color_CameraUpRight = QColor(50, 50, 200);
    auto l_color_CameraUpRight = QColor(50, 50, 255);

    draw_2d_circle_with_filled_id(painter, painter2, resolution, vp_mat, center
                                  , try_axis == "CameraUpRight"? l_color_CameraUpRight: color_CameraUpRight, 50, 4, QColor(1, 2, 8));
}
void ZOptixViewport::drawAxis(QImage &img) {
    gizmo_id_buffer = QImage(img.size(), img.format());
    gizmo_id_buffer.setDevicePixelRatio(img.devicePixelRatioF());
    gizmo_id_buffer.fill(Qt::black);

    float axis_len = 1.0f / 10.0f;
    const auto imageRect = imageMapping().imageRect();
    auto resolution = glm::vec2(imageRect.width(), imageRect.height());
    auto scene = m_zenovis->getSession()->get_scene();
    auto vp_mat = scene->camera->get_proj_matrix() * scene->camera->get_view_matrix();

    if (hdr_sky_2.size() && mode == "SkyRot") {
        auto center_WS = m_camera->getPos() + m_camera->getViewDir() * 5.0f;
        auto scale_factor = glm::distance(m_camera->getPos(), center_WS);
        QPainter painter(&img);
        QPainter painter2(&gizmo_id_buffer);
        painter.translate(imageRect.topLeft()); painter2.translate(imageRect.topLeft());
        painter.setClipRect(QRectF(QPointF(), imageRect.size())); painter2.setClipRect(QRectF(QPointF(), imageRect.size()));
        draw_rotation_axis(painter, painter2, resolution, vp_mat, center_WS, {1,0,0}, {0,1,0}, {0,0,1}, scale_factor * axis_len, try_axis);
        painter.end();
        painter2.end();
        return;
    }
    if (axis_coord.has_value()) {
        auto center_WS = glm::vec3(axis_coord.value()[3]);
        auto scale_factor = glm::distance(m_camera->getPos(), center_WS);
        auto x_axis_dir = glm::normalize(glm::vec3(axis_coord.value()[0]));
        auto y_axis_dir = glm::normalize(glm::vec3(axis_coord.value()[1]));
        auto z_axis_dir = glm::normalize(glm::vec3(axis_coord.value()[2]));

        QPainter painter(&img);

        QPainter painter2(&gizmo_id_buffer);

        painter.translate(imageRect.topLeft()); painter2.translate(imageRect.topLeft());
        painter.setClipRect(QRectF(QPointF(), imageRect.size())); painter2.setClipRect(QRectF(QPointF(), imageRect.size()));

        if (mode=="") {
            //draw_display_axis(painter, painter2, resolution, vp_mat, center_WS, x_axis_dir, y_axis_dir, z_axis_dir, scale_factor * axis_len);
        }
        else if (mode == "Rotate") {
            draw_rotation_axis(painter, painter2, resolution, vp_mat, center_WS, x_axis_dir, y_axis_dir, z_axis_dir, scale_factor * axis_len, try_axis);
        }
        else if (mode == "RotateScreen") {
            draw_rotation_screen_axis(painter, painter2, resolution, vp_mat, center_WS, try_axis);
        }
        else if (mode == "Translate") {
            draw_translate_axis(painter, painter2, resolution, vp_mat, center_WS, x_axis_dir, y_axis_dir, z_axis_dir, scale_factor * axis_len, try_axis);
        }
        else if (mode == "Scale") {
            draw_scale_axis(painter, painter2, resolution, vp_mat, center_WS, x_axis_dir, y_axis_dir, z_axis_dir, scale_factor * axis_len, try_axis, false);
        }
        else if (mode == "EasyScale") {
            draw_scale_axis(painter, painter2, resolution, vp_mat, center_WS, x_axis_dir, y_axis_dir, z_axis_dir, scale_factor * axis_len, try_axis, true);
        }

        painter.end();
        painter2.end();

    }

}
