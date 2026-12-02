#include "optixviewport.h"
#include <QJsonArray>
#include <QJsonObject>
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
#include <glm/gtc/quaternion.hpp>
#include <zeno/funcs/ParseObjectFromUi.h>
#include "viewport/displaywidget.h"
#include <zenovis/RenderEngine.h>
#include <zenomodel/include/api.h>
#include <zenomodel/include/nodesmgr.h>
#include <zeno/utils/string.h>
#include <QtMath>

#include "viewport/zoptixviewport.h"
#include "nodesview/zenographseditor.h"
#include "nodesys/zenosubgraphscene.h"
#include <zenomodel/include/nodeparammodel.h>
#include <zenomodel/include/uihelper.h>


#include "tinygltf/json.hpp"
using Json = nlohmann::json;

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

OptixWorker::OptixWorker(Zenovis *pzenoVis)
    : QObject(nullptr)
    , m_zenoVis(pzenoVis)
    , m_bRecording(false)
    , m_pTimer(nullptr)
{
    m_pTimer = new QTimer(this);
    connect(m_pTimer, SIGNAL(timeout()), this, SLOT(updateFrame()));

    ZASSERT_EXIT(m_zenoVis);
    auto session = m_zenoVis->getSession();
    ZASSERT_EXIT(session);
    auto scene = session->get_scene();
    ZASSERT_EXIT(scene);

    auto& settings = ZenoSettingsManager::GetInstance();
    auto settingOr = [&settings](const char* name, const QVariant& fallback) {
        const QVariant value = settings.getValue(name);
        return value.isValid() ? value : fallback;
    };
    scene->drawOptions->denoise = settingOr(zsRayTracingDenoise, false).toBool();
    auto& userData = zeno::getSession().userData();
    applyDenoiserSettings();
    userData.set2("optix-max-bounce", settingOr(zsRayTracingMaxBounce, 4).toInt());
    userData.set2("optix-sharc", settingOr(zsEnableSharc, true).toBool());
    userData.set2("optix-sharc-update-spacing", settingOr(zsSharcDownscaleFactor, 5).toInt());
    userData.set2("optix-sharc-scene-scale", settingOr(zsSharcSceneScale, 50.0).toFloat());
    userData.set2("optix-sharc-accumulation-frames", settingOr(zsSharcAccumulationFrameNum, 20).toInt());
    userData.set2("optix-sharc-stale-frames", settingOr(zsSharcStaleFrameNum, 60).toInt());
    userData.set2("optix-sharc-roughness-min", settingOr(zsSharcRoughnessMin, 0.4).toFloat());
    userData.set2("optix-sharc-debug", settingOr(zsSharcDebugMode, false).toBool());
    userData.set2("optix-sharc-material-demodulation", settingOr(zsSharcMaterialDemodulation, false).toBool());
    userData.set2("optix-sharc-sh-encoding", settingOr(zsSharcSHEncoding, false).toBool());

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
}

OptixWorker::OptixWorker(QObject* parent)
    : QObject(parent)
    , m_zenoVis(nullptr)
    , m_pTimer(nullptr)
    , m_bRecording(false)
{
    //used by offline worker.
    m_pTimer = new QTimer(this);
    m_zenoVis = new Zenovis(this);

    //fake GL
    m_zenoVis->initializeGL();
    m_zenoVis->setCurrentFrameId(0);    //correct frame automatically.

    m_zenoVis->m_camera_control = new CameraControl(m_zenoVis, nullptr, nullptr, this);
    m_zenoVis->getSession()->set_render_engine("optx");
}

void OptixWorker::updateFrame()
{
    //avoid conflict.
    if (m_bRecording)
        return;

    m_zenoVis->paintGL();
    int w = 0, h = 0;
    void *data = m_zenoVis->getSession()->get_scene()->getOptixImg(w, h);
    if (!data || w <= 0 || h <= 0) return;
    // Keep preview downsampling in the renderer. Presentation scales the image
    // without a CPU loop that expands every pixel back to the viewport size.
    m_renderImg = QImage((uchar *)data, w, h, QImage::Format_RGBA8888).mirrored(false, true);
    const auto camera = m_zenoVis->getSession()->get_window_size();
    emit renderIterate(m_renderImg, QSize(std::get<0>(camera), std::get<1>(camera)));
}

void OptixWorker::onPlayToggled(bool bToggled)
{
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
    m_zenoVis->getSession()->do_screenshot(record_file, extname, true);
    m_zenoVis->getSession()->set_window_size(x, y);

    //todo: emit some signal to main thread(ui)
    emit sig_frameRecordFinished(frame);

    if (1) {
        //update ui.
        int w = 0, h = 0;
        void *data = m_zenoVis->getSession()->get_scene()->getOptixImg(w, h);
        m_renderImg = QImage((uchar *)data, w, h, QImage::Format_RGBA8888);
        m_renderImg = m_renderImg.mirrored(false, true);
        emit renderIterate(m_renderImg, QSize(w, h), true);
    }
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
    m_pTimer->start(m_sampleFeq);
}

QImage OptixWorker::renderImage() const
{
    return m_renderImg;
}

void OptixWorker::needUpdateCamera()
{
    //todo: update reason.
    //m_zenoVis->getSession()->get_scene()->drawOptions->needUpdateGeo = false;	//just for teset.
    m_zenoVis->getSession()->get_scene()->drawOptions->needRefresh = true;
    m_pTimer->start(m_sampleFeq);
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

QImage OptixWorker::captureScreen(int numSamples) {
    auto scene = m_zenoVis->getSession()->get_scene();
    ZASSERT_EXIT(scene, QImage());

    // Save the current sample settings of both sample sources and override
    // them with the requested count, restoring afterwards so the live view is
    // untouched. The offline render reads num_samples from the camera on the
    // non-GL path and from drawOptions on the GL path, so both must be set.
    int old_draw_samples = scene->drawOptions->num_samples;
    int old_cam_samples = scene->camera->zOptixCameraSettingInfo.num_samples;
    zeno::scope_exit sp([=]() {
        scene->drawOptions->num_samples = old_draw_samples;
        scene->camera->zOptixCameraSettingInfo.num_samples = old_cam_samples;
    });
    if (numSamples > 0) {
        scene->drawOptions->num_samples = numSamples;
        scene->camera->zOptixCameraSettingInfo.num_samples = numSamples;
    }

    // The optix engine only writes the requested output file when output_exr
    // is off (it emits an .exr otherwise), so keep it off for the png temp
    // target and restore the user's previous value on scope exit. Re-fetch
    // userData() inside the lambda (like screenShoot does) because capturing it
    // by value makes the copy const and set2() would fail to compile.
    bool old_exr = zeno::getSession().userData().has("output_exr") ? zeno::getSession().userData().get2<bool>("output_exr") : false;
    zeno::scope_exit sp2([=]() { zeno::getSession().userData().set2("output_exr", old_exr); });
    zeno::getSession().userData().set2("output_exr", false);

    const QString tmpPath = QDir::temp().filePath(
        "zeno_capture_" + QUuid::createUuid().toString(QUuid::WithoutBraces) + ".png");
    // do_screenshot returns void; infer success from the temp file existing.
    m_zenoVis->getSession()->do_screenshot(tmpPath.toStdString(), "png", true);
    if (!QFile::exists(tmpPath))
        return QImage();

    QImage img;
    img.load(tmpPath);
    QFile::remove(tmpPath);
    return img;
}

// Builds a JSON snapshot of the full camera state. Kept on the worker thread
// because scene->camera is owned by the render loop and is only safe to touch
// from the optix worker thread.
static QJsonObject optixCameraToJson(zenovis::Camera *cam)
{
    const glm::quat q = glm::normalize(cam->m_rotation);
    const glm::vec3 euler = glm::eulerAngles(q) * (180.0f / 3.14159265358979f);
    const auto &camData = cam->zOptixCameraSettingInfo;

    QJsonObject obj;
    obj["pos"] = QJsonArray{cam->getPos().x, cam->getPos().y, cam->getPos().z};
    obj["pivot"] = QJsonArray{cam->getPivot().x, cam->getPivot().y, cam->getPivot().z};
    obj["rotation"] = QJsonArray{q.w, q.x, q.y, q.z};
    obj["rotation_euler_degrees"] = QJsonArray{euler.x, euler.y, euler.z};
    obj["fov"] = cam->m_fov;
    obj["ortho"] = cam->m_ortho_mode;
    obj["aperture"] = cam->m_aperture;
    obj["focalDistance"] = cam->focalPlaneDistance;
    obj["near"] = cam->m_near;
    obj["far"] = cam->m_far;
    obj["resolution"] = QJsonArray{cam->m_nx, cam->m_ny};
    obj["optixCameraInfo"] = QJsonObject{
        {"aperture", camData.aperture},
        {"shutter_speed", camData.shutter_speed},
        {"iso", camData.iso},
        {"renderRatio", camData.renderRatio},
        {"aces", camData.aces},
        {"exposure", camData.exposure},
        {"panorama_camera", camData.panorama_camera},
        {"panorama_vr180", camData.panorama_vr180},
        {"pupillary_distance", camData.pupillary_distance},
        {"num_samples", camData.num_samples},
        {"ray_bounce", camData.ray_bounce},
        {"up2x", camData.up2x},
    };
    return obj;
}

QJsonObject OptixWorker::getCameraJson()
{
    auto scene = m_zenoVis->getSession()->get_scene();
    if (!scene || !scene->camera)
        return QJsonObject();
    return optixCameraToJson(scene->camera.get());
}

QJsonObject OptixWorker::setCameraJson(const QJsonObject &params)
{
    auto scene = m_zenoVis->getSession()->get_scene();
    if (!scene || !scene->camera)
        return QJsonObject();
    auto *cam = scene->camera.get();

    auto applyVec3 = [&](const QString &key, glm::vec3 &target) {
        if (!params.contains(key) || !params[key].isArray())
            return;
        const auto arr = params[key].toArray();
        if (arr.size() >= 3)
            target = glm::vec3((float)arr[0].toDouble(), (float)arr[1].toDouble(), (float)arr[2].toDouble());
    };

    glm::vec3 pos = cam->getPos();
    glm::vec3 pivot = cam->getPivot();
    applyVec3("pos", pos);
    applyVec3("pivot", pivot);
    cam->setPos(pos);
    cam->setPivot(pivot);

    if (params.contains("rotation")) {
        const auto arr = params["rotation"].toArray();
        if (arr.size() >= 4)
            cam->m_rotation = glm::normalize(glm::quat((float)arr[0].toDouble(), (float)arr[1].toDouble(),
                                                       (float)arr[2].toDouble(), (float)arr[3].toDouble()));
    }
    else if (params.contains("rotation_euler_degrees")) {
        const auto arr = params["rotation_euler_degrees"].toArray();
        if (arr.size() >= 3) {
            const glm::vec3 euler = glm::vec3((float)arr[0].toDouble(), (float)arr[1].toDouble(), (float)arr[2].toDouble())
                                    * (3.14159265358979f / 180.0f);
            cam->m_rotation = glm::normalize(glm::quat(euler));
        }
    }
    if (params.contains("fov"))
        cam->m_fov = (float)params["fov"].toDouble();
    if (params.contains("ortho"))
        cam->m_ortho_mode = params["ortho"].toBool();
    if (params.contains("aperture"))
        cam->m_aperture = (float)params["aperture"].toDouble();
    if (params.contains("focalDistance"))
        cam->focalPlaneDistance = (float)params["focalDistance"].toDouble();

    cam->updateMatrix();
    // Force an immediate re-render so the newly applied camera becomes visible
    // right away, matching the live mouse-navigation refresh path.
    needUpdateCamera();
    return optixCameraToJson(cam);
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

    connect(m_zenovis, &Zenovis::frameUpdated, this, [=](int frameid) {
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
    }, Qt::BlockingQueuedConnection);
    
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
    m_worker->moveToThread(&m_thdOptix);
    connect(&m_thdOptix, &QThread::finished, m_worker, &QObject::deleteLater);
    connect(&m_thdOptix, &QThread::started, m_worker, &OptixWorker::work);
    connect(m_worker, &OptixWorker::renderIterate, this, [=](QImage img, QSize renderResolution, bool recording) {
        // A frame queued before a resize may arrive after the new menu choice.
        if (!recording && m_targetRenderResolution.isValid() && renderResolution != m_targetRenderResolution) return;
        m_renderImage = img;
        m_frameRenderResolution = renderResolution;
        m_recordingFrame = recording;
        gizmo_id_buffer = QImage();
        update();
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
        scene->drawOptions->needRefresh = true;
        m_pauseRenderDally->stop();
        //std::cout << "SR: SimpleRender false, Active " << m_pauseRenderDally->isActive() << "\n";
    });

    connect(this, &ZOptixViewport::cameraAboutToRefresh, m_worker, &OptixWorker::needUpdateCamera);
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
    emit cameraAboutToRefresh();
}

void ZOptixViewport::killThread()
{
    stopRender();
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

QImage ZOptixViewport::captureScreen(int numSamples)
{
    // BlockingQueuedConnection to a finished thread would block forever, so
    // bail out immediately when the render thread is no longer running.
    if (!m_thdOptix.isRunning())
        return QImage();
    // The render happens in the optix worker thread; block until it finishes
    // so the caller gets a complete, freshly-rendered image back.
    QImage img;
    QMetaObject::invokeMethod(m_worker, "captureScreen", Qt::BlockingQueuedConnection,
        Q_RETURN_ARG(QImage, img), Q_ARG(int, numSamples));
    return img;
}

// Camera get/set run on the optix worker thread to avoid racing the render
// loop, which continuously reads scene->camera. Returns an empty object when
// the render thread is down (the caller should then treat it as a failure).
QJsonObject ZOptixViewport::getCameraJson()
{
    QJsonObject out;
    if (!m_thdOptix.isRunning())
        return out;
    QMetaObject::invokeMethod(m_worker, "getCameraJson", Qt::BlockingQueuedConnection,
        Q_RETURN_ARG(QJsonObject, out));
    return out;
}

QJsonObject ZOptixViewport::setCameraJson(const QJsonObject &params)
{
    QJsonObject out;
    if (!m_thdOptix.isRunning())
        return out;
    QMetaObject::invokeMethod(m_worker, "setCameraJson", Qt::BlockingQueuedConnection,
        Q_RETURN_ARG(QJsonObject, out), Q_ARG(QJsonObject, params));
    return out;
}

bool ZOptixViewport::isOptixViewRunning() const
{
    return m_thdOptix.isRunning();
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
    return ViewportImageMapping(size(), m_frameRenderResolution);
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
