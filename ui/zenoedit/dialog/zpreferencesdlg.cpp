#include "zpreferencesdlg.h"
#include <zenoui/style/zenostyle.h>
#include <zenoui/comctrl/zpathedit.h>
#include "settings/zenosettingsmanager.h"
#include "zenoapplication.h"
#include "zenomainwindow.h"
#include "startup/zstartup.h"
#include "zshortcutsettingdlg.h"
#include <zenoui/comctrl/zlabel.h>
#include "viewport/displaywidget.h"
#include <zenovis/DrawOptions.h>
#include <zenovis/RenderCapabilities.h>
#include <zenovis/CameraSession.h>
#include <zenoio/writer/zsgwriter.h>
#include <zenomodel/include/graphsmanagment.h>
#include <zenomodel/include/zenomodel.h>
#include <QSaveFile>
#include <QStandardPaths>
#include <QDesktopServices>
#include <QJsonDocument>
#include <QJsonObject>
#include <QDateTime>
#include <QToolButton>
#include <algorithm>

//Language Pane
ZLanguagePane::ZLanguagePane(QWidget* parent)
    :QWidget(parent)
{
    bool bChinese = ZenoSettingsManager::GetInstance().getValue(zsUseChinese).toBool();
    QHBoxLayout* pLayout = new QHBoxLayout(this);
    m_pEngBtn = new QRadioButton(tr("English"), this);
    m_pCNBtn = new QRadioButton(tr("Chinese"), this);
    m_pCNBtn->setChecked(bChinese);
    m_pEngBtn->setChecked(!bChinese);
    pLayout->addWidget(m_pEngBtn);
    pLayout->addWidget(m_pCNBtn);
    pLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);
}

void ZLanguagePane::saveValue()
{
    bool value = m_pCNBtn->isChecked();
    auto& inst = ZenoSettingsManager::GetInstance();
    bool bChinese = inst.getValue(zsUseChinese).toBool();
    if (inst.setValue(zsUseChinese, value))
    {
        QMessageBox msg(QMessageBox::Information, tr("Language"),
            tr("Please restart Zeno to apply changes."),
            QMessageBox::Ok, this);
        msg.exec();
    }
}

//NASLOC Pane
ZNASLOCPane::ZNASLOCPane(QWidget* parent)
    :QWidget(parent)
{
    const QString& path = ZenoSettingsManager::GetInstance().getValue(zsNASLOC).toString();
    QHBoxLayout* pLayout = new QHBoxLayout(this);
    CALLBACK_SWITCH cbSwitch = [=](bool bOn) {
        zenoApp->getMainWindow()->setInDlgEventLoop(bOn); //deal with ubuntu dialog slow problem when update viewport.
    };
    m_pPthEdit = new ZPathEdit(cbSwitch, path, this);
    pLayout->addWidget(new QLabel("Set NASLOC"));
    pLayout->addWidget(m_pPthEdit);
    pLayout->addItem(new QSpacerItem(10, 10, QSizePolicy::Expanding));
    pLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);
}

void ZNASLOCPane::saveValue()
{
    auto& inst = ZenoSettingsManager::GetInstance();
    const QString& oldPath = inst.getValue(zsNASLOC).toString();
    QString path = m_pPthEdit->text();
    path.replace('\\', '/');
    if (inst.setValue(zsNASLOC, path))
    {
        startUp(true);
    }
}

//ZenoCache Pane
ZenoCachePane::ZenoCachePane(QWidget* parent) : QWidget(parent)
{
    auto& inst = ZenoSettingsManager::GetInstance();

    QVariant varEnableCache = inst.getValue(zsCacheEnable);
    QVariant varTempCacheDir = inst.getValue(zsCacheAutoRemove);
    QVariant varCacheRoot = inst.getValue(zsCacheDir);
    QVariant varCacheNum = inst.getValue(zsCacheNum);
    QVariant varAutoCleanCache = inst.getValue(zsCacheAutoClean);

    bool bEnableCache = varEnableCache.isValid() ? varEnableCache.toBool() : false;
    bool bTempCacheDir = varTempCacheDir.isValid() ? varTempCacheDir.toBool() : false;
    QString cacheRootDir = varCacheRoot.isValid() ? varCacheRoot.toString() : "";
    int cacheNum = varCacheNum.isValid() ? varCacheNum.toInt() : 1;
    bool bAutoCleanCache = varAutoCleanCache.isValid() ? varAutoCleanCache.toBool() : true;

    CALLBACK_SWITCH cbSwitch = [=](bool bOn) {
        zenoApp->getMainWindow()->setInDlgEventLoop(bOn); //deal with ubuntu dialog slow problem when update viewport.
    };
    m_pPathEdit = new ZPathEdit(cbSwitch, cacheRootDir);
    m_pPathEdit->setFixedWidth(256);
    m_pPathEdit->setEnabled(!bTempCacheDir && bEnableCache);
    m_pTempCacheDir = new QCheckBox;
    m_pTempCacheDir->setCheckState(bTempCacheDir ? Qt::Checked : Qt::Unchecked);
    m_pTempCacheDir->setEnabled(bEnableCache);
    m_pAutoCleanCache = new QCheckBox;
    m_pAutoCleanCache->setCheckState(bAutoCleanCache ? Qt::Checked : Qt::Unchecked);
    m_pAutoCleanCache->setEnabled(bEnableCache && !bTempCacheDir);

    connect(m_pTempCacheDir, &QCheckBox::stateChanged, [=](bool state) {
        m_pPathEdit->setText("");
        m_pPathEdit->setEnabled(!state);
        m_pAutoCleanCache->setChecked(Qt::Unchecked);
        m_pAutoCleanCache->setEnabled(!state);
    });

    m_pCacheNumSpinBox = new QSpinBox;
    m_pCacheNumSpinBox->setRange(1, 10000);
    m_pCacheNumSpinBox->setValue(cacheNum);
    m_pCacheNumSpinBox->setEnabled(bEnableCache);

    m_pEnableCheckbox = new QCheckBox;
    m_pEnableCheckbox->setCheckState(bEnableCache ? Qt::Checked : Qt::Unchecked);
    connect(m_pEnableCheckbox, &QCheckBox::stateChanged, [=](bool state) {
        if (!state)
        {
            m_pCacheNumSpinBox->clear();
            m_pPathEdit->clear();
            m_pTempCacheDir->setCheckState(Qt::Unchecked);
            m_pAutoCleanCache->setCheckState(Qt::Unchecked);
        }
        m_pCacheNumSpinBox->setEnabled(state);
        m_pPathEdit->setEnabled(state);
        m_pTempCacheDir->setEnabled(state);
        m_pAutoCleanCache->setEnabled(state && !m_pTempCacheDir->isChecked());
    });

    QGridLayout* pLayout = new QGridLayout(this);
    pLayout->addWidget(new QLabel(tr("Enable cache")), 0, 0);
    pLayout->addWidget(m_pEnableCheckbox, 0, 1);
    pLayout->addWidget(new QLabel(tr("Cache num")), 1, 0);
    pLayout->addWidget(m_pCacheNumSpinBox, 1, 1);
    pLayout->addWidget(new QLabel(tr("Temp cache directory")), 2, 0);
    pLayout->addWidget(m_pTempCacheDir, 2, 1);
    pLayout->addWidget(new QLabel(tr("Cache root")), 3, 0);
    pLayout->addWidget(m_pPathEdit, 3, 1);
    pLayout->addWidget(new QLabel(tr("Cache auto clean up")), 4, 0);
    pLayout->addWidget(m_pAutoCleanCache, 4, 1);
    QSpacerItem* pSpacerItem = new QSpacerItem(10, 10, QSizePolicy::Expanding);
    pLayout->addItem(pSpacerItem, 0, 2, 5);
    pLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);
}

void ZenoCachePane::saveValue()
{
    auto& inst = ZenoSettingsManager::GetInstance();
    inst.setValue(zsCacheEnable, m_pEnableCheckbox->checkState() == Qt::Checked);
    inst.setValue(zsCacheAutoRemove, m_pTempCacheDir->checkState() == Qt::Checked);
    inst.setValue(zsCacheDir, m_pPathEdit->text());
    inst.setValue(zsCacheNum, m_pCacheNumSpinBox->value());
    inst.setValue(zsCacheAutoClean, m_pAutoCleanCache->checkState() == Qt::Checked);
}

//Ray Tracing Pane
ZRayTracingPane::ZRayTracingPane(QWidget* parent) : QWidget(parent)
{
    auto& inst = ZenoSettingsManager::GetInstance();
    QVariant varEnableShiftChangeFOV = inst.getValue(zsEnableShiftChangeFOV);
    QVariant varViewportPointSizeScale = inst.getValue(zsViewportPointSizeScale);

    bool bEnableShiftChangeFOV = varEnableShiftChangeFOV.isValid() ? varEnableShiftChangeFOV.toBool() : true;
    double viewportPointSizeScale = varViewportPointSizeScale.isValid() ? varViewportPointSizeScale.toDouble() : 1;

    m_pEnableShiftChangeFOV = new QCheckBox;
    m_pEnableShiftChangeFOV->setCheckState(bEnableShiftChangeFOV ? Qt::Checked : Qt::Unchecked);

    m_pViewportPointSizeScaleSpinBox = new QDoubleSpinBox;
    m_pViewportPointSizeScaleSpinBox->setValue(viewportPointSizeScale);

    m_pViewportSampleNumber = new QSpinBox;
    m_pViewportSampleNumber->setRange(1, 10000);
    m_pViewportSampleNumber->setValue(1);
    auto main = zenoApp->getMainWindow();
    ZASSERT_EXIT(main);
    for (auto displaywid : main->viewports()) {
        if (displaywid && !displaywid->isGLViewport()) {
            if (auto vis = displaywid->getZenoVis()) {
                if (auto scene = vis->getSession()->get_scene()) {
                    m_pViewportSampleNumber->setValue(scene->drawOptions->num_samples);
                }
            }
        }
    }

    auto settingOr = [&inst](const char* name, const QVariant& fallback) {
        const QVariant value = inst.getValue(name);
        return value.isValid() ? value : fallback;
    };

    m_pDenoise = new QCheckBox;
    m_pDenoise->setChecked(settingOr(zsRayTracingDenoise, false).toBool());
    if (zenovis::dlssAvailableInBuild()) {
        m_pDenoiserBackend = new QComboBox;
        m_pDenoiserBackend->addItem(tr("OptiX"), "optix");
        m_pDenoiserBackend->addItem(tr("DLSS-RR Preset D"), "dlss-d");
        m_pDenoiserBackend->addItem(tr("DLSS-RR Preset E"), "dlss-e");
        m_pDenoiserBackend->addItem(tr("DLSS-RR Preset F"), "dlss-f");
        m_pDenoiserBackend->setCurrentIndex(m_pDenoiserBackend->findData(inst.rayTracingDenoiser()));
        m_pDenoiserBackend->setToolTip(tr("DLSS denoises at viewport resolution. Unsupported GPUs, drivers, or cameras use OptiX."));
    }

    m_pMaxBounce = new QSpinBox;
    m_pMaxBounce->setRange(1, 64);
    m_pMaxBounce->setValue(settingOr(zsRayTracingMaxBounce, 4).toInt());

    m_pEnableSharc = new QCheckBox;
    m_pEnableSharc->setChecked(settingOr(zsEnableSharc, true).toBool());

    m_pSharcResetCache = new QPushButton(tr("Reset"), this);
    m_pSharcResetCache->setAutoDefault(false);
    m_pSharcResetCache->setToolTip(tr("Reset the active SHARC cache immediately"));
    connect(m_pSharcResetCache, &QPushButton::clicked, this, []() {
        auto main = zenoApp->getMainWindow();
        if (!main) {
            return;
        }
        for (auto displaywid : main->viewports()) {
            if (displaywid) {
                displaywid->resetSharcCache();
            }
        }
    });

    m_pSharcDownscaleFactor = new QSpinBox;
    m_pSharcDownscaleFactor->setRange(1, 10);
    m_pSharcDownscaleFactor->setValue(settingOr(zsSharcDownscaleFactor, 5).toInt());

    m_pSharcSceneScale = new QDoubleSpinBox;
    m_pSharcSceneScale->setDecimals(4);
    m_pSharcSceneScale->setRange(0.0001, 1000000.0);
    m_pSharcSceneScale->setValue(settingOr(zsSharcSceneScale, 50.0).toDouble());

    m_pSharcAccumulationFrameNum = new QSpinBox;
    m_pSharcAccumulationFrameNum->setRange(1, 1024);
    m_pSharcAccumulationFrameNum->setValue(
        settingOr(zsSharcAccumulationFrameNum, 20).toInt());

    m_pSharcStaleFrameNum = new QSpinBox;
    m_pSharcStaleFrameNum->setRange(1, 1024);
    m_pSharcStaleFrameNum->setValue(settingOr(zsSharcStaleFrameNum, 60).toInt());

    m_pSharcRoughnessMin = new QDoubleSpinBox;
    m_pSharcRoughnessMin->setDecimals(3);
    m_pSharcRoughnessMin->setSingleStep(0.05);
    m_pSharcRoughnessMin->setRange(0.0, 1.0);
    m_pSharcRoughnessMin->setValue(settingOr(zsSharcRoughnessMin, 0.4).toDouble());

    m_pSharcDebugMode = new QCheckBox;
    m_pSharcDebugMode->setChecked(settingOr(zsSharcDebugMode, false).toBool());

    m_pSharcMaterialDemodulation = new QCheckBox;
    m_pSharcMaterialDemodulation->setChecked(
        settingOr(zsSharcMaterialDemodulation, false).toBool());
    m_pSharcMaterialDemodulation->setToolTip(
        tr("Experimental: requires a material response that exactly matches the active BSDF"));

    m_pSharcSHEncoding = new QCheckBox;
    m_pSharcSHEncoding->setChecked(settingOr(zsSharcSHEncoding, false).toBool());
    m_pSharcSHEncoding->setToolTip(
        tr("Preserve directional glossy/specular radiance in SHARC; increases cache memory and update cost"));

    m_pClasDebugView = new QComboBox;
    m_pClasDebugView->addItems({tr("Shaded"), tr("LOD depth"), tr("Cluster IDs"), tr("Coverage"),
        tr("Geometric normals"), tr("Shading normals (raw)"), tr("Front / back facing"), tr("Normal agreement")});
    m_pClasDebugView->setToolTip(tr("Normal diagnostics show raw baked normals before the gray material's orientation and coarse-LOD normal fallback."));
    m_pClasDebugView->setCurrentIndex(std::clamp(settingOr(zsClasDebugView, 0).toInt(), 0, 7));
    auto applyClas = [this]() {
        auto& settings = ZenoSettingsManager::GetInstance();
        settings.setValue(zsClasDebugView, m_pClasDebugView->currentIndex());
        if (auto main = zenoApp->getMainWindow())
            for (auto viewport : main->viewports())
                if (viewport) viewport->setClasDebugView(m_pClasDebugView->currentIndex());
    };
    connect(m_pClasDebugView, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [applyClas](int) { applyClas(); });
    m_pClasKeepHistory = new QCheckBox;
    m_pClasKeepHistory->setChecked(settingOr(zsClasKeepHistory, false).toBool());
    m_pClasKeepHistory->setToolTip(tr("Only affects accumulated samples. CLAS LOD selection and streaming always run. Experimental viewport mode: fade older LOD samples and adapt SHARC while refinement settles. Offline rendering remains strict."));
    m_pClasHistoryLimit = new QSpinBox;
    m_pClasHistoryLimit->setRange(4, 256);
    m_pClasHistoryLimit->setValue(std::clamp(settingOr(zsClasHistoryLimit, 16).toInt(), 4, 256));
    m_pClasHistoryLimit->setEnabled(m_pClasKeepHistory->isChecked());
    m_pClasHistoryLimit->setToolTip(tr("Maximum effective sample history during refinement; normal progressive averaging resumes after this many settled samples."));
    auto applyHistory = [this]() {
        auto& settings = ZenoSettingsManager::GetInstance();
        settings.setValue(zsClasKeepHistory, m_pClasKeepHistory->isChecked());
        settings.setValue(zsClasHistoryLimit, m_pClasHistoryLimit->value());
        m_pClasHistoryLimit->setEnabled(m_pClasKeepHistory->isChecked());
        if (auto main = zenoApp->getMainWindow())
            for (auto viewport : main->viewports())
                if (viewport) viewport->setClasHistorySettings(m_pClasKeepHistory->isChecked(), m_pClasHistoryLimit->value());
    };
    connect(m_pClasKeepHistory, &QCheckBox::toggled, this, [applyHistory](bool) { applyHistory(); });
    connect(m_pClasHistoryLimit, QOverload<int>::of(&QSpinBox::valueChanged), this, [applyHistory](int) { applyHistory(); });
    m_pClasTwoSidedOpaque = new QCheckBox;
    m_pClasTwoSidedOpaque->setChecked(settingOr(zsClasTwoSidedOpaque, true).toBool());
    m_pClasTwoSidedOpaque->setToolTip(tr("Render imported opaque materials from both sides, including their shadows. Alpha cutouts, blended materials and transmission retain their authored sidedness."));
    connect(m_pClasTwoSidedOpaque, &QCheckBox::toggled, this, [this](bool enabled) {
        ZenoSettingsManager::GetInstance().setValue(zsClasTwoSidedOpaque, enabled);
        if (auto main = zenoApp->getMainWindow())
            for (auto viewport : main->viewports())
                if (viewport) viewport->setClasTwoSidedOpaque(enabled);
    });

    m_pClasAdaptiveLod = new QCheckBox;
    m_pClasAdaptiveLod->setChecked(settingOr(zsClasAdaptiveLod,true).toBool());
    m_pClasAdaptiveLod->setToolTip(tr("Coarsen above 85% pool usage and recover below 70%. Turn off to hold the requested error. See Streaming diagnostics for the effective error and pool usage."));
    m_pClasPixelError = new QDoubleSpinBox;
    m_pClasPixelError->setDecimals(2);
    m_pClasPixelError->setRange(0.,1024.);
    m_pClasPixelError->setSingleStep(.25);
    m_pClasPixelError->setSpecialValueText(tr("Asset"));
    m_pClasPixelError->setValue(settingOr(zsClasPixelError,0.).toDouble());
    m_pClasPixelError->setToolTip(tr("Smaller values request more detail. Asset (0) uses each asset node's pixel error. Changes apply without reloading the graph or cache."));
    auto applyLod = [this]() {
        auto& settings = ZenoSettingsManager::GetInstance();
        settings.setValue(zsClasAdaptiveLod,m_pClasAdaptiveLod->isChecked());
        settings.setValue(zsClasPixelError,m_pClasPixelError->value());
        if (auto main=zenoApp->getMainWindow())
            for (auto viewport:main->viewports())
                if(viewport)viewport->setClasLodSettings(m_pClasAdaptiveLod->isChecked(),m_pClasPixelError->value());
    };
    connect(m_pClasAdaptiveLod,&QCheckBox::toggled,this,[applyLod](bool){applyLod();});
    connect(m_pClasPixelError,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[applyLod](double){applyLod();});

    auto scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto page = new QVBoxLayout(this);
    page->setContentsMargins(0, 0, 0, 0);
    page->addWidget(scroll);
    auto controls = new QWidget;
    QGridLayout* pLayout = new QGridLayout(controls);
    pLayout->addWidget(new QLabel(tr("Enable Shift change FOV")), 0, 0);
    pLayout->addWidget(m_pEnableShiftChangeFOV, 0, 1);
    pLayout->addWidget(new QLabel(tr("Viewport Point Size scale")), 1, 0);
    pLayout->addWidget(m_pViewportPointSizeScaleSpinBox, 1, 1);
    pLayout->addWidget(new QLabel(tr("Viewport Sample Number")), 2, 0);
    pLayout->addWidget(m_pViewportSampleNumber, 2, 1);
    pLayout->addWidget(new QLabel(tr("Denoise")), 3, 0);
    pLayout->addWidget(m_pDenoise, 3, 1);
    if (m_pDenoiserBackend) {
        pLayout->addWidget(new QLabel(tr("Denoiser")), 4, 0);
        pLayout->addWidget(m_pDenoiserBackend, 4, 1);
    }
    pLayout->addWidget(new QLabel(tr("Max Bounce")), 5, 0);
    pLayout->addWidget(m_pMaxBounce, 5, 1);
    pLayout->addWidget(new QLabel(tr("Enable SHARC")), 6, 0);
    pLayout->addWidget(m_pEnableSharc, 6, 1);
    pLayout->addWidget(new QLabel(tr("Reset SHARC Cache")), 7, 0);
    pLayout->addWidget(m_pSharcResetCache, 7, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Downscale Factor")), 8, 0);
    pLayout->addWidget(m_pSharcDownscaleFactor, 8, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Scene Scale")), 9, 0);
    pLayout->addWidget(m_pSharcSceneScale, 9, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Accumulation Frame Number")), 10, 0);
    pLayout->addWidget(m_pSharcAccumulationFrameNum, 10, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Stale Frame Number")), 11, 0);
    pLayout->addWidget(m_pSharcStaleFrameNum, 11, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Minimum Roughness")), 12, 0);
    pLayout->addWidget(m_pSharcRoughnessMin, 12, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Debug Mode")), 13, 0);
    pLayout->addWidget(m_pSharcDebugMode, 13, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Material Demodulation")), 14, 0);
    pLayout->addWidget(m_pSharcMaterialDemodulation, 14, 1);
    pLayout->addWidget(new QLabel(tr("SHARC Directional SH Encoding")), 15, 0);
    pLayout->addWidget(m_pSharcSHEncoding, 15, 1);
    pLayout->addWidget(new QLabel(tr("CLAS debug view")), 16, 0);
    pLayout->addWidget(m_pClasDebugView, 16, 1);
    pLayout->addWidget(new QLabel(tr("Keep accumulation during CLAS LOD updates")), 17, 0);
    pLayout->addWidget(m_pClasKeepHistory, 17, 1);
    pLayout->addWidget(new QLabel(tr("CLAS refinement history samples")), 18, 0);
    pLayout->addWidget(m_pClasHistoryLimit, 18, 1);
    pLayout->addWidget(new QLabel(tr("Two-sided imported opaque materials")), 19, 0);
    pLayout->addWidget(m_pClasTwoSidedOpaque, 19, 1);
    pLayout->addWidget(new QLabel(tr("CLAS error (px)")),20,0);
    pLayout->addWidget(m_pClasPixelError,20,1);
    pLayout->addWidget(new QLabel(tr("Adaptive CLAS LOD")),21,0);
    pLayout->addWidget(m_pClasAdaptiveLod,21,1);
    auto logUpdates = new QCheckBox(this);
    logUpdates->setObjectName(zsClasLogUpdates);
    logUpdates->setChecked(settingOr(zsClasLogUpdates, false).toBool());
    logUpdates->setToolTip(tr("Print CLAS residency and water build statistics when geometry updates. "
                              "Warnings, errors and Streaming diagnostics remain available when disabled."));
    connect(logUpdates, &QCheckBox::toggled, this, [](bool enabled) {
        ZenoSettingsManager::GetInstance().setValue(zsClasLogUpdates, enabled);
    });
    pLayout->addWidget(new QLabel(tr("Log CLAS and water updates")),22,0);
    pLayout->addWidget(logUpdates,22,1);
    auto diagnosticsToggle = new QToolButton(this);
    diagnosticsToggle->setObjectName("streamingDiagnostics");
    diagnosticsToggle->setText(tr("Streaming diagnostics"));
    diagnosticsToggle->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    diagnosticsToggle->setArrowType(Qt::RightArrow);
    diagnosticsToggle->setCheckable(true);
    diagnosticsToggle->setAutoRaise(true);
    diagnosticsToggle->setStyleSheet("QToolButton { background: transparent; border: none; padding: 3px; }"
                                     "QToolButton:hover, QToolButton:focus { background: rgba(255,255,255,24); }");
    pLayout->addWidget(diagnosticsToggle, 23, 0, 1, 2, Qt::AlignLeft);

    auto diagnostics = new QWidget(this);
    auto tools = new QVBoxLayout(diagnostics);
    tools->setContentsMargins(0, 0, 0, 0);
    pLayout->addWidget(diagnostics, 24, 0, 1, 2);
    auto lodStatus = new QLabel(tr("No CLAS asset"), diagnostics);
    lodStatus->setWordWrap(true);
    tools->addWidget(lodStatus);
    auto refreshLod = [lodStatus] {
        if (auto main = zenoApp->getMainWindow()) {
            for (auto viewport : main->viewports()) {
                if (!viewport || !viewport->isVisible())
                    continue;
                const auto status = viewport->clasLodStatus();
                if (!status.isEmpty()) {
                    lodStatus->setText(status);
                    return;
                }
            }
        }
        lodStatus->setText(tr("No CLAS asset"));
    };
    auto clearTextures=new QPushButton(tr("Clear Texture Residency"),this);
    clearTextures->setObjectName("clearTextureResidency");
    clearTextures->setAutoDefault(false);
    clearTextures->setToolTip(tr("Discard streamed GPU texture tiles and decoded host texture data, keep coarse fallback mips, and restart accumulation. Camera and geometry stay in place. Disk caches are preserved."));
    connect(clearTextures,&QPushButton::clicked,this,[] {
        if(auto main=zenoApp->getMainWindow())
            for(auto viewport:main->viewports())if(viewport)viewport->clearTextureResidency();
    });
    tools->addWidget(clearTextures);
    auto cameraRecord=new QPushButton(this);cameraRecord->setObjectName("recordCameraSession");cameraRecord->setAutoDefault(false);
    cameraRecord->setToolTip(tr("Start before running the graph. Records the rendered camera, idle timing and frame settings so the complete streaming workload can be replayed. No screenshots or texture payloads are saved."));
    auto cameraMark=new QPushButton(tr("Mark hitch"),this);cameraMark->setObjectName("markCameraHitch");cameraMark->setAutoDefault(false);
    cameraMark->setToolTip(tr("Marks this point in the recording. Slow frames are saved automatically, even without a marker."));
    auto cameraFolder=new QPushButton(tr("Open recording folder"),this);cameraFolder->setObjectName("openCameraRecording");cameraFolder->setAutoDefault(false);
    auto cameraStatus=new QLabel(this);cameraStatus->setWordWrap(true);cameraStatus->setTextInteractionFlags(Qt::TextSelectableByMouse);
    cameraStatus->setObjectName("cameraRecordingStatus");
    auto refreshRecording = [=] {
        const auto s = zenovis::camera_session::status();
        cameraRecord->setText(s.active ? tr("Stop camera recording") : tr("Start camera recording"));
        cameraMark->setVisible(s.active);
        cameraFolder->setVisible(!s.directory.empty());
        cameraStatus->setVisible(!s.error.empty() || !s.directory.empty());
        cameraMark->setText(s.markers ? tr("Mark hitch (%1)").arg(qulonglong(s.markers)) : tr("Mark hitch"));
        if (!s.error.empty()) {
            cameraStatus->setText(QString::fromStdString(s.error));
        } else if (!s.directory.empty()) {
            cameraStatus->setText(tr("%1 | %2 frames | %3 dropped batches | %4 hitch markers\n%5")
                .arg(s.active ? tr("Recording") : tr("Saved")).arg(qulonglong(s.frames))
                .arg(qulonglong(s.droppedBatches)).arg(qulonglong(s.markers)).arg(QString::fromStdString(s.directory)));
        }
    };
    connect(cameraRecord,&QPushButton::clicked,this,[=] {
        if(zenovis::camera_session::active()){zenovis::camera_session::stop();refreshRecording();return;}
        auto model=zenoApp->graphsManagment()->currentModel();
        if(!model){QMessageBox::warning(this,tr("Camera recording"),tr("Open the scene graph before starting a recording."));return;}
        auto base=qEnvironmentVariable("ZENO_CAMERA_CAPTURE_ROOT");
        if(base.isEmpty())base=QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)+"/camera-recordings";
        const auto dir=base+"/session-"+QDateTime::currentDateTime().toString("yyyyMMdd-HHmmss-zzz");
        APP_SETTINGS settings{};settings.timeline=zenoApp->getMainWindow()->timelineInfo();
        const auto graph=ZsgWriter::getInstance().dumpProgramStr(model,settings).toUtf8();
        const auto source=model->filePath();
        const QJsonObject info{{"original_graph",source},{"project_directory",source.isEmpty()?QDir::currentPath():QFileInfo(source).absolutePath()},{"snapshot_kind","live_graph"}};
        auto save=[&](const QString& name,const QByteArray& bytes){QSaveFile file(dir+"/"+name);return file.open(QIODevice::WriteOnly)&&file.write(bytes)==bytes.size()&&file.commit();};
        if(!QDir().mkpath(dir)||!save("graph.zsg",graph)||!save("graph-info.json",QJsonDocument(info).toJson())) {
            QMessageBox::warning(this,tr("Camera recording"),tr("Could not save the graph snapshot in %1").arg(dir));return;
        }
        zenovis::camera_session::start(dir.toStdString());refreshRecording();
    });
    connect(cameraMark,&QPushButton::clicked,this,[=]{zenovis::camera_session::mark();refreshRecording();});
    connect(cameraFolder,&QPushButton::clicked,this,[]{const auto s=zenovis::camera_session::status();if(!s.directory.empty())QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(s.directory)));});
    auto recordingButtons = new QHBoxLayout;
    recordingButtons->addWidget(cameraRecord);
    recordingButtons->addWidget(cameraMark);
    tools->addLayout(recordingButtons);
    tools->addWidget(cameraFolder);
    tools->addWidget(cameraStatus);
    diagnostics->hide();
    // Wait for the layout to include newly visible rows before scrolling.
    auto revealDiagnostics = [=] {
        QTimer::singleShot(0, scroll, [=] { scroll->ensureWidgetVisible(diagnostics); });
    };
    connect(cameraRecord, &QPushButton::clicked, this, revealDiagnostics);
    auto timer = new QTimer(diagnostics);
    connect(timer, &QTimer::timeout, this, [=] {
        if (!diagnostics->isVisible())
            return;
        refreshLod();
        if (zenovis::camera_session::active() || cameraMark->isVisible())
            refreshRecording();
    });
    connect(diagnosticsToggle, &QToolButton::toggled, this, [=](bool open) {
        diagnosticsToggle->setArrowType(open ? Qt::DownArrow : Qt::RightArrow);
        diagnostics->setVisible(open);
        if (open) {
            refreshLod();
            refreshRecording();
            timer->start(500);
            revealDiagnostics();
        } else {
            timer->stop();
        }
    });
    pLayout->setColumnStretch(2, 1);
    pLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    scroll->setWidget(controls);
    scroll->viewport()->setAutoFillBackground(false);
    controls->setAutoFillBackground(false);
    diagnosticsToggle->setChecked(zenovis::camera_session::active());
}

void ZRayTracingPane::saveValue()
{
    auto& inst = ZenoSettingsManager::GetInstance();
    const QVariant oldSceneScale = inst.getValue(zsSharcSceneScale);
    const QVariant oldMaterialDemodulation = inst.getValue(zsSharcMaterialDemodulation);
    const QVariant oldSHEncoding = inst.getValue(zsSharcSHEncoding);
    const bool resetSharc =
        (oldSceneScale.isValid() &&
         oldSceneScale.toDouble() != m_pSharcSceneScale->value()) ||
        (oldMaterialDemodulation.isValid() &&
         oldMaterialDemodulation.toBool() != m_pSharcMaterialDemodulation->isChecked()) ||
        (oldSHEncoding.isValid() ? oldSHEncoding.toBool() : false) !=
            m_pSharcSHEncoding->isChecked();

    inst.setValue(zsEnableShiftChangeFOV, m_pEnableShiftChangeFOV->checkState() == Qt::Checked);
    inst.setValue(zsViewportPointSizeScale, m_pViewportPointSizeScaleSpinBox->value());
    inst.setValue(zsRayTracingDenoise, m_pDenoise->isChecked());
    if (m_pDenoiserBackend) {
        const QString denoiser = m_pDenoiserBackend->currentData().toString();
        inst.setValue(zsRayTracingDenoiser, denoiser);
        inst.setValue(zsRayTracingDlss, denoiser != "optix");
    }
    inst.setValue(zsRayTracingMaxBounce, m_pMaxBounce->value());
    inst.setValue(zsClasTwoSidedOpaque, m_pClasTwoSidedOpaque->isChecked());
    inst.setValue(zsEnableSharc, m_pEnableSharc->isChecked());
    inst.setValue(zsSharcDownscaleFactor, m_pSharcDownscaleFactor->value());
    inst.setValue(zsSharcSceneScale, m_pSharcSceneScale->value());
    inst.setValue(zsSharcAccumulationFrameNum, m_pSharcAccumulationFrameNum->value());
    inst.setValue(zsSharcStaleFrameNum, m_pSharcStaleFrameNum->value());
    inst.setValue(zsSharcRoughnessMin, m_pSharcRoughnessMin->value());
    inst.setValue(zsSharcDebugMode, m_pSharcDebugMode->isChecked());
    inst.setValue(zsSharcMaterialDemodulation, m_pSharcMaterialDemodulation->isChecked());
    inst.setValue(zsSharcSHEncoding, m_pSharcSHEncoding->isChecked());

    auto main = zenoApp->getMainWindow();
    ZASSERT_EXIT(main);
    for (auto displaywid : main->viewports()) {
        if (displaywid) {
            displaywid->setSampleNumber(m_pViewportSampleNumber->value());
            displaywid->setRayTracingSettings(
                m_pDenoise->isChecked(),
                m_pMaxBounce->value(),
                m_pEnableSharc->isChecked(),
                resetSharc,
                m_pSharcDownscaleFactor->value(),
                static_cast<float>(m_pSharcSceneScale->value()),
                m_pSharcAccumulationFrameNum->value(),
                m_pSharcStaleFrameNum->value(),
                static_cast<float>(m_pSharcRoughnessMin->value()),
                m_pSharcDebugMode->isChecked(),
                m_pSharcMaterialDemodulation->isChecked(),
                m_pSharcSHEncoding->isChecked());
        }
    }
}

//layout pane
ZLayoutPane::ZLayoutPane(QWidget* parent) : QWidget(parent)
{
    QHBoxLayout* pLayout = new QHBoxLayout(this);
    m_listWidget = new QListWidget(this);
    m_listWidget->setSelectionMode(QAbstractItemView::ExtendedSelection);
    pLayout->addWidget(m_listWidget);
    pLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);

    QSettings settings(QSettings::UserScope, zsCompanyName, zsEditor);
    settings.beginGroup("layout");
    QStringList lst = settings.childGroups();
    if (lst.contains("LatestLayout"))
        lst.removeOne("LatestLayout");
    if (lst.isEmpty())
        return;
    m_listWidget->addItems(lst);
    for (int i = 0; i < m_listWidget->count(); i++)
    {
        if (QListWidgetItem* pItem = m_listWidget->item(i))
            pItem->setData(Qt::UserRole, pItem->text());
    }

    QPushButton* deleteButton = new QPushButton(tr("Delete"), this);
    deleteButton->setEnabled(false);
    QPushButton* renameButton = new QPushButton(tr("Rename"), this);
    renameButton->setEnabled(false);

    QVBoxLayout *pVLayout = new QVBoxLayout;
    pVLayout->addWidget(renameButton);
    pVLayout->addWidget(deleteButton);
    pVLayout->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    pLayout->addLayout(pVLayout);

    connect(m_listWidget, &QListWidget::itemSelectionChanged, this, [=]() {
        int count = m_listWidget->selectedItems().size();
        deleteButton->setEnabled(count > 0);
        renameButton->setEnabled(count == 1);
    });
    connect(deleteButton, &QPushButton::clicked, this, [=]() {
        QList<QListWidgetItem*> lst = m_listWidget->selectedItems();
        for (const auto& pItem : lst)
        {
            QString key = pItem->data(Qt::UserRole).toString();
            int row = m_listWidget->row(pItem);
            m_listWidget->takeItem(row);
            const char* prop = "delItems";
            QStringList lst = m_listWidget->property(prop).toStringList();
            lst << key;
            m_listWidget->setProperty(prop, lst);
        }
    });

    connect(renameButton, &QPushButton::clicked, this, [=]() {
        QListWidgetItem* pItem = m_listWidget->currentItem();
        if (!pItem)
            return;
        const QString& key = pItem->data(Qt::DisplayRole).toString();
        QString newkey = QInputDialog::getText(this, tr("Rename"), tr("Name"), QLineEdit::Normal, key);
        if (newkey.isEmpty())
            return;
        pItem->setData(Qt::DisplayRole, newkey);
    });
}

void ZLayoutPane::saveValue()
{
    bool bChanged = false;
    //delete layout
    const char* prop = "delItems";
    QStringList lst = m_listWidget->property(prop).toStringList();
    if (!lst.isEmpty())
    {
        bChanged = true;
        for (const auto& delKey : lst)
        {
            QSettings settings(QSettings::UserScope, zsCompanyName, zsEditor);
            settings.beginGroup("layout");
            settings.remove(delKey);
            settings.endGroup();
        }
    }

    //rename layout
    for (int i = 0; i < m_listWidget->count(); i++)
    {
        QListWidgetItem* pItem = m_listWidget->item(i);
        const QString& newkey = pItem->data(Qt::DisplayRole).toString();
        const QString& key = pItem->data(Qt::UserRole).toString();
        if (key != newkey)
        {
            QSettings settings(QSettings::UserScope, zsCompanyName, zsEditor);
            settings.beginGroup("layout");
            settings.beginGroup(key);
            QVariant value = settings.value("content");
            settings.endGroup();
            settings.remove(key);
            settings.beginGroup(newkey);
            settings.setValue("content", value);
            settings.endGroup();
            settings.endGroup();
            bChanged = true;
        }
    }
    if (bChanged)
    {
        zenoApp->getMainWindow()->loadSavedLayout();
    }
}

//TabBar
QSize ZPreferencesTabBar::tabSizeHint(int index) const {
    QSize s = QTabBar::tabSizeHint(index);
    s.transpose();
    return s;
}

void ZPreferencesTabBar::paintEvent(QPaintEvent* event) {
    QStylePainter painter(this);
    QStyleOptionTab opt;

    for (int i = 0; i < count(); i++)
    {
        initStyleOption(&opt, i);
        painter.drawControl(QStyle::CE_TabBarTabShape, opt);
        painter.save();

        QSize s = opt.rect.size();
        s.transpose();
        QRect r(QPoint(), s);
        r.moveCenter(opt.rect.center());
        opt.rect = r;

        QPoint c = tabRect(i).center();
        painter.translate(c);
        painter.rotate(90);
        painter.translate(-c);
        painter.drawControl(QStyle::CE_TabBarTabLabel, opt);
        painter.restore();
    }
}

ZPreferencesTabWidget::ZPreferencesTabWidget(QWidget* parent)
{

    initUI();
}

void ZPreferencesTabWidget::initUI()
{
    setTabBar(new ZPreferencesTabBar());
    setTabPosition(QTabWidget::West);
    setProperty("cssClass", "preferences");
    //language
    m_pLanguagePane = new ZLanguagePane(this);
    addTab(m_pLanguagePane, tr("Language"));
    //NASLOC pane
    m_pNASLOCPane = new ZNASLOCPane(this);
    addTab(m_pNASLOCPane, tr("NASLOC"));
    //ZenoCache pane
    m_pZenoCachePane = new ZenoCachePane(this);
    addTab(m_pZenoCachePane, tr("Zeno Cache"));
    //ray tracing pane
    m_pRayTracingPane = new ZRayTracingPane(this);
    addTab(m_pRayTracingPane, tr("Ray Tracing"));
    //shortcut panel
    m_pShortcutsPane = new ShortcutsPane(this);
    addTab(m_pShortcutsPane, tr("Shortcuts"));
    //layout manage
    m_pLayoutPane = new ZLayoutPane(this);
    addTab(m_pLayoutPane, tr("Layout Manage"));
}

void ZPreferencesTabWidget::saveSettings()
{
    //language
    m_pLanguagePane->saveValue();
    //NASLOC
    m_pNASLOCPane->saveValue();
    //zeno cache
    m_pZenoCachePane->saveValue();
    //ray tracing
    m_pRayTracingPane->saveValue();
    //shortcuts
    m_pShortcutsPane->saveValue();
    //layout
    m_pLayoutPane->saveValue();
}

ZPreferencesDlg::ZPreferencesDlg(QWidget* parent) : ZFramelessDialog(parent), m_pTabWidget(nullptr)
{
    initUI();
}

ZPreferencesDlg::~ZPreferencesDlg()
{
}

void ZPreferencesDlg::initUI()
{
    QWidget* pMainWidget = new QWidget(this);
    m_pTabWidget = new ZPreferencesTabWidget(this);
    m_pTabWidget->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    m_pOKBtn = new QPushButton(tr("OK"), this);
    m_pCancelBtn = new QPushButton(tr("Cancel"), this);
    QHBoxLayout* pHLyout = new QHBoxLayout();
    pHLyout->addWidget(m_pOKBtn);
    pHLyout->addWidget(m_pCancelBtn);
    pHLyout->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    QVBoxLayout* pLyout = new QVBoxLayout(pMainWidget);
    int margin = ZenoStyle::dpiScaled(10);
    pLyout->setContentsMargins(ZenoStyle::dpiScaled(2), margin, margin, margin);
    pLyout->addWidget(m_pTabWidget);
    pLyout->addLayout(pHLyout);
    pMainWidget->setLayout(pLyout);
    setTitleText(tr("Preferences"));
    setMainWidget(pMainWidget);
    resize(ZenoStyle::dpiScaledSize(QSize(800, 800)));
    setTitleIcon(QIcon(":/icons/toolbar_localSetting_idle.svg"));
    connect(m_pOKBtn, &QPushButton::clicked, this, [=]() {
        m_pTabWidget->saveSettings();
        accept();
    });
    connect(m_pCancelBtn, &QPushButton::clicked, this, &ZPreferencesDlg::reject);
}
