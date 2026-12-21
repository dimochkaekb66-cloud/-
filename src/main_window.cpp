#include "bro/main_window.hpp"
#include "bro/version.hpp"
#include "bro/web_training.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCloseEvent>
#include <QClipboard>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProgressBar>
#include <QProcess>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStringList>
#include <QTabWidget>
#include <QTextBrowser>
#include <QTextCursor>
#include <QUrl>
#include <QVBoxLayout>
#include <QVersionNumber>

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace bro {
namespace {

int installedRamGb() {
#ifdef Q_OS_WIN
    MEMORYSTATUSEX memoryStatus{};
    memoryStatus.dwLength = sizeof(memoryStatus);
    if (GlobalMemoryStatusEx(&memoryStatus)) {
        return static_cast<int>(memoryStatus.ullTotalPhys / (1024ULL * 1024ULL * 1024ULL));
    }
#endif
    return 0;
}

} // namespace

TrainingWorker::TrainingWorker(
    QString trainingText,
    QString checkpointPath,
    int steps,
    TrainingConfig config,
    QObject* parent)
    : QThread(parent),
      trainingText_(std::move(trainingText)),
      checkpointPath_(std::move(checkpointPath)),
      steps_(steps),
      config_(config) {}

void TrainingWorker::requestStop() {
    stopRequested_.store(true);
}

void TrainingWorker::run() {
    try {
        const auto result = trainModel(
            trainingText_,
            checkpointPath_.toStdString(),
            steps_,
            config_,
            [this](int step, int total, double loss, double validationLoss,
                   int64_t validationErrors, int64_t validationTokens) {
                emit progressChanged(
                    step, total, loss, validationLoss,
                    validationErrors, validationTokens);
            },
            stopRequested_);

        emit trainingFinished(
            result.completedSteps, result.smoothedLoss, result.validationLoss,
            result.validationErrors, result.validationTokens,
            result.targetReached, result.usedGpu);
    } catch (const std::exception& exception) {
        emit trainingFailed(QString::fromUtf8(exception.what()));
    }
}

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent),
      network_(new QNetworkAccessManager(this)) {

    setMinimumSize(900, 650);
    resize(1120, 760);

    mainTabs_ = new QTabWidget(this);
    mainTabs_->setDocumentMode(true);
    mainTabs_->addTab(createChatPage(), QStringLiteral("  Чат  "));
    mainTabs_->addTab(createTrainingPage(), QStringLiteral("  Обучение  "));
    mainTabs_->addTab(createSourcesPage(), QStringLiteral("  Источники  "));
    setCentralWidget(mainTabs_);

    setStyleSheet(R"(
        QMainWindow, QWidget { background: #101722; color: #e7edf7; }
        QTabWidget::pane { border: 1px solid #263449; border-radius: 10px; }
        QTabBar::tab {
            background: #172234; color: #93a4bd; padding: 11px 22px;
            border: 0; margin-right: 4px; border-top-left-radius: 8px;
            border-top-right-radius: 8px;
        }
        QTabBar::tab:selected { background: #233a59; color: #ffffff; }
        QWidget#sidebar { background: #121d2c; border-right: 1px solid #263449; }
        QLabel#brand { color: #ffffff; font-size: 25px; font-weight: 800; }
        QLabel#brandSub { color: #6ea8f7; font-size: 10px; letter-spacing: 3px; }
        QLabel#sectionHint { color: #91a1b8; font-size: 11px; }
        QLabel#muted { color: #8d9bb2; }
        QLabel#pageTitle { color: #f3f6fb; font-size: 25px; font-weight: 700; }
        QLabel#statusPill { background: #173a35; color: #83dcc1; padding: 7px 12px; border-radius: 12px; }
        QLabel#statusPill[offline="true"] { background: #3a2a27; color: #e9b18f; }
        QPushButton {
            background: #203047; color: #eaf1fb; border: 1px solid #314663;
            border-radius: 8px; padding: 10px 14px; font-weight: 600;
        }
        QPushButton:hover { background: #2a4262; }
        QPushButton:disabled { color: #718198; background: #1b2635; }
        QPushButton#primaryButton { background: #2874d0; border: 1px solid #3888ed; color: white; }
        QPushButton#primaryButton:hover { background: #3687eb; }
        QPushButton#subtleButton { background: #1b293c; }
        QListWidget, QTextBrowser, QLineEdit {
            background: #141f2e; color: #e7edf7; border: 1px solid #293a52;
            border-radius: 8px; padding: 8px; selection-background-color: #244b7a;
        }
        QSpinBox {
            background: #141f2e; color: #e7edf7; border: 1px solid #293a52;
            border-radius: 7px; padding: 7px; min-width: 100px;
        }
        QProgressBar {
            background: #1b293c; color: #eaf1fb; border: 1px solid #2c405b;
            border-radius: 6px; height: 15px; text-align: center;
        }
        QProgressBar::chunk { background: #327fd7; border-radius: 5px; }
        QProgressBar#lossBar::chunk { background: #d78a42; }
    )");

    loadChats();
    if (!chats_.isEmpty()) {
        currentChatIndex_ = 0;
    }
    refreshChatList();
    loadCurrentModel();
    renderChat();
}

MainWindow::~MainWindow() {
    if (trainingWorker_ && trainingWorker_->isRunning()) {
        trainingWorker_->requestStop();
        trainingWorker_->wait();
    }
    if (webWorker_ && webWorker_->isRunning()) {
        webWorker_->requestStop();
        webWorker_->wait();
    }
}

QWidget* MainWindow::createChatPage() {
    auto* page = new QWidget(this);
    auto* root = new QHBoxLayout(page);
    root->setContentsMargins(0, 0, 0, 0);
    auto* splitter = new QSplitter(Qt::Horizontal, page);

    auto* sidebar = new QWidget(splitter);
    sidebar->setObjectName(QStringLiteral("sidebar"));
    auto* sidebarLayout = new QVBoxLayout(sidebar);
    sidebarLayout->setContentsMargins(16, 20, 16, 16);

    auto* brand = new QLabel(QStringLiteral("BRO AI"), sidebar);
    brand->setObjectName(QStringLiteral("brand"));
    auto* brandSub = new QLabel(QStringLiteral("NATIVE C++ AI"), sidebar);
    brandSub->setObjectName(QStringLiteral("brandSub"));
    auto* section = new QLabel(QStringLiteral("ТВОИ ДИАЛОГИ"), sidebar);
    section->setObjectName(QStringLiteral("sectionHint"));

    auto* newChatButton = new QPushButton(QStringLiteral("＋  Новый чат"), sidebar);
    newChatButton->setObjectName(QStringLiteral("primaryButton"));
    chatList_ = new QListWidget(sidebar);
    connect(newChatButton, &QPushButton::clicked,
            this, &MainWindow::createNewChat);
    connect(chatList_, &QListWidget::currentRowChanged,
            this, &MainWindow::selectChat);

    sidebarLayout->addWidget(brand);
    sidebarLayout->addWidget(brandSub);
    sidebarLayout->addSpacing(18);
    sidebarLayout->addWidget(section);
    sidebarLayout->addWidget(newChatButton);
    sidebarLayout->addWidget(chatList_, 1);

    auto* chatPanel = new QWidget(splitter);
    auto* chatLayout = new QVBoxLayout(chatPanel);
    chatLayout->setContentsMargins(18, 18, 18, 16);

    auto* header = new QHBoxLayout();
    statusLabel_ = new QLabel(QStringLiteral("○  Модель ещё не обучена"), chatPanel);
    statusLabel_->setObjectName(QStringLiteral("statusPill"));
    statusLabel_->setProperty("offline", true);

    updateButton_ = new QPushButton(QStringLiteral("↻  Проверить обновления"), chatPanel);
    updateButton_->setObjectName(QStringLiteral("subtleButton"));
    connect(updateButton_, &QPushButton::clicked,
            this, &MainWindow::checkForUpdates);
    header->addWidget(statusLabel_, 1);
    header->addWidget(updateButton_);

    chatView_ = new QTextBrowser(chatPanel);
    chatView_->setOpenExternalLinks(false);
    chatView_->setFrameShape(QFrame::NoFrame);

    auto* inputRow = new QHBoxLayout();
    promptInput_ = new QLineEdit(chatPanel);
    promptInput_->setPlaceholderText(QStringLiteral("Напиши сообщение BRO AI…"));
    auto* sendButton = new QPushButton(QStringLiteral("Отправить  ➤"), chatPanel);
    sendButton->setObjectName(QStringLiteral("primaryButton"));
    connect(sendButton, &QPushButton::clicked,
            this, &MainWindow::sendMessage);
    connect(promptInput_, &QLineEdit::returnPressed,
            this, &MainWindow::sendMessage);

    inputRow->addWidget(promptInput_, 1);
    inputRow->addWidget(sendButton);
    chatLayout->addLayout(header);
    chatLayout->addWidget(chatView_, 1);
    chatLayout->addLayout(inputRow);

    splitter->addWidget(sidebar);
    splitter->addWidget(chatPanel);
    splitter->setSizes({235, 765});
    root->addWidget(splitter);
    return page;
}

QWidget* MainWindow::createTrainingPage() {
    auto* page = new QWidget(this);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(26, 24, 26, 24);
    layout->setSpacing(14);

    auto* title = new QLabel(QStringLiteral("Обучение BRO AI"), page);
    title->setObjectName(QStringLiteral("pageTitle"));
    auto* subtitle = new QLabel(
        QStringLiteral("Добавь TXT-файлы, выбери режим и нажми «Начать обучение». BRO AI сама проверит доступное устройство."),
        page);
    subtitle->setObjectName(QStringLiteral("sectionHint"));
    const QString gpuDiagnostic = cudaDeviceDiagnostic();
    const bool gpuAvailable = cudaDeviceAvailable();
    auto* engineInfo = new QLabel(
        QStringLiteral("Вычислительное ядро: C++ / LibTorch · %1 · %2 потоков")
            .arg(gpuAvailable
                     ? QStringLiteral("видеокарта проверена и готова")
                     : QStringLiteral("видеокарта не прошла проверку — доступен CPU"))
            .arg(cpuThreadCount()), page);
    engineInfo->setObjectName(QStringLiteral("muted"));
    engineInfo->setWordWrap(true);
    auto* modelInfo = new QLabel(
        QStringLiteral("Базовая конфигурация модели: %1 слоёв · %2 dim · %3 голов · контекст %4 · batch %5")
            .arg(kLayers).arg(kEmbedding).arg(kHeads).arg(kBlockSize).arg(kBatchSize),
        page);
    modelInfo->setObjectName(QStringLiteral("muted"));

    auto* powerTitle = new QLabel(QStringLiteral("Мощность обучения"), page);
    powerTitle->setObjectName(QStringLiteral("muted"));
    powerProfileCombo_ = new QComboBox(page);
    powerProfileCombo_->addItem(QStringLiteral("Экономный — 4 слоя / 192 dim"));
    powerProfileCombo_->addItem(QStringLiteral("Сбалансированный — рекомендован для 16 ГБ"));
    powerProfileCombo_->addItem(QStringLiteral("PRO — 8 слоёв / 320 dim"));
    powerProfileCombo_->addItem(QStringLiteral("Максимум — 10 слоёв / 384 dim (32 ГБ RAM)"));
    powerProfileCombo_->setCurrentIndex(1);

    useGpuCheck_ = new QCheckBox(
        QStringLiteral("Автоматически использовать проверенную видеокарту"), page);
    useGpuCheck_->setChecked(gpuAvailable);
    useGpuCheck_->setEnabled(gpuAvailable);
    useGpuCheck_->setToolTip(
        gpuAvailable
            ? QStringLiteral("BRO AI уже проверила основные операции видеокарты и может использовать её для обучения.")
            : QStringLiteral("Видеокарта не прошла проверку. BRO AI автоматически использует процессор."));
    auto* gpuHint = new QLabel(gpuDiagnostic, page);
    gpuHint->setObjectName(QStringLiteral("sectionHint"));
    gpuHint->setWordWrap(true);
    gpuHint->setTextInteractionFlags(Qt::TextSelectableByMouse);

    auto* copyGpuDiagnosticButton = new QPushButton(
        QStringLiteral("Скопировать отчёт проверки GPU"), page);
    copyGpuDiagnosticButton->setObjectName(QStringLiteral("subtleButton"));
    connect(copyGpuDiagnosticButton, &QPushButton::clicked, this,
            [gpuDiagnostic]() {
        QApplication::clipboard()->setText(gpuDiagnostic);
    });

    auto* threadsRow = new QHBoxLayout();
    threadsRow->addWidget(new QLabel(QStringLiteral("Потоки CPU:"), page));
    cpuThreadsInput_ = new QSpinBox(page);
    cpuThreadsInput_->setRange(1, std::max(1, cpuThreadCount()));
    cpuThreadsInput_->setValue(std::min(12, std::max(1, cpuThreadCount())));
    threadsRow->addWidget(cpuThreadsInput_);
    threadsRow->addStretch();

    powerProfileInfoLabel_ = new QLabel(page);
    powerProfileInfoLabel_->setWordWrap(true);
    powerProfileInfoLabel_->setObjectName(QStringLiteral("sectionHint"));
    connect(powerProfileCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, &MainWindow::updatePowerProfileInfo);
    connect(cpuThreadsInput_, qOverload<int>(&QSpinBox::valueChanged),
            this, &MainWindow::updatePowerProfileInfo);
    updatePowerProfileInfo();
    auto* intro = new QLabel(
        QStringLiteral("Модель создаёт случайные веса и обучается предсказывать следующий символ. "
                       "Вся математика модели и обучение выполняются нативным C++-кодом."),
        page);
    intro->setWordWrap(true);
    intro->setObjectName(QStringLiteral("sectionHint"));

    filesLabel_ = new QLabel(QStringLiteral("TXT-файлы ещё не добавлены."), page);
    filesLabel_->setObjectName(QStringLiteral("muted"));

    auto* stepsRow = new QHBoxLayout();
    stepsRow->addWidget(new QLabel(QStringLiteral("Шагов обучения:"), page));
    stepsInput_ = new QSpinBox(page);
    stepsInput_->setRange(50, 100000);
    stepsInput_->setValue(1200);
    stepsRow->addWidget(stepsInput_);
    stepsRow->addStretch();

    auto* stopModeRow = new QHBoxLayout();
    untilTargetCheck_ = new QCheckBox(
        QStringLiteral("Учиться, пока ошибок не останется не больше заданного числа"), page);
    targetErrorsInput_ = new QSpinBox(page);
    targetErrorsInput_->setRange(0, 1000000);
    targetErrorsInput_->setSingleStep(1);
    targetErrorsInput_->setValue(1);
    targetErrorsInput_->setEnabled(false);
    targetErrorsInput_->setToolTip(
        QStringLiteral("Максимум неверных предсказаний следующего символа на проверочной выборке."));
    stopModeRow->addWidget(untilTargetCheck_);
    stopModeRow->addStretch();
    stopModeRow->addWidget(new QLabel(QStringLiteral("Макс. ошибок:"), page));
    stopModeRow->addWidget(targetErrorsInput_);
    connect(untilTargetCheck_, &QCheckBox::toggled, this, [this](bool enabled) {
        if (stepsInput_) stepsInput_->setEnabled(!enabled);
        if (targetErrorsInput_) targetErrorsInput_->setEnabled(enabled);
    });

    addFilesButton_ = new QPushButton(QStringLiteral("＋  Добавить TXT-файлы"), page);    addFilesButton_->setObjectName(QStringLiteral("subtleButton"));
    connect(addFilesButton_, &QPushButton::clicked,
            this, &MainWindow::chooseTextFiles);

    startButton_ = new QPushButton(QStringLiteral("▶  Начать обучение"), page);
    startButton_->setObjectName(QStringLiteral("primaryButton"));
    connect(startButton_, &QPushButton::clicked,
            this, &MainWindow::startTraining);

    stopButton_ = new QPushButton(QStringLiteral("Остановить"), page);
    stopButton_->setObjectName(QStringLiteral("subtleButton"));
    stopButton_->setEnabled(false);
    connect(stopButton_, &QPushButton::clicked,
            this, &MainWindow::stopTraining);

    stepProgress_ = new QProgressBar(page);
    stepProgress_->setRange(0, 100);
    stepProgress_->setValue(0);
    lossLabel_ = new QLabel(QStringLiteral("Ожидание запуска обучения"), page);
    lossLabel_->setObjectName(QStringLiteral("muted"));
    validationLabel_ = new QLabel(QStringLiteral("Проверочный loss: ожидание обучения"), page);
    validationLabel_->setObjectName(QStringLiteral("muted"));
    auto* lossTitle = new QLabel(
        QStringLiteral("Сглаженная ошибка обучения — чем ниже, тем лучше"), page);
    lossTitle->setObjectName(QStringLiteral("sectionHint"));
    lossProgress_ = new QProgressBar(page);
    lossProgress_->setObjectName(QStringLiteral("lossBar"));
    lossProgress_->setRange(0, 1000);
    lossProgress_->setValue(1000);
    lossProgress_->setFormat(QStringLiteral("Loss: ожидание обучения"));
    lossProgress_->setToolTip(
        QStringLiteral("Сглаженная ошибка предсказания следующего символа, а не процент ошибок."));

    layout->addWidget(title);
    layout->addWidget(subtitle);
    layout->addWidget(engineInfo);
    layout->addWidget(modelInfo);
    layout->addWidget(powerTitle);
    layout->addWidget(powerProfileCombo_);
    layout->addWidget(useGpuCheck_);
    layout->addWidget(gpuHint);
    layout->addWidget(copyGpuDiagnosticButton);
    layout->addLayout(threadsRow);
    layout->addWidget(powerProfileInfoLabel_);
    layout->addWidget(intro);
    layout->addWidget(filesLabel_);
    layout->addLayout(stepsRow);
    layout->addLayout(stopModeRow);
    layout->addWidget(addFilesButton_);
    layout->addWidget(startButton_);
    layout->addWidget(stopButton_);
    layout->addWidget(stepProgress_);
    layout->addWidget(lossLabel_);
    layout->addWidget(validationLabel_);
    layout->addWidget(lossTitle);
    layout->addWidget(lossProgress_);
    layout->addStretch();
    return page;
}


QWidget* MainWindow::createSourcesPage() {
    auto* page = new QWidget(this);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(26, 20, 26, 20);
    layout->setSpacing(10);

    auto* title = new QLabel(QStringLiteral("Обучение с сайтов"), page);
    title->setObjectName(QStringLiteral("pageTitle"));
    auto* subtitle = new QLabel(
        QStringLiteral("BRO AI загружает только страницы из встроенного списка. "
                       "Автоматического обхода ссылок нет: обрабатываются только выбранные стартовые страницы. "
                       "Профиль мощности выбери заранее на вкладке «Обучение»."),
        page);
    subtitle->setWordWrap(true);
    subtitle->setObjectName(QStringLiteral("sectionHint"));

    QString registryError;
    webSources_ = loadWebSourceRules(
        QStringLiteral(":/config/web_sources.json"), &registryError);

    auto* sourceGroup = new QGroupBox(QStringLiteral("Разрешённые сайты"), page);
    auto* sourceGrid = new QGridLayout(sourceGroup);
    webSourceChecks_.clear();
    for (int index = 0; index < webSources_.size(); ++index) {
        const auto& source = webSources_[index];
        auto* check = new QCheckBox(
            QStringLiteral("%1  (%2)").arg(source.name, source.host), sourceGroup);
        check->setProperty("sourceId", source.id);
        check->setToolTip(source.host);
        if (source.id == QStringLiteral("wikipedia_ru") ||
            source.id == QStringLiteral("mdn_web_docs")) {
            check->setChecked(true);
        }
        sourceGrid->addWidget(check, index / 2, index % 2);
        webSourceChecks_.push_back(check);
    }
    if (webSources_.isEmpty()) {
        auto* errorLabel = new QLabel(registryError, sourceGroup);
        errorLabel->setWordWrap(true);
        sourceGrid->addWidget(errorLabel, 0, 0);
    }

    auto* urlLabel = new QLabel(
        QStringLiteral("Адреса страниц (необязательно, по одному на строку)"), page);
    urlLabel->setObjectName(QStringLiteral("muted"));
    webUrlInput_ = new QPlainTextEdit(page);
    webUrlInput_->setMaximumHeight(86);
    webUrlInput_->setPlaceholderText(
        QStringLiteral("Например:\n"
                       "https://ru.wikipedia.org/wiki/JavaScript\n"
                       "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide\n\n"
                       "Оставь пустым — возьмём по одной стартовой странице каждого выбранного сайта."));

    auto* optionsRow = new QHBoxLayout();
    optionsRow->addWidget(new QLabel(QStringLiteral("Шагов обучения:"), page));
    webStepsInput_ = new QSpinBox(page);
    webStepsInput_->setRange(50, 100000);
    webStepsInput_->setValue(1200);
    optionsRow->addWidget(webStepsInput_);
    optionsRow->addStretch();
    auto* limitsLabel = new QLabel(
        QStringLiteral("До 10 страниц · до 1 000 000 символов · только HTML"),
        page);
    limitsLabel->setObjectName(QStringLiteral("muted"));
    optionsRow->addWidget(limitsLabel);

    auto* buttons = new QHBoxLayout();
    webStartButton_ = new QPushButton(
        QStringLiteral("Собрать страницы и начать обучение"), page);
    webStartButton_->setObjectName(QStringLiteral("primaryButton"));
    webStopButton_ = new QPushButton(QStringLiteral("Остановить сбор"), page);
    webStopButton_->setObjectName(QStringLiteral("subtleButton"));
    webStopButton_->setEnabled(false);
    connect(webStartButton_, &QPushButton::clicked,
            this, &MainWindow::startWebsiteTraining);
    connect(webStopButton_, &QPushButton::clicked,
            this, &MainWindow::stopWebsiteTraining);
    buttons->addWidget(webStartButton_, 1);
    buttons->addWidget(webStopButton_);

    webProgress_ = new QProgressBar(page);
    webProgress_->setRange(0, 10);
    webProgress_->setValue(0);
    webProgress_->setFormat(QStringLiteral("Загружено страниц: %v/%m"));
    webStatusLabel_ = new QLabel(
        webSources_.isEmpty()
            ? QStringLiteral("Не удалось загрузить встроенный список сайтов.")
            : QStringLiteral("Выбери сайты и нажми «Собрать страницы и начать обучение»."),
        page);
    webStatusLabel_->setWordWrap(true);
    webStatusLabel_->setObjectName(QStringLiteral("muted"));

    auto* catalogue = new QTextBrowser(page);
    catalogue->setOpenLinks(false);
    catalogue->setOpenExternalLinks(false);
    catalogue->setFrameShape(QFrame::NoFrame);
    catalogue->setMaximumHeight(160);

    QFile registry(QStringLiteral(":/config/web_sources.json"));
    QString html = QStringLiteral(
        "<html><body style='background:#141f2e;color:#e7edf7;"
        "font-family:Segoe UI,Arial;padding:6px;'>");
    if (registry.open(QIODevice::ReadOnly)) {
        QJsonParseError parseError;
        const QJsonDocument document = QJsonDocument::fromJson(registry.readAll(), &parseError);
        if (parseError.error == QJsonParseError::NoError && document.isObject()) {
            const QJsonArray sources = document.object()
                .value(QStringLiteral("built_in_sources")).toArray();
            for (const auto& sourceValue : sources) {
                const QJsonObject source = sourceValue.toObject();
                const QString name = source.value(QStringLiteral("name")).toString();
                const QString host = source.value(QStringLiteral("host")).toString();
                const QString category = source.value(QStringLiteral("category")).toString();
                const QString purpose = source.value(QStringLiteral("purpose")).toString();
                html += QStringLiteral(
                    "<p style='margin:5px 0'><b>%1</b> "
                    "<span style='color:#77cdb5'>%2</span> · %3<br>"
                    "<small style='color:#91a1b8'>%4</small></p>")
                    .arg(name.toHtmlEscaped(), host.toHtmlEscaped(),
                         category.toHtmlEscaped(), purpose.toHtmlEscaped());
            }
        }
    }
    html += QStringLiteral(
        "<p style='color:#d2b58d'>Ограничения: HTTPS, точный домен и разрешённый путь; "
        "переходы по ссылкам не выполняются, редиректы перепроверяются. "
        "Файлы, скрипты и команды Windows не запускаются.</p></body></html>");
    catalogue->setHtml(html);

    layout->addWidget(title);
    layout->addWidget(subtitle);
    layout->addWidget(sourceGroup);
    layout->addWidget(urlLabel);
    layout->addWidget(webUrlInput_);
    layout->addLayout(optionsRow);
    layout->addLayout(buttons);
    layout->addWidget(webProgress_);
    layout->addWidget(webStatusLabel_);
    layout->addWidget(catalogue, 1);
    return page;
}

void MainWindow::startWebsiteTraining() {
    if (webWorker_ && webWorker_->isRunning()) {
        return;
    }
    if (trainingWorker_ && trainingWorker_->isRunning()) {
        QMessageBox::information(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Дождись завершения текущего обучения."));
        return;
    }
    if (webSources_.isEmpty()) {
        QMessageBox::warning(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Встроенный список разрешённых сайтов недоступен."));
        return;
    }

    QVector<WebSourceRule> selectedSources;
    for (QCheckBox* check : webSourceChecks_) {
        if (!check->isChecked()) {
            continue;
        }
        const QString id = check->property("sourceId").toString();
        for (const auto& source : webSources_) {
            if (source.id == id) {
                selectedSources.push_back(source);
                break;
            }
        }
    }
    if (selectedSources.isEmpty()) {
        QMessageBox::information(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Сначала выбери хотя бы один разрешённый сайт."));
        return;
    }

    QStringList urls;
    const QString manualText = webUrlInput_->toPlainText().trimmed();
    if (manualText.isEmpty()) {
        for (const auto& source : selectedSources) {
            urls.append(source.defaultUrls);
        }
    } else {
        const QStringList lines = manualText.split(
            QLatin1Char('\n'), Qt::SkipEmptyParts);
        for (const QString& line : lines) {
            const QString rawUrl = line.trimmed();
            if (rawUrl.isEmpty()) {
                continue;
            }
            const QUrl url(rawUrl, QUrl::StrictMode);
            bool matched = false;
            for (const auto& source : selectedSources) {
                if (isAllowedWebUrl(url, source)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                QMessageBox::warning(
                    this, QStringLiteral("Адрес заблокирован"),
                    QStringLiteral("Этот адрес не относится к выбранному встроенному сайту "
                                   "или выходит за разрешённый путь:\n%1")
                        .arg(rawUrl));
                return;
            }
            const QString normalized = url.toString(QUrl::FullyEncoded);
            if (!urls.contains(normalized)) {
                urls.push_back(normalized);
            }
        }
    }

    if (urls.isEmpty() || urls.size() > 10) {
        QMessageBox::warning(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("За один запуск можно обработать от 1 до 10 страниц."));
        return;
    }

    webStartButton_->setEnabled(false);
    webStopButton_->setEnabled(true);
    webProgress_->setRange(0, urls.size());
    webProgress_->setValue(0);
    webStatusLabel_->setText(
        QStringLiteral("Подключаюсь только к выбранным разрешённым страницам…"));

    webWorker_ = new WebTrainingWorker(urls, selectedSources, this);

    connect(webWorker_, &WebTrainingWorker::collectionProgress,
            this, [this](int completed, int total, const QString& currentUrl) {
        webProgress_->setRange(0, total);
        webProgress_->setValue(completed);
        webStatusLabel_->setText(
            QStringLiteral("Получено страниц: %1/%2\n%3")
                .arg(completed).arg(total).arg(currentUrl));
    });

    connect(webWorker_, &WebTrainingWorker::collectionFinished,
            this, [this](const QString& corpus, const QStringList& citations) {
        QSaveFile file(QDir(dataDirectory()).filePath(QStringLiteral("web_training.txt")));
        if (!file.open(QIODevice::WriteOnly)) {
            webStatusLabel_->setText(
                QStringLiteral("Не удалось сохранить собранный текст: %1")
                    .arg(file.errorString()));
            return;
        }
        if (file.write(corpus.toUtf8()) < 0 || !file.commit()) {
            webStatusLabel_->setText(
                QStringLiteral("Не удалось сохранить собранный текст на диск."));
            return;
        }

        trainingText_ = corpus;
        filesLabel_->setText(
            QStringLiteral("Веб-источников: %1 · Символов: %2 · Файл: web_training.txt")
                .arg(citations.size()).arg(trainingText_.size()));
        stepsInput_->setValue(webStepsInput_->value());
        webStatusLabel_->setText(
            QStringLiteral("Собрано страниц: %1. Текст сохранён. Переключаюсь на вкладку обучения…")
                .arg(citations.size()));
        if (mainTabs_) {
            mainTabs_->setCurrentIndex(1);
        }
        startTraining();
    });

    connect(webWorker_, &WebTrainingWorker::collectionFailed,
            this, [this](const QString& message) {
        webStatusLabel_->setText(message);
        QMessageBox::warning(
            this, QStringLiteral("Сбор веб-страниц остановлен"), message);
    });

    connect(webWorker_, &QThread::finished,
            webWorker_, &QObject::deleteLater);
    connect(webWorker_, &QThread::finished, this, [this]() {
        webWorker_ = nullptr;
        webStartButton_->setEnabled(true);
        webStopButton_->setEnabled(false);
    });

    webWorker_->start();
}

void MainWindow::stopWebsiteTraining() {
    if (webWorker_ && webWorker_->isRunning()) {
        webWorker_->requestStop();
        webStopButton_->setEnabled(false);
        webStatusLabel_->setText(
            QStringLiteral("Останавливаю сбор после текущего запроса…"));
    }
}


QString MainWindow::dataDirectory() const {
    QString base = qEnvironmentVariable("LOCALAPPDATA");
    if (base.isEmpty()) {
        base = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    }
    const QString path = QDir(base).filePath(QStringLiteral("BRO_AI"));
    QDir().mkpath(path);
    return path;
}

QString MainWindow::modelFilePath() const {
    return QDir(dataDirectory()).filePath(QStringLiteral("bro_ai_cpp.pt"));
}

QString MainWindow::corpusFilePath() const {
    return QDir(dataDirectory()).filePath(QStringLiteral("training.txt"));
}

void MainWindow::loadChats() {
    chats_.clear();
    QFile file(QDir(dataDirectory()).filePath(QStringLiteral("chats.json")));
    if (!file.open(QIODevice::ReadOnly)) {
        return;
    }

    QJsonParseError parseError;
    const auto document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isArray()) {
        return;
    }

    for (const auto& chatValue : document.array()) {
        if (!chatValue.isObject()) {
            continue;
        }
        const auto object = chatValue.toObject();
        ChatSession session;
        session.title = object.value(QStringLiteral("title")).toString(
            QStringLiteral("Новый чат"));
        const auto messages = object.value(QStringLiteral("messages")).toArray();
        for (const auto& messageValue : messages) {
            const auto messageObject = messageValue.toObject();
            session.messages.push_back({
                messageObject.value(QStringLiteral("role")).toString(),
                messageObject.value(QStringLiteral("text")).toString()
            });
        }
        chats_.push_back(std::move(session));
    }
}

void MainWindow::saveChats() const {
    QJsonArray chatsArray;
    for (const auto& session : chats_) {
        QJsonArray messagesArray;
        for (const auto& message : session.messages) {
            QJsonObject messageObject;
            messageObject.insert(QStringLiteral("role"), message.role);
            messageObject.insert(QStringLiteral("text"), message.text);
            messagesArray.append(messageObject);
        }
        QJsonObject chatObject;
        chatObject.insert(QStringLiteral("title"), session.title);
        chatObject.insert(QStringLiteral("messages"), messagesArray);
        chatsArray.append(chatObject);
    }

    QSaveFile file(QDir(dataDirectory()).filePath(QStringLiteral("chats.json")));
    if (file.open(QIODevice::WriteOnly)) {
        file.write(QJsonDocument(chatsArray).toJson(QJsonDocument::Indented));
        file.commit();
    }
}

void MainWindow::refreshChatList() {
    const QSignalBlocker blocker(chatList_);
    chatList_->clear();
    for (const auto& session : chats_) {
        chatList_->addItem(session.title);
    }
    if (currentChatIndex_ >= 0 && currentChatIndex_ < chatList_->count()) {
        chatList_->setCurrentRow(currentChatIndex_);
    }
}

void MainWindow::renderChat() {
    if (!chatView_) {
        return;    }

    QString html = QStringLiteral(
        "<html><body style='background:#141f2e;color:#e7edf7;"
        "font-family:Segoe UI,Arial;padding:8px;'>");

    if (currentChatIndex_ < 0 || currentChatIndex_ >= chats_.size() ||
        chats_[currentChatIndex_].messages.isEmpty()) {
        html += QStringLiteral(
            "<h2 style='color:#f1f5fb'>Добро пожаловать в BRO AI</h2>"
            "<p style='color:#8d9bb2'>Полностью нативное C++-приложение. "
            "Открой вкладку «Обучение», чтобы загрузить TXT-файлы.</p>");
    } else {
        for (const auto& message : chats_[currentChatIndex_].messages) {
            const bool user = message.role == QStringLiteral("Ты");
            const QString label = user ? QStringLiteral("ТЫ") : QStringLiteral("BRO AI");
            const QString background = user ? QStringLiteral("#24446f")
                                            : QStringLiteral("#19263a");
            const QString labelColor = user ? QStringLiteral("#9db7dc")
                                            : QStringLiteral("#77cdb5");
            const QString escaped = message.text.toHtmlEscaped()
                .replace(QStringLiteral("\n"), QStringLiteral("<br>"));
            html += QStringLiteral(
                "<p style='text-align:%1;margin:18px 4px;'>"
                "<span style='color:%2;font-weight:700'>%3</span><br>"
                "<span style='display:inline-block;background:%4;color:#fff;"
                "padding:9px 13px;border-radius:8px;'>%5</span></p>")
                .arg(user ? QStringLiteral("right") : QStringLiteral("left"),
                     labelColor, label, background, escaped);
        }
    }

    html += QStringLiteral("</body></html>");
    chatView_->setHtml(html);
    chatView_->moveCursor(QTextCursor::End);
}

void MainWindow::selectChat(int row) {
    if (row < 0 || row >= chats_.size()) {
        return;
    }
    currentChatIndex_ = row;
    renderChat();
}

void MainWindow::createNewChat() {
    ChatSession session;
    session.title = QStringLiteral("Новый чат");
    chats_.push_back(std::move(session));
    currentChatIndex_ = chats_.size() - 1;
    saveChats();
    refreshChatList();
    renderChat();
    promptInput_->setFocus();
}

void MainWindow::sendMessage() {
    const QString text = promptInput_->text().trimmed();
    if (text.isEmpty()) {
        return;
    }
    if (!model_) {
        QMessageBox::information(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Сначала обучи BRO AI на TXT-файлах."));
        return;
    }
    if (currentChatIndex_ < 0 || currentChatIndex_ >= chats_.size()) {
        createNewChat();
    }

    auto& session = chats_[currentChatIndex_];
    session.messages.push_back({QStringLiteral("Ты"), text});
    if (session.title == QStringLiteral("Новый чат")) {
        session.title = text.left(28);
    }

    try {
        session.messages.push_back({
            QStringLiteral("BRO AI"), generateText(*model_, text)});
    } catch (const std::exception& exception) {
        session.messages.push_back({
            QStringLiteral("BRO AI"),
            QStringLiteral("Ошибка генерации: %1")
                .arg(QString::fromUtf8(exception.what()))});
    }

    promptInput_->clear();
    saveChats();
    refreshChatList();
    renderChat();
}

void MainWindow::chooseTextFiles() {
    const QStringList paths = QFileDialog::getOpenFileNames(
        this, QStringLiteral("Выбери TXT-файлы"), QString(),
        QStringLiteral("Текстовые файлы (*.txt)"));

    if (paths.isEmpty()) {
        return;
    }

    QStringList documents;
    for (const QString& path : paths) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(
                this, QStringLiteral("Не удалось открыть файл"), path);
            continue;
        }

        QByteArray bytes = file.readAll();
        if (bytes.startsWith("\xEF\xBB\xBF")) {
            bytes.remove(0, 3);
        }
        documents.push_back(QString::fromUtf8(bytes));
    }

    if (documents.isEmpty()) {        return;
    }

    trainingText_ = documents.join(QStringLiteral("\n\n"));
    QSaveFile corpusFile(corpusFilePath());
    if (corpusFile.open(QIODevice::WriteOnly)) {
        corpusFile.write(trainingText_.toUtf8());
        corpusFile.commit();
    }

    filesLabel_->setText(
        QStringLiteral("Добавлено файлов: %1 · Символов: %2")
            .arg(documents.size()).arg(trainingText_.size()));
    startButton_->setEnabled(true);
}

void MainWindow::startTraining() {
    if (trainingWorker_ && trainingWorker_->isRunning()) {
        return;
    }

    if (trainingText_.isEmpty()) {
        QFile corpus(corpusFilePath());
        if (corpus.open(QIODevice::ReadOnly)) {
            trainingText_ = QString::fromUtf8(corpus.readAll());
        }
    }

    if (trainingText_.isEmpty()) {
        QMessageBox::information(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Сначала добавь TXT-файлы или собери текст на вкладке «Источники»."));
        return;
    }

    if (QFileInfo::exists(modelFilePath())) {
        const auto answer = QMessageBox::warning(
            this,
            QStringLiteral("Текущая модель будет заменена"),
            QStringLiteral("Каждый запуск обучения сейчас создаёт новые случайные веса, "
                           "а не продолжает старое обучение. Существующая модель будет заменена "
                           "после успешного сохранения нового чекпоинта.\n\nПродолжить?"),
            QMessageBox::Yes | QMessageBox::No,
            QMessageBox::No);
        if (answer != QMessageBox::Yes) {
            return;
        }
    }

    const int selectedProfile = powerProfileCombo_ ? powerProfileCombo_->currentIndex() : 1;
    const int totalRam = installedRamGb();
    const int requiredRam = recommendedRamGb(selectedProfile);
    if (totalRam > 0 && totalRam < requiredRam) {
        const auto answer = QMessageBox::warning(
            this,
            QStringLiteral("Мало оперативной памяти для этого профиля"),
            QStringLiteral("Профиль «%1» рекомендуется запускать с %2 ГБ RAM. "
                           "На этом ПК обнаружено %3 ГБ. Обучение может замедлиться "
                           "из-за файла подкачки или завершиться нехваткой памяти.\n\nПродолжить?")
                .arg(trainingPresetName(selectedProfile))
                .arg(requiredRam)
                .arg(totalRam),
            QMessageBox::Yes | QMessageBox::No,
            QMessageBox::No);
        if (answer != QMessageBox::Yes) {
            return;
        }
    }

    addFilesButton_->setEnabled(false);
    startButton_->setEnabled(false);
    stopButton_->setEnabled(true);
    if (powerProfileCombo_) powerProfileCombo_->setEnabled(false);
    if (cpuThreadsInput_) cpuThreadsInput_->setEnabled(false);
    if (stepsInput_) stepsInput_->setEnabled(false);
    if (untilTargetCheck_) untilTargetCheck_->setEnabled(false);
    if (targetErrorsInput_) targetErrorsInput_->setEnabled(false);
    if (useGpuCheck_) useGpuCheck_->setEnabled(false);
    const bool trainUntilTarget = untilTargetCheck_ && untilTargetCheck_->isChecked();
    if (trainUntilTarget) {
        stepProgress_->setRange(0, 0);
    } else {
        stepProgress_->setRange(0, stepsInput_->value());
    }
    stepProgress_->setValue(0);
    lossProgress_->setValue(1000);
    lossProgress_->setFormat(QStringLiteral("Loss: рассчитывается…"));
    lossLabel_->setText(QStringLiteral("Обучение запускается…"));
    validationLabel_->setText(QStringLiteral("Проверка точности: рассчитывается…"));

    TrainingConfig trainingConfig = trainingConfigForPreset(
        powerProfileCombo_ ? powerProfileCombo_->currentIndex() : 1,
        cpuThreadsInput_ ? cpuThreadsInput_->value() : cpuThreadCount());
    trainingConfig.useGpu = useGpuCheck_ && useGpuCheck_->isChecked();
    trainingConfig.trainUntilMaxErrors = trainUntilTarget;
    trainingConfig.targetMaxValidationErrors =
        targetErrorsInput_ ? targetErrorsInput_->value() : 1;
    trainingConfig.validationPatience = 3;
    const bool willUseGpu = trainingConfig.useGpu && cudaDeviceAvailable();

    trainingWorker_ = new TrainingWorker(
        trainingText_,
        modelFilePath(),
        stepsInput_->value(),
        trainingConfig,
        this);

    connect(trainingWorker_, &TrainingWorker::progressChanged,
            this, [this, willUseGpu, trainUntilTarget](
                      int step, int total, double loss, double validationLoss,
                      qint64 validationErrors, qint64 validationTokens) {
        if (total > 0) {
            stepProgress_->setRange(0, total);
            stepProgress_->setValue(step);
        } else {
            stepProgress_->setRange(0, 0);
        }
        lossLabel_->setText(
            total > 0
                ? QStringLiteral("%1 · шаг %2/%3 · сглаженный loss: %4")
                      .arg(willUseGpu ? QStringLiteral("GPU") : QStringLiteral("CPU"))
                      .arg(step).arg(total).arg(loss, 0, 'f', 4)
                : QStringLiteral("%1 · шаг %2 · обучение до достижения цели · loss: %3")
                      .arg(willUseGpu ? QStringLiteral("GPU") : QStringLiteral("CPU"))
                      .arg(step).arg(loss, 0, 'f', 4));
        lossProgress_->setValue(std::clamp(
            static_cast<int>(loss * 100.0), 0, 1000));
        lossProgress_->setFormat(
            QStringLiteral("Сглаженный loss: %1").arg(loss, 0, 'f', 4));

        if (std::isfinite(validationLoss)) {
            const QString metricText = validationTokens > 0
                ? QStringLiteral("Ошибок: %1 из %2 предсказаний")
                      .arg(validationErrors).arg(validationTokens)
                : QStringLiteral("Ошибки: проверка ещё не проводилась");
            validationLabel_->setText(
                QStringLiteral("Проверочный loss: %1 · %2%3")
                    .arg(validationLoss, 0, 'f', 4)
                    .arg(metricText)
                    .arg(trainUntilTarget
                        ? QStringLiteral(" · цель: не больше %1 ошибок (3 проверки подряд)")
                              .arg(targetErrorsInput_->value())
                        : QString()));
        } else {
            validationLabel_->setText(
                QStringLiteral("Проверка ошибок: недостаточно текста для проверки"));
        }
    });

    connect(trainingWorker_, &TrainingWorker::trainingFinished,
            this, [this, trainUntilTarget, willUseGpu](
                      int steps, double loss, double validationLoss,
                      qint64 validationErrors, qint64 validationTokens,
                      bool targetReached, bool usedGpu) {
        finishTraining();
        loadCurrentModel();

        QString message = targetReached
            ? QStringLiteral("Цель достигнута: ошибок не больше заданного лимита на проверке три раза подряд.")
            : (trainUntilTarget
                ? QStringLiteral("Обучение остановлено вручную до достижения лимита ошибок.")
                : QStringLiteral("Обучение завершено по числу шагов."));
        message += QStringLiteral(
            "\nУстройство: %1\nШагов: %2\nСглаженный loss: %3"
            "\nОшибок на проверке: %4 из %5")
            .arg(usedGpu ? QStringLiteral("GPU") : QStringLiteral("CPU"))
            .arg(steps).arg(loss, 0, 'f', 4)
            .arg(validationErrors).arg(validationTokens);
        if (std::isfinite(validationLoss)) {
            message += QStringLiteral("\nПроверочный loss: %1")
                .arg(validationLoss, 0, 'f', 4);
        }
        QMessageBox::information(this, QStringLiteral("BRO AI"), message);
    });

    connect(trainingWorker_, &TrainingWorker::trainingFailed,
            this, [this](const QString& message) {
        finishTraining();
        QMessageBox::critical(
            this, QStringLiteral("Ошибка обучения"), message);
    });

    connect(trainingWorker_, &QThread::finished,
            trainingWorker_, &QObject::deleteLater);
    connect(trainingWorker_, &QThread::finished,
            this, [this]() { trainingWorker_ = nullptr; });

    trainingWorker_->start();
}

void MainWindow::updatePowerProfileInfo() {
    if (!powerProfileCombo_ || !cpuThreadsInput_ || !powerProfileInfoLabel_) {
        return;
    }
    const int profileId = powerProfileCombo_->currentIndex();
    const TrainingConfig config =
        trainingConfigForPreset(profileId, cpuThreadsInput_->value());
    const int totalRam = installedRamGb();
    const int requiredRam = recommendedRamGb(profileId);
    const QString ramText = totalRam > 0
        ? QStringLiteral("Обнаружено RAM: %1 ГБ.").arg(totalRam)
        : QStringLiteral("Объём RAM не удалось определить автоматически.");
    const QString warning = totalRam > 0 && totalRam < requiredRam
        ? QStringLiteral(" Внимание: этому профилю рекомендуется минимум %1 ГБ RAM.")
              .arg(requiredRam)
        : QString();
    const QString cpuText = QStringLiteral("CPU: %1 из %2 потоков.")
        .arg(config.cpuThreads).arg(cpuThreadCount());
    const QString architecture = QStringLiteral(
        "Конфигурация: %1 слоёв · embedding %2 · %3 голов · контекст %4 · batch %5.\n%6 %7%8")
        .arg(config.layers).arg(config.embedding).arg(config.heads)
        .arg(config.blockSize).arg(config.batchSize)
        .arg(cpuText, ramText, warning);
    powerProfileInfoLabel_->setText(architecture);
}

void MainWindow::stopTraining() {
    if (trainingWorker_ && trainingWorker_->isRunning()) {
        trainingWorker_->requestStop();
        stopButton_->setEnabled(false);
        lossLabel_->setText(QStringLiteral("Останавливаю обучение…"));
    }
}

void MainWindow::finishTraining() {
    addFilesButton_->setEnabled(true);
    startButton_->setEnabled(true);
    stopButton_->setEnabled(false);
    if (powerProfileCombo_) powerProfileCombo_->setEnabled(true);
    if (cpuThreadsInput_) cpuThreadsInput_->setEnabled(true);
    if (untilTargetCheck_) untilTargetCheck_->setEnabled(true);
    if (stepsInput_) stepsInput_->setEnabled(!untilTargetCheck_ || !untilTargetCheck_->isChecked());
    if (targetErrorsInput_) targetErrorsInput_->setEnabled(untilTargetCheck_ && untilTargetCheck_->isChecked());
    if (useGpuCheck_) useGpuCheck_->setEnabled(cudaDeviceAvailable());
}

void MainWindow::loadCurrentModel() {
    const QString path = modelFilePath();
    if (!QFileInfo::exists(path)) {
        setStatus(QStringLiteral("○  Модель ещё не обучена"), false);
        return;
    }

    try {
        model_ = loadModel(path.toStdString());
        setStatus(QStringLiteral("●  C++-модель загружена"), true);
    } catch (const std::exception& exception) {
        model_.reset();
        setStatus(QStringLiteral("Ошибка загрузки C++-модели"), false);
        QMessageBox::warning(
            this, QStringLiteral("BRO AI"),
            QStringLiteral("Не удалось загрузить модель:\n%1")
                .arg(QString::fromUtf8(exception.what())));
    }
}

void MainWindow::setStatus(const QString& text, bool online) {
    statusLabel_->setText(text);
    statusLabel_->setProperty("offline", !online);
    statusLabel_->style()->unpolish(statusLabel_);
    statusLabel_->style()->polish(statusLabel_);
}

void MainWindow::checkForUpdates() {
    if (!updateButton_->isEnabled()) {
        return;
    }

    updateButton_->setEnabled(false);
    updateButton_->setText(QStringLiteral("Проверяю…"));

    QNetworkRequest request(
        QUrl(QStringLiteral("https://api.github.com/repos/dimochkaekb66-cloud/-/releases/latest")));
    request.setRawHeader("Accept", "application/vnd.github+json");
    request.setRawHeader("User-Agent", "BRO-AI-Native-CPP");

    QNetworkReply* reply = network_->get(request);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        const int statusCode =
            reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const QByteArray response = reply->readAll();
        const auto networkError = reply->error();
        const QString errorText = reply->errorString();
        reply->deleteLater();

        updateButton_->setEnabled(true);
        updateButton_->setText(QStringLiteral("Проверить обновления"));

        if (statusCode == 404) {
            QMessageBox::information(
                this, QStringLiteral("Обновления BRO AI"),
                QStringLiteral("Опубликованных обновлений пока нет."));
            return;
        }
        if (networkError != QNetworkReply::NoError) {
            QMessageBox::warning(
                this, QStringLiteral("Проверка обновлений"),
                QStringLiteral("Не удалось связаться с GitHub:\n%1").arg(errorText));
            return;
        }

        QJsonParseError parseError;
        const auto document = QJsonDocument::fromJson(response, &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
            QMessageBox::warning(
                this, QStringLiteral("Проверка обновлений"),
                QStringLiteral("GitHub вернул некорректный ответ."));
            return;
        }

        const auto object = document.object();
        QString latest = object.value(QStringLiteral("tag_name")).toString();
        if (latest.startsWith(QLatin1Char('v')) ||
            latest.startsWith(QLatin1Char('V'))) {
            latest.remove(0, 1);
        }

        const QVersionNumber installed =
            QVersionNumber::fromString(QStringLiteral(BRO_AI_VERSION));
        const QVersionNumber available = QVersionNumber::fromString(latest);

        if (available.isNull()) {
            QMessageBox::warning(
                this, QStringLiteral("Проверка обновлений"),
                QStringLiteral("Не удалось прочитать номер версии на GitHub."));
        } else if (QVersionNumber::compare(available, installed) > 0) {
            const QString url = object.value(QStringLiteral("html_url")).toString(
                QStringLiteral("https://github.com/dimochkaekb66-cloud/-/releases"));
            const QString updaterPath = QDir(QApplication::applicationDirPath())
                .filePath(QStringLiteral("BRO_AI_Updater.exe"));
            const bool hasUpdater = QFileInfo::exists(updaterPath);
            const QString prompt = hasUpdater
                ? QStringLiteral("Доступна версия %1. Установлена %2.\n\n"
                                 "Обновлятор скачает только изменившиеся файлы, "
                                 "проверит их контрольные суммы и сохранит веса модели, чаты и базу знаний. "
                                 "Для некоторых переходов может потребоваться полная установка.\n\n"
                                 "Установить обновление?")
                      .arg(latest, QStringLiteral(BRO_AI_VERSION))
                : QStringLiteral("Доступна версия %1. Установлена %2.\n\n"
                                 "В этой версии ещё нет встроенного обновлятора. "
                                 "Для первого обновления потребуется скачать полный ZIP.\n\n"
                                 "Открыть страницу загрузки?")
                      .arg(latest, QStringLiteral(BRO_AI_VERSION));
            const auto answer = QMessageBox::question(
                this,
                QStringLiteral("Доступно обновление BRO AI"),
                prompt,
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::Yes);
            if (answer == QMessageBox::Yes) {
                if (hasUpdater) {
                    QStringList arguments{
                        QStringLiteral("--repo"),
                        QStringLiteral("dimochkaekb66-cloud/-"),
                        QStringLiteral("--install-dir"),
                        QApplication::applicationDirPath(),
                        QStringLiteral("--installed-version"),
                        QStringLiteral(BRO_AI_VERSION),
                        QStringLiteral("--parent-pid"),
#ifdef Q_OS_WIN
                        QString::number(static_cast<quint32>(GetCurrentProcessId()))
#else
                        QStringLiteral("0")
#endif
                    };
                    if (QProcess::startDetached(
                            updaterPath, arguments, QApplication::applicationDirPath())) {
                        QApplication::quit();
                        return;
                    }
                    QMessageBox::warning(
                        this, QStringLiteral("Обновление BRO AI"),
                        QStringLiteral("Не удалось запустить BRO_AI_Updater.exe."));
                } else {
                    QDesktopServices::openUrl(QUrl(url));
                }
            }
        } else {
            QMessageBox::information(
                this, QStringLiteral("Обновления BRO AI"),
                QStringLiteral("Установлена актуальная версия BRO AI %1.")
                    .arg(QStringLiteral(BRO_AI_VERSION)));
        }
    });
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (trainingWorker_ && trainingWorker_->isRunning()) {
        trainingWorker_->requestStop();
        trainingWorker_->wait();
    }
    if (webWorker_ && webWorker_->isRunning()) {
        webWorker_->requestStop();
        webWorker_->wait();
    }
    saveChats();
    event->accept();
}

} // namespace bro