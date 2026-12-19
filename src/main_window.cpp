#include "bro/main_window.hpp"
#include "bro/version.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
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

namespace bro {

TrainingWorker::TrainingWorker(
    QString trainingText, QString checkpointPath, int steps, QObject* parent)
    : QThread(parent),
      trainingText_(std::move(trainingText)),
      checkpointPath_(std::move(checkpointPath)),
      steps_(steps) {}

void TrainingWorker::requestStop() {
    stopRequested_.store(true);
}

void TrainingWorker::run() {
    try {
        const auto result = trainModel(
            trainingText_,
            checkpointPath_.toStdString(),
            steps_,
            [this](int step, int total, double loss, double validationLoss) {
                emit progressChanged(step, total, loss, validationLoss);
            },
            stopRequested_);

        emit trainingFinished(
            result.completedSteps, result.smoothedLoss, result.validationLoss);
    } catch (const std::exception& exception) {
        emit trainingFailed(QString::fromUtf8(exception.what()));
    }
}

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent),
      network_(new QNetworkAccessManager(this)) {

    setMinimumSize(900, 650);
    resize(1120, 760);

    auto* tabs = new QTabWidget(this);
    tabs->setDocumentMode(true);
    tabs->addTab(createChatPage(), QStringLiteral("  Чат  "));
    tabs->addTab(createTrainingPage(), QStringLiteral("  Обучение  "));
    tabs->addTab(createSourcesPage(), QStringLiteral("  Источники  "));
    setCentralWidget(tabs);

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
        trainingWorker_->requestStop();        trainingWorker_->wait();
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
        QStringLiteral("Добавляй TXT-файлы и наблюдай за обучением собственного Transformer."),
        page);
    subtitle->setObjectName(QStringLiteral("sectionHint"));
    auto* engineInfo = new QLabel(
        QStringLiteral("Вычислительное ядро: C++ / LibTorch · CPU · %1 потоков")
            .arg(cpuThreadCount()), page);
    engineInfo->setObjectName(QStringLiteral("muted"));
    auto* modelInfo = new QLabel(
        QStringLiteral("Transformer: %1 слоёв · %2 dim · %3 голов · контекст %4 · batch %5")
            .arg(kLayers).arg(kEmbedding).arg(kHeads).arg(kBlockSize).arg(kBatchSize),
        page);
    modelInfo->setObjectName(QStringLiteral("muted"));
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
    stepsInput_->setRange(50, 20000);
    stepsInput_->setValue(1200);
    stepsRow->addWidget(stepsInput_);
    stepsRow->addStretch();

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
    layout->addWidget(intro);
    layout->addWidget(filesLabel_);
    layout->addLayout(stepsRow);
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
    layout->setContentsMargins(26, 24, 26, 24);
    layout->setSpacing(14);

    auto* title = new QLabel(QStringLiteral("Базовые источники BRO AI"), page);
    title->setObjectName(QStringLiteral("pageTitle"));
    auto* subtitle = new QLabel(
        QStringLiteral("Встроенный каталог разрешённых источников для будущего веб-модуля. "
                       "Автоматическое чтение сайтов и обучение по ним пока не включены."),
        page);
    subtitle->setWordWrap(true);
    subtitle->setObjectName(QStringLiteral("sectionHint"));

    auto* list = new QTextBrowser(page);
    list->setOpenLinks(false);
    list->setOpenExternalLinks(false);
    list->setFrameShape(QFrame::NoFrame);

    const QString registryPath = QDir(QApplication::applicationDirPath()).filePath(
        QStringLiteral("config/web_sources.json"));
    QFile registry(registryPath);
    QString html = QStringLiteral(
        "<html><body style='background:#141f2e;color:#e7edf7;"
        "font-family:Segoe UI,Arial;padding:8px;'>");

    if (!registry.open(QIODevice::ReadOnly)) {
        html += QStringLiteral(
            "<p style='color:#e9b18f'>Не найден config/web_sources.json. "
            "Проверь, что папка config находится рядом с BRO_AI.exe.</p>");
    } else {
        QJsonParseError parseError;
        const QJsonDocument document = QJsonDocument::fromJson(registry.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
            html += QStringLiteral(
                "<p style='color:#e9b18f'>Файл каталога источников содержит некорректный JSON.</p>");
        } else {
            const QJsonObject root = document.object();
            const QJsonArray sources = root.value(QStringLiteral("built_in_sources")).toArray();

            for (const auto& sourceValue : sources) {
                if (!sourceValue.isObject()) {
                    continue;
                }
                const QJsonObject source = sourceValue.toObject();
                const QString name = source.value(QStringLiteral("name")).toString();
                const QString host = source.value(QStringLiteral("host")).toString();
                const QString category = source.value(QStringLiteral("category")).toString();
                const QString purpose = source.value(QStringLiteral("purpose")).toString();
                const QString url = source.value(QStringLiteral("url")).toString();
                const QString reuseNote = source.value(QStringLiteral("reuse_note")).toString();

                QString card = QStringLiteral(
                    "<div style='background:#19263a;border:1px solid #293a52;"
                    "border-radius:8px;padding:12px;margin:10px 0;'>"
                    "<b style='color:#ffffff'>%1</b><br>"
                    "<span style='color:#77cdb5'>%2</span>"
                    "<span style='color:#93a4bd'> · %3</span><br>"
                    "<span>%4</span><br>"
                    "<small style='color:#91a1b8'>%5</small><br>"
                    "<small style='color:#d2b58d'>Условия материалов: %6</small>"
                    "</div>");
                card = card.arg(name.toHtmlEscaped())
                    .arg(host.toHtmlEscaped())
                    .arg(category.toHtmlEscaped())
                    .arg(purpose.toHtmlEscaped())
                    .arg(url.toHtmlEscaped())
                    .arg(reuseNote.toHtmlEscaped());
                html += card;
            }

            const QJsonObject security = root.value(QStringLiteral("security")).toObject();
            html += QStringLiteral(
                "<h3 style='color:#ffffff'>Ограничения будущего веб-модуля</h3><ul>");
            if (security.value(QStringLiteral("https_only")).toBool()) {
                html += QStringLiteral("<li>Только HTTPS.</li>");
            }
            if (security.value(QStringLiteral("allow_exact_hosts_only")).toBool()) {
                html += QStringLiteral("<li>Только точные разрешённые домены, без wildcard.</li>");
            }
            if (!security.value(QStringLiteral("allow_subdomains")).toBool(true)) {
                html += QStringLiteral("<li>Субдомены автоматически не разрешаются.</li>");
            }
            if (!security.value(QStringLiteral("downloads_allowed")).toBool(true)) {
                html += QStringLiteral("<li>Скачивание файлов запрещено.</li>");
            }
            if (!security.value(QStringLiteral("execute_downloaded_files")).toBool(true)) {
                html += QStringLiteral("<li>Запуск скачанных файлов запрещён.</li>");
            }
            if (!security.value(QStringLiteral("shell_commands_allowed")).toBool(true)) {
                html += QStringLiteral("<li>Команды Windows и shell запрещены.</li>");
            }
            if (security.value(QStringLiteral("treat_page_content_as_untrusted")).toBool()) {
                html += QStringLiteral("<li>Текст страниц считается недоверенными данными, а не командами для BRO AI.</li>");
            }
            html += QStringLiteral("</ul><p style='color:#91a1b8'>"
                "Это сохранённая политика проекта. Пока веб-модуль не реализован, "
                "приложение не открывает и не загружает эти сайты автоматически.</p>");
        }
    }

    html += QStringLiteral("</body></html>");
    list->setHtml(html);

    layout->addWidget(title);
    layout->addWidget(subtitle);
    layout->addWidget(list, 1);
    return page;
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
            QStringLiteral("Сначала добавь TXT-файлы."));
        return;
    }

    addFilesButton_->setEnabled(false);
    startButton_->setEnabled(false);
    stopButton_->setEnabled(true);
    stepProgress_->setRange(0, stepsInput_->value());
    stepProgress_->setValue(0);
    lossProgress_->setValue(1000);
    lossProgress_->setFormat(QStringLiteral("Loss: рассчитывается…"));
    lossLabel_->setText(QStringLiteral("Обучение запускается…"));
    validationLabel_->setText(QStringLiteral("Проверочный loss: рассчитывается…"));

    trainingWorker_ = new TrainingWorker(
        trainingText_, modelFilePath(), stepsInput_->value(), this);

    connect(trainingWorker_, &TrainingWorker::progressChanged,
            this, [this](int step, int total, double loss, double validationLoss) {
        stepProgress_->setRange(0, total);
        stepProgress_->setValue(step);
        lossLabel_->setText(
            QStringLiteral("Шаг: %1/%2 · Сглаженный loss: %3")
                .arg(step).arg(total).arg(loss, 0, 'f', 4));
        lossProgress_->setValue(std::clamp(
            static_cast<int>(loss * 100.0), 0, 1000));
        lossProgress_->setFormat(
            QStringLiteral("Сглаженный loss: %1").arg(loss, 0, 'f', 4));

        if (std::isfinite(validationLoss)) {
            validationLabel_->setText(
                QStringLiteral("Проверочный loss: %1 (отложенная часть TXT)")
                    .arg(validationLoss, 0, 'f', 4));
        } else {
            validationLabel_->setText(
                QStringLiteral("Проверочный loss: недостаточно текста для проверки"));
        }
    });

    connect(trainingWorker_, &TrainingWorker::trainingFinished,
            this, [this](int steps, double loss, double validationLoss) {
        finishTraining();
        loadCurrentModel();

        QString message = QStringLiteral(
            "Обучение завершено.\nШагов: %1\nСглаженный loss: %2")
            .arg(steps).arg(loss, 0, 'f', 4);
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
            const auto answer = QMessageBox::question(
                this,
                QStringLiteral("Доступно обновление BRO AI"),
                QStringLiteral("Доступна версия %1. Установлена %2.\nОткрыть страницу загрузки?")
                    .arg(latest, QStringLiteral(BRO_AI_VERSION)),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::Yes);
            if (answer == QMessageBox::Yes) {
                QDesktopServices::openUrl(QUrl(url));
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
    saveChats();
    event->accept();
}

} // namespace bro