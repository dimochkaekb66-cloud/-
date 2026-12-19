#pragma once

#include "bro/model.hpp"
#include "bro/web_training.hpp"

#include <QMainWindow>
#include <QThread>
#include <QPair>
#include <QString>
#include <QVector>

#include <atomic>
#include <memory>

class QLabel;
class QCheckBox;
class QComboBox;
class QPlainTextEdit;
class QLineEdit;
class QListWidget;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QDoubleSpinBox;
class QTabWidget;
class QTextBrowser;
class QNetworkAccessManager;
class QCloseEvent;

namespace bro {

class TrainingWorker final : public QThread {
    Q_OBJECT
public:
    TrainingWorker(
        QString trainingText,
        QString checkpointPath,
        int steps,
        TrainingConfig config,
        QObject* parent = nullptr);

    void requestStop();

signals:
    void progressChanged(
        int step, int total, double trainingLoss, double validationLoss,
        qint64 validationErrors, qint64 validationTokens);
    void trainingFinished(
        int steps, double trainingLoss, double validationLoss,
        qint64 validationErrors, qint64 validationTokens,
        bool targetReached, bool usedGpu);
    void trainingFailed(const QString& message);

protected:
    void run() override;

private:
    QString trainingText_;
    QString checkpointPath_;
    int steps_;
    TrainingConfig config_;
    std::atomic_bool stopRequested_{false};
};

struct ChatMessage {
    QString role;
    QString text;
};

struct ChatSession {
    QString title;
    QVector<ChatMessage> messages;
};

class MainWindow final : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

protected:
    void closeEvent(QCloseEvent* event) override;

private:
    QWidget* createChatPage();
    QWidget* createTrainingPage();
    QWidget* createSourcesPage();
    void startWebsiteTraining();
    void stopWebsiteTraining();

    void loadChats();
    void saveChats() const;
    void refreshChatList();
    void renderChat();
    void selectChat(int row);
    void createNewChat();
    void sendMessage();

    void chooseTextFiles();
    void startTraining();
    void updatePowerProfileInfo();
    void stopTraining();
    void finishTraining();
    void loadCurrentModel();
    void checkForUpdates();

    QString dataDirectory() const;
    QString modelFilePath() const;
    QString corpusFilePath() const;
    void setStatus(const QString& text, bool online);

    QVector<ChatSession> chats_;
    int currentChatIndex_ = -1;
    QString trainingText_;
    std::shared_ptr<NativeModel> model_;
    TrainingWorker* trainingWorker_ = nullptr;
    WebTrainingWorker* webWorker_ = nullptr;
    QVector<WebSourceRule> webSources_;
    QVector<QCheckBox*> webSourceChecks_;
    QNetworkAccessManager* network_ = nullptr;
    QTabWidget* mainTabs_ = nullptr;

    QListWidget* chatList_ = nullptr;
    QTextBrowser* chatView_ = nullptr;
    QLineEdit* promptInput_ = nullptr;
    QLabel* statusLabel_ = nullptr;
    QPushButton* updateButton_ = nullptr;

    QLabel* filesLabel_ = nullptr;
    QSpinBox* stepsInput_ = nullptr;
    QProgressBar* stepProgress_ = nullptr;
    QProgressBar* lossProgress_ = nullptr;
    QLabel* lossLabel_ = nullptr;
    QLabel* validationLabel_ = nullptr;
    QLabel* powerProfileInfoLabel_ = nullptr;
    QComboBox* powerProfileCombo_ = nullptr;
    QSpinBox* cpuThreadsInput_ = nullptr;
    QCheckBox* useGpuCheck_ = nullptr;
    QCheckBox* untilTargetCheck_ = nullptr;
    QSpinBox* targetErrorsInput_ = nullptr;
    QPushButton* addFilesButton_ = nullptr;
    QPushButton* startButton_ = nullptr;
    QPushButton* stopButton_ = nullptr;

    QPlainTextEdit* webUrlInput_ = nullptr;
    QSpinBox* webStepsInput_ = nullptr;
    QPushButton* webStartButton_ = nullptr;
    QPushButton* webStopButton_ = nullptr;
    QProgressBar* webProgress_ = nullptr;
    QLabel* webStatusLabel_ = nullptr;
};

} // namespace bro
