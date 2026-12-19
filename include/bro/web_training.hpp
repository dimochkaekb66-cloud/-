#pragma once

#include <QThread>
#include <QString>
#include <QStringList>
#include <QUrl>
#include <QVector>

#include <atomic>

namespace bro {

struct WebSourceRule {
    QString id;
    QString name;
    QString host;
    QStringList allowedPathPrefixes;
    QStringList defaultUrls;
};

// Loads the embedded, built-in source registry and rejects unsafe policy settings.
QVector<WebSourceRule> loadWebSourceRules(
    const QString& registryPath,
    QString* error = nullptr);

// Exact-host, HTTPS-only URL policy. Subdomains and non-standard ports are rejected.
bool isAllowedWebUrl(
    const QUrl& url,
    const WebSourceRule& source,
    QString* reason = nullptr);

class WebTrainingWorker final : public QThread {
    Q_OBJECT
public:
    WebTrainingWorker(
        QStringList urls,
        QVector<WebSourceRule> allowedSources,
        QObject* parent = nullptr);

    void requestStop();

signals:
    void collectionProgress(int completed, int total, const QString& currentUrl);
    void collectionFinished(const QString& corpus, const QStringList& citations);
    void collectionFailed(const QString& message);

protected:
    void run() override;

private:
    QStringList urls_;
    QVector<WebSourceRule> allowedSources_;
    std::atomic_bool stopRequested_{false};
};

} // namespace bro
