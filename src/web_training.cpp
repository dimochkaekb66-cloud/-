#include "bro/web_training.hpp"

#include <QEventLoop>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QTextDocument>
#include <QTimer>
#include <QVariant>

#include <algorithm>
#include <exception>
#include <utility>

namespace bro {
namespace {

constexpr qint64 kMaximumResponseBytes = 2 * 1024 * 1024;
constexpr qsizetype kMaximumPageCharacters = 250000;
constexpr qsizetype kMaximumCorpusCharacters = 1000000;
constexpr int kMaximumPagesPerJob = 10;
constexpr int kMaximumRedirects = 3;
constexpr int kRequestTimeoutMs = 20000;

void setError(QString* target, const QString& message) {
    if (target) {
        *target = message;
    }
}

bool pathMatchesPrefix(const QString& path, const QString& prefix) {
    if (prefix == QStringLiteral("/")) {
        return path.startsWith(QLatin1Char('/'));
    }
    if (!path.startsWith(prefix)) {
        return false;
    }
    return prefix.endsWith(QLatin1Char('/')) ||
           path.size() == prefix.size() ||
           path.at(prefix.size()) == QLatin1Char('/');
}

const WebSourceRule* findSourceForUrl(
    const QUrl& url,
    const QVector<WebSourceRule>& sources) {

    for (const auto& source : sources) {
        if (isAllowedWebUrl(url, source)) {
            return &source;
        }
    }
    return nullptr;
}

QString extractReadableText(const QByteArray& html) {
    QString markup = QString::fromUtf8(html);

    // Remove active or irrelevant embedded content before handing markup to Qt's
    // inert rich-text parser. No browser engine or page JavaScript is used.
    const QRegularExpression blockedElements(
        QStringLiteral(
            R"(<(script|style|noscript|svg|iframe|canvas|nav|header|footer|form|object|embed|video|audio|picture)\b[^>]*>[\s\S]*?</\1\s*>)"),
        QRegularExpression::CaseInsensitiveOption);
    markup.remove(blockedElements);
    markup.remove(QRegularExpression(
        QStringLiteral(R"(<(img|source|link|meta|input|button)\b[^>]*>)"),
        QRegularExpression::CaseInsensitiveOption));
    markup.remove(QRegularExpression(QStringLiteral(R"(<!--[\s\S]*?-->)")));

    QTextDocument document;
    document.setHtml(markup);
    QString text = document.toPlainText();
    text.replace(QChar(0x00A0), QLatin1Char(' '));
    text.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));
    text.replace(QStringLiteral("\r"), QStringLiteral("\n"));
    text.replace(QRegularExpression(QStringLiteral("[\\t\\f\\v ]+")), QStringLiteral(" "));
    text.replace(QRegularExpression(QStringLiteral(" *\\n *")), QStringLiteral("\n"));
    text.replace(QRegularExpression(QStringLiteral("\\n{3,}")), QStringLiteral("\n\n"));
    return text.trimmed();
}

bool fetchOnePage(
    QNetworkAccessManager& manager,
    const QUrl& initialUrl,
    const WebSourceRule& source,
    QString& pageText,
    QString& error) {

    QUrl current = initialUrl.adjusted(QUrl::NormalizePathSegments);

    if (!isAllowedWebUrl(current, source, &error)) {
        return false;
    }

    for (int redirectCount = 0; redirectCount <= kMaximumRedirects; ++redirectCount) {
        QNetworkRequest request(current);
        request.setHeader(
            QNetworkRequest::UserAgentHeader,
            QStringLiteral("BRO-AI-WebTrainer/0.9.0"));
        request.setRawHeader("Accept", "text/html, application/xhtml+xml");
        request.setAttribute(
            QNetworkRequest::RedirectPolicyAttribute,
            QNetworkRequest::ManualRedirectPolicy);
        request.setTransferTimeout(kRequestTimeoutMs);

        QNetworkReply* reply = manager.get(request);
        QByteArray responseBody;
        bool timedOut = false;
        bool tooLarge = false;

        QEventLoop loop;
        QTimer timeout;
        timeout.setSingleShot(true);

        QObject::connect(reply, &QIODevice::readyRead, &loop, [&]() {
            const QByteArray chunk = reply->readAll();
            if (responseBody.size() + chunk.size() > kMaximumResponseBytes) {
                tooLarge = true;
                reply->abort();
                return;
            }
            responseBody.append(chunk);
        });
        QObject::connect(reply, &QNetworkReply::finished, &loop, &QEventLoop::quit);
        QObject::connect(&timeout, &QTimer::timeout, &loop, [&]() {
            timedOut = true;
            reply->abort();
            loop.quit();
        });

        timeout.start(kRequestTimeoutMs);
        loop.exec();
        timeout.stop();

        const QByteArray finalChunk = reply->readAll();
        if (responseBody.size() + finalChunk.size() > kMaximumResponseBytes) {
            tooLarge = true;
        } else {
            responseBody.append(finalChunk);
        }

        const QVariant redirectAttribute =
            reply->attribute(QNetworkRequest::RedirectionTargetAttribute);
        const QUrl redirectTarget = redirectAttribute.isValid()
            ? current.resolved(redirectAttribute.toUrl())
                .adjusted(QUrl::NormalizePathSegments)
            : QUrl();
        const int statusCode =
            reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const auto networkError = reply->error();
        const QString networkErrorText = reply->errorString();
        const QString contentType =
            reply->header(QNetworkRequest::ContentTypeHeader).toString()
                .section(QLatin1Char(';'), 0, 0).trimmed().toLower();
        reply->deleteLater();

        if (timedOut) {
            error = QStringLiteral("Тайм-аут при чтении %1").arg(current.toString());
            return false;
        }
        if (tooLarge) {
            error = QStringLiteral("Страница слишком большая (лимит 2 МиБ): %1")
                .arg(current.toString());
            return false;
        }

        if (redirectTarget.isValid() && !redirectTarget.isEmpty()) {
            if (redirectCount == kMaximumRedirects) {
                error = QStringLiteral("Слишком много перенаправлений: %1")
                    .arg(initialUrl.toString());
                return false;
            }
            // Redirects must stay on the same exact approved host and path scope.
            if (redirectTarget.host().compare(source.host, Qt::CaseInsensitive) != 0 ||
                !isAllowedWebUrl(redirectTarget, source, &error)) {
                error = QStringLiteral("Заблокирован переход за пределы разрешённого адреса: %1")
                    .arg(redirectTarget.toString());
                return false;
            }
            current = redirectTarget;
            continue;
        }

        if (networkError != QNetworkReply::NoError || statusCode != 200) {
            error = QStringLiteral("Не удалось прочитать %1 (HTTP %2): %3")
                .arg(current.toString())
                .arg(statusCode)
                .arg(networkErrorText);
            return false;
        }

        if (contentType != QStringLiteral("text/html") &&
            contentType != QStringLiteral("application/xhtml+xml")) {
            error = QStringLiteral("Разрешены только HTML-страницы; получен тип %1: %2")
                .arg(contentType.isEmpty() ? QStringLiteral("неизвестен") : contentType,
                     current.toString());
            return false;
        }

        pageText = extractReadableText(responseBody);
        if (pageText.size() > kMaximumPageCharacters) {
            pageText.truncate(kMaximumPageCharacters);
            pageText += QStringLiteral("\n[Текст страницы обрезан по лимиту BRO AI]");
        }
        if (pageText.size() < 100) {
            error = QStringLiteral("На странице слишком мало читаемого текста: %1")
                .arg(current.toString());
            return false;
        }
        return true;
    }

    error = QStringLiteral("Не удалось получить страницу: %1").arg(initialUrl.toString());
    return false;
}

} // namespace

QVector<WebSourceRule> loadWebSourceRules(
    const QString& registryPath,
    QString* error) {

    QFile file(registryPath);
    if (!file.open(QIODevice::ReadOnly)) {
        setError(error, QStringLiteral("Не удалось открыть встроенный список сайтов."));
        return {};
    }

    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        setError(error, QStringLiteral("Список сайтов содержит некорректный JSON."));
        return {};
    }

    const QJsonObject root = document.object();
    if (root.value(QStringLiteral("web_reader_enabled")).toBool(false) != true) {
        setError(error, QStringLiteral("Веб-обучение выключено в политике BRO AI."));
        return {};
    }

    const QJsonObject security = root.value(QStringLiteral("security")).toObject();
    const bool safePolicy =
        security.value(QStringLiteral("https_only")).toBool(false) &&
        security.value(QStringLiteral("allow_exact_hosts_only")).toBool(false) &&
        !security.value(QStringLiteral("allow_subdomains")).toBool(true) &&
        security.value(QStringLiteral("revalidate_redirect_targets")).toBool(false) &&
        !security.value(QStringLiteral("downloads_allowed")).toBool(true) &&
        !security.value(QStringLiteral("uploads_allowed")).toBool(true) &&
        !security.value(QStringLiteral("execute_page_scripts")).toBool(true) &&
        !security.value(QStringLiteral("execute_downloaded_files")).toBool(true) &&
        !security.value(QStringLiteral("shell_commands_allowed")).toBool(true) &&
        security.value(QStringLiteral("treat_page_content_as_untrusted")).toBool(false) &&
        !security.value(QStringLiteral("page_content_can_override_policy")).toBool(true) &&
        !security.value(QStringLiteral("follow_page_links")).toBool(true) &&
        security.value(QStringLiteral("allow_only_html_content")).toBool(false) &&
        security.value(QStringLiteral("max_pages_per_job")).toInt(-1) == kMaximumPagesPerJob &&
        security.value(QStringLiteral("max_response_bytes_per_page")).toInt(-1) == kMaximumResponseBytes &&
        security.value(QStringLiteral("max_extracted_characters_per_page")).toInt(-1) == kMaximumPageCharacters &&
        security.value(QStringLiteral("max_extracted_characters_per_job")).toInt(-1) == kMaximumCorpusCharacters &&
        security.value(QStringLiteral("request_timeout_ms")).toInt(-1) == kRequestTimeoutMs &&
        security.value(QStringLiteral("minimum_delay_between_pages_ms")).toInt(-1) == 750;

    if (!safePolicy) {
        setError(error, QStringLiteral("Политика безопасности веб-обучения некорректна."));
        return {};
    }

    const QJsonArray sources = root.value(QStringLiteral("built_in_sources")).toArray();
    if (sources.size() != 8) {
        setError(error, QStringLiteral("Встроенный список должен содержать ровно 8 разрешённых источников."));
        return {};
    }
    QVector<WebSourceRule> rules;
    for (const auto& item : sources) {
        if (!item.isObject()) {
            continue;
        }

        const QJsonObject object = item.toObject();
        WebSourceRule rule;
        rule.id = object.value(QStringLiteral("id")).toString();
        rule.name = object.value(QStringLiteral("name")).toString();
        rule.host = object.value(QStringLiteral("host")).toString().toLower();
        const QJsonArray prefixes = object.value(QStringLiteral("allowed_path_prefixes")).toArray();
        const QJsonArray defaults = object.value(QStringLiteral("default_urls")).toArray();

        for (const auto& prefix : prefixes) {
            if (prefix.isString()) {
                const QString value = prefix.toString();
                if (value.startsWith(QLatin1Char('/')) &&
                    !value.contains(QStringLiteral(".."))) {
                    rule.allowedPathPrefixes.push_back(value);
                }
            }
        }
        for (const auto& url : defaults) {
            if (url.isString()) {
                rule.defaultUrls.push_back(url.toString());
            }
        }

        if (rule.id.isEmpty() || rule.name.isEmpty() || rule.host.isEmpty() ||
            rule.allowedPathPrefixes.isEmpty() || rule.defaultUrls.isEmpty()) {
            continue;
        }

        const QUrl hostCheck(QStringLiteral("https://") + rule.host + QLatin1Char('/'));
        if (!hostCheck.isValid() || hostCheck.host().toLower() != rule.host ||
            rule.host.contains(QLatin1Char('*'))) {
            continue;
        }

        bool defaultsValid = true;
        for (const QString& rawUrl : rule.defaultUrls) {
            if (!isAllowedWebUrl(QUrl(rawUrl, QUrl::StrictMode), rule)) {
                defaultsValid = false;
                break;
            }
        }
        if (defaultsValid) {
            rules.push_back(std::move(rule));
        }
    }

    if (rules.size() != 8) {
        setError(error, QStringLiteral("Один или несколько встроенных источников не прошли проверку безопасности."));
        return {};
    }
    return rules;
}

bool isAllowedWebUrl(
    const QUrl& input,
    const WebSourceRule& source,
    QString* reason) {

    const auto reject = [reason](const QString& message) {
        setError(reason, message);
        return false;
    };

    if (!input.isValid() || input.isRelative() || input.toString().size() > 4096) {
        return reject(QStringLiteral("Некорректный или слишком длинный адрес."));
    }
    if (input.scheme().compare(QStringLiteral("https"), Qt::CaseInsensitive) != 0) {
        return reject(QStringLiteral("Разрешён только HTTPS."));
    }
    if (input.host().compare(source.host, Qt::CaseInsensitive) != 0) {
        return reject(QStringLiteral("Домен отсутствует в выбранном встроенном списке."));
    }
    if (!input.userName().isEmpty() || !input.password().isEmpty() ||
        input.hasFragment() || input.hasQuery()) {
        return reject(QStringLiteral("Адрес с логином, паролем, фрагментом или query-параметрами запрещён."));
    }
    const int port = input.port(-1);
    if (port != -1 && port != 443) {
        return reject(QStringLiteral("Нестандартные порты запрещены."));
    }

    const QUrl normalized = input.adjusted(QUrl::NormalizePathSegments);
    const QString path = normalized.path(QUrl::FullyEncoded);
    const QRegularExpression dangerousPathEncoding(
        QStringLiteral("%(?:2e|2f|5c|25|00)"),
        QRegularExpression::CaseInsensitiveOption);
    if (dangerousPathEncoding.match(path).hasMatch()) {
        return reject(QStringLiteral("Запрещено кодирование разделителей или сегментов пути."));
    }

    for (const QString& prefix : source.allowedPathPrefixes) {
        if (pathMatchesPrefix(path, prefix)) {
            return true;
        }
    }
    return reject(QStringLiteral("Путь не входит в разрешённую область выбранного сайта."));
}

WebTrainingWorker::WebTrainingWorker(
    QStringList urls,
    QVector<WebSourceRule> allowedSources,
    QObject* parent)
    : QThread(parent),
      urls_(std::move(urls)),
      allowedSources_(std::move(allowedSources)) {}

void WebTrainingWorker::requestStop() {
    stopRequested_.store(true);
}

void WebTrainingWorker::run() {
    try {
        if (urls_.isEmpty() || urls_.size() > kMaximumPagesPerJob) {
            emit collectionFailed(
                QStringLiteral("За один запуск можно обработать от 1 до 10 страниц."));
            return;
        }

        QNetworkAccessManager manager;
        QString corpus;
        QStringList citations;

        for (int index = 0; index < urls_.size(); ++index) {
            if (stopRequested_.load()) {
                emit collectionFailed(QStringLiteral("Сбор страниц остановлен."));
                return;
            }

            const QUrl url(urls_[index], QUrl::StrictMode);
            const WebSourceRule* source = findSourceForUrl(url, allowedSources_);
            if (!source) {
                emit collectionFailed(
                    QStringLiteral("Заблокирован адрес вне встроенного списка: %1")
                        .arg(urls_[index]));
                return;
            }

            QString pageText;
            QString error;
            if (!fetchOnePage(manager, url, *source, pageText, error)) {
                emit collectionFailed(error);
                return;
            }
            if (stopRequested_.load()) {
                emit collectionFailed(QStringLiteral("Сбор страниц остановлен."));
                return;
            }

            if (corpus.size() + pageText.size() > kMaximumCorpusCharacters) {
                const qsizetype remaining = kMaximumCorpusCharacters - corpus.size();
                if (remaining > 0) {
                    pageText.truncate(remaining);
                } else {
                    emit collectionFailed(
                        QStringLiteral("Достигнут общий лимит текста в 1 000 000 символов."));
                    return;
                }
            }

            const QString citation = QStringLiteral("[%1] %2")
                .arg(source->name, url.toString());
            citations.push_back(citation);
            corpus += QStringLiteral("\n\n===== %1 =====\nURL: %2\n\n%3\n")
                .arg(source->name, url.toString(), pageText);

            emit collectionProgress(index + 1, urls_.size(), url.toString());

            if (corpus.size() >= kMaximumCorpusCharacters) {
                break;
            }
            if (index + 1 < urls_.size()) {
                QThread::msleep(750);
            }
        }

        if (stopRequested_.load()) {
            emit collectionFailed(QStringLiteral("Сбор страниц остановлен."));
            return;
        }

        if (corpus.size() < 500) {
            emit collectionFailed(
                QStringLiteral("Слишком мало текста для запуска обучения."));
            return;
        }

        emit collectionFinished(corpus, citations);
    } catch (const std::exception& exception) {
        emit collectionFailed(QStringLiteral("Ошибка веб-сборщика: %1")
            .arg(QString::fromUtf8(exception.what())));
    } catch (...) {
        emit collectionFailed(QStringLiteral("Неизвестная ошибка веб-сборщика."));
    }
}

} // namespace bro
