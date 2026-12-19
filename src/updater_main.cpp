#include <QApplication>
#include <QCommandLineParser>
#include <QCryptographicHash>
#include <QDesktopServices>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QStringList>
#include <QVector>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProgressDialog>
#include <QProcess>
#include <QSaveFile>
#include <QTimer>
#include <QUrl>

#include <algorithm>
#include <memory>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

constexpr qint64 kMaxManifestBytes = 4 * 1024 * 1024;
constexpr qint64 kMaxUpdateFileBytes = 300 * 1024 * 1024;
constexpr int kNetworkTimeoutMs = 60000;

struct StagedChange {
    QString relativePath;
    QString stagedPath;
    QString destinationPath;
    QString backupPath;
    bool hadOriginal = false;
};

void showError(const QString& message) {
    QMessageBox::critical(
        nullptr, QStringLiteral("Обновление BRO AI"), message);
}

bool waitForParent(quint32 processId) {
#ifdef Q_OS_WIN
    if (processId == 0) {
        return true;
    }
    HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, processId);
    if (!process) {
        // The parent may already have exited before the updater started.
        return true;
    }
    const DWORD result = WaitForSingleObject(process, 120000);
    CloseHandle(process);
    return result == WAIT_OBJECT_0;
#else
    Q_UNUSED(processId);
    return true;
#endif
}

QByteArray requestBytes(
    QNetworkAccessManager& network,
    const QUrl& url,
    qint64 maximumBytes,
    QString* error) {

    if (!url.isValid() ||
        url.scheme().compare(QStringLiteral("https"), Qt::CaseInsensitive) != 0) {
        if (error) *error = QStringLiteral("Сервер обновлений должен использовать HTTPS.");
        return {};
    }

    QNetworkRequest request(url);
    request.setHeader(
        QNetworkRequest::UserAgentHeader,
        QStringLiteral("BRO-AI-Updater/0.10.0"));
    request.setRawHeader("Accept", "application/vnd.github+json, application/json, application/octet-stream");
    request.setAttribute(
        QNetworkRequest::RedirectPolicyAttribute,
        QNetworkRequest::NoLessSafeRedirectPolicy);
    request.setTransferTimeout(kNetworkTimeoutMs);

    QNetworkReply* reply = network.get(request);
    QByteArray bytes;
    bool tooLarge = false;
    bool timedOut = false;

    QEventLoop loop;
    QTimer timeout;
    timeout.setSingleShot(true);

    QObject::connect(reply, &QIODevice::readyRead, &loop, [&]() {
        const QByteArray chunk = reply->readAll();
        if (bytes.size() + chunk.size() > maximumBytes) {
            tooLarge = true;
            reply->abort();
            return;
        }
        bytes.append(chunk);
    });
    QObject::connect(reply, &QNetworkReply::finished, &loop, &QEventLoop::quit);
    QObject::connect(&timeout, &QTimer::timeout, &loop, [&]() {
        timedOut = true;
        reply->abort();
        loop.quit();
    });

    timeout.start(kNetworkTimeoutMs);
    loop.exec();
    timeout.stop();

    const QByteArray finalChunk = reply->readAll();
    if (bytes.size() + finalChunk.size() > maximumBytes) {
        tooLarge = true;
    } else {
        bytes.append(finalChunk);
    }

    const int statusCode =
        reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    const auto networkError = reply->error();
    const QString networkErrorText = reply->errorString();
    const QString finalHost = reply->url().host().toLower();
    reply->deleteLater();

    if (timedOut) {
        if (error) *error = QStringLiteral("Превышено время ожидания сервера обновлений.");
        return {};
    }
    if (tooLarge) {
        if (error) *error = QStringLiteral("Файл обновления превысил допустимый размер.");
        return {};
    }
    if (networkError != QNetworkReply::NoError || statusCode != 200) {
        if (error) {
            *error = QStringLiteral("Ошибка загрузки (HTTP %1): %2")
                .arg(statusCode).arg(networkErrorText);
        }
        return {};
    }

    if (finalHost != QStringLiteral("api.github.com") &&
        finalHost != QStringLiteral("github.com") &&
        finalHost != QStringLiteral("release-assets.githubusercontent.com") &&
        finalHost != QStringLiteral("objects.githubusercontent.com")) {
        if (error) *error = QStringLiteral("Сервер перенаправил загрузку на неожиданный домен.");
        return {};
    }

    return bytes;
}

bool downloadToFile(
    QNetworkAccessManager& network,
    const QUrl& url,
    const QString& destination,
    qint64 maximumBytes,
    QProgressDialog& progress,
    const QString& displayName,
    QString* error) {

    if (!url.isValid() ||
        url.scheme().compare(QStringLiteral("https"), Qt::CaseInsensitive) != 0) {
        if (error) *error = QStringLiteral("Недопустимый HTTPS-адрес файла обновления.");
        return false;
    }

    QDir().mkpath(QFileInfo(destination).absolutePath());
    QSaveFile output(destination);
    if (!output.open(QIODevice::WriteOnly)) {
        if (error) *error = QStringLiteral("Не удаётся создать временный файл: %1").arg(destination);
        return false;
    }

    QNetworkRequest request(url);
    request.setHeader(
        QNetworkRequest::UserAgentHeader,
        QStringLiteral("BRO-AI-Updater/0.10.0"));
    request.setAttribute(
        QNetworkRequest::RedirectPolicyAttribute,
        QNetworkRequest::NoLessSafeRedirectPolicy);
    request.setTransferTimeout(kNetworkTimeoutMs);

    QNetworkReply* reply = network.get(request);
    qint64 bytesWritten = 0;
    bool tooLarge = false;
    bool writeFailed = false;
    bool timedOut = false;

    QEventLoop loop;
    QTimer timeout;
    timeout.setSingleShot(true);

    QObject::connect(reply, &QIODevice::readyRead, &loop, [&]() {
        const QByteArray chunk = reply->readAll();
        if (bytesWritten + chunk.size() > maximumBytes) {
            tooLarge = true;
            reply->abort();
            return;
        }
        if (output.write(chunk) != chunk.size()) {
            writeFailed = true;
            reply->abort();
            return;
        }
        bytesWritten += chunk.size();
    });
    QObject::connect(reply, &QNetworkReply::downloadProgress, &loop,
                     [&](qint64 received, qint64 total) {
        Q_UNUSED(received);
        Q_UNUSED(total);
        progress.setLabelText(
            QStringLiteral("Загружаю изменённый файл:\n%1").arg(displayName));
    });
    QObject::connect(reply, &QNetworkReply::finished, &loop, &QEventLoop::quit);
    QObject::connect(&timeout, &QTimer::timeout, &loop, [&]() {
        timedOut = true;
        reply->abort();
        loop.quit();
    });
    QObject::connect(&progress, &QProgressDialog::canceled, reply, &QNetworkReply::abort);

    timeout.start(kNetworkTimeoutMs);
    loop.exec();
    timeout.stop();

    const QByteArray finalChunk = reply->readAll();
    if (!tooLarge && !writeFailed &&
        bytesWritten + finalChunk.size() <= maximumBytes) {
        if (output.write(finalChunk) == finalChunk.size()) {
            bytesWritten += finalChunk.size();
        } else {
            writeFailed = true;
        }
    } else if (bytesWritten + finalChunk.size() > maximumBytes) {
        tooLarge = true;
    }

    const int statusCode =
        reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    const auto networkError = reply->error();
    const QString networkErrorText = reply->errorString();
    const QString finalHost = reply->url().host().toLower();
    reply->deleteLater();

    if (progress.wasCanceled()) {
        if (error) *error = QStringLiteral("Обновление отменено.");
        return false;
    }
    if (timedOut || tooLarge || writeFailed ||
        networkError != QNetworkReply::NoError || statusCode != 200) {
        if (error) {
            *error = tooLarge
                ? QStringLiteral("Файл обновления слишком большой.")
                : writeFailed
                    ? QStringLiteral("Ошибка записи временного файла.")
                    : timedOut
                        ? QStringLiteral("Истекло время ожидания загрузки.")
                        : QStringLiteral("Ошибка загрузки (HTTP %1): %2")
                              .arg(statusCode).arg(networkErrorText);
        }
        return false;
    }
    if (finalHost != QStringLiteral("github.com") &&
        finalHost != QStringLiteral("release-assets.githubusercontent.com") &&
        finalHost != QStringLiteral("objects.githubusercontent.com")) {
        if (error) *error = QStringLiteral("Файл получен с неожиданного домена.");
        return false;
    }

    if (!output.commit()) {
        if (error) *error = QStringLiteral("Не удалось сохранить загруженный файл.");
        return false;
    }
    return true;
}

QByteArray sha256File(const QString& path, QString* error) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("Не удаётся прочитать файл: %1").arg(path);
        return {};
    }

    QCryptographicHash hash(QCryptographicHash::Sha256);
    while (!file.atEnd()) {
        hash.addData(file.read(1024 * 1024));
    }
    return hash.result().toHex();
}

bool safeRelativePath(const QString& path) {
    if (path.isEmpty() || path.startsWith(QLatin1Char('/')) ||
        path.startsWith(QLatin1Char('\\')) || path.contains(QLatin1Char(':')) ||
        path.contains(QLatin1Char('\\'))) {
        return false;
    }
    const QStringList parts = path.split(QLatin1Char('/'));
    for (const QString& part : parts) {
        if (part.isEmpty() || part == QStringLiteral(".") ||
            part == QStringLiteral("..")) {
            return false;
        }
    }
    return QDir::cleanPath(path) == path;
}

bool rollbackChanges(const QVector<StagedChange>& changes) {
    bool success = true;
    for (auto it = changes.crbegin(); it != changes.crend(); ++it) {
        QFile::remove(it->destinationPath);
        if (it->hadOriginal &&
            !QFile::rename(it->backupPath, it->destinationPath)) {
            success = false;
        }
    }
    return success;
}

bool applyChanges(
    const QVector<StagedChange>& changes,
    QString* error) {

    QVector<StagedChange> applied;
    for (const auto& change : changes) {
        QDir().mkpath(QFileInfo(change.destinationPath).absolutePath());

        StagedChange current = change;
        if (QFileInfo::exists(current.destinationPath)) {
            current.backupPath = current.destinationPath + QStringLiteral(".broai-backup");
            QFile::remove(current.backupPath);
            if (!QFile::rename(current.destinationPath, current.backupPath)) {
                if (error) *error = QStringLiteral("Не удалось сохранить резервную копию %1.")
                    .arg(current.relativePath);
                rollbackChanges(applied);
                return false;
            }
            current.hadOriginal = true;
        }

        if (!QFile::rename(current.stagedPath, current.destinationPath)) {
            if (current.hadOriginal) {
                QFile::rename(current.backupPath, current.destinationPath);
            }
            if (error) *error = QStringLiteral("Не удалось заменить файл %1. Проверь права папки.")
                .arg(current.relativePath);
            rollbackChanges(applied);
            return false;
        }
        applied.push_back(current);
    }

    // All changed files are in place. The old files are now safe to remove.
    for (const auto& change : applied) {
        if (change.hadOriginal) {
            QFile::remove(change.backupPath);
        }
    }
    return true;
}

int runUpdater(const QString& repo, const QString& installDir,
               const QString& installedVersion, quint32 parentPid) {

    if (!waitForParent(parentPid)) {
        showError(QStringLiteral("Не удалось дождаться закрытия BRO AI."));
        return 2;
    }

    const QString appPath = QDir(installDir).filePath(QStringLiteral("BRO_AI.exe"));
    if (!QFileInfo::exists(appPath)) {
        showError(QStringLiteral("Не найден BRO_AI.exe в папке установки."));
        return 3;
    }

    QNetworkAccessManager network;
    QString error;
    const QUrl releaseApi(
        QStringLiteral("https://api.github.com/repos/%1/releases/latest").arg(repo));
    const QByteArray releaseBytes = requestBytes(
        network, releaseApi, kMaxManifestBytes, &error);
    if (releaseBytes.isEmpty()) {
        showError(error);
        return 4;
    }

    QJsonParseError parseError;
    const QJsonDocument releaseDoc = QJsonDocument::fromJson(releaseBytes, &parseError);
    if (parseError.error != QJsonParseError::NoError || !releaseDoc.isObject()) {
        showError(QStringLiteral("GitHub вернул некорректный ответ о релизе."));
        return 5;
    }

    const QJsonObject release = releaseDoc.object();
    const QString releaseUrl = release.value(QStringLiteral("html_url")).toString();
    const QString targetVersion = release.value(QStringLiteral("tag_name")).toString().startsWith(QLatin1Char('v'))
        ? release.value(QStringLiteral("tag_name")).toString().mid(1)
        : release.value(QStringLiteral("tag_name")).toString();

    QJsonObject manifestAsset;
    const QJsonArray assets = release.value(QStringLiteral("assets")).toArray();
    for (const auto& assetValue : assets) {
        const QJsonObject asset = assetValue.toObject();
        if (asset.value(QStringLiteral("name")).toString() ==
            QStringLiteral("BRO_AI-update-manifest.json")) {
            manifestAsset = asset;
            break;
        }
    }

    if (manifestAsset.isEmpty()) {
        showError(QStringLiteral("В этом релизе ещё нет манифеста обновления. Открою страницу загрузки."));
        QDesktopServices::openUrl(QUrl(releaseUrl));
        return 6;
    }

    const QUrl manifestUrl(manifestAsset.value(QStringLiteral("browser_download_url")).toString());
    const QByteArray manifestBytes = requestBytes(
        network, manifestUrl, kMaxManifestBytes, &error);
    if (manifestBytes.isEmpty()) {
        showError(error);
        return 7;
    }

    parseError = {};
    const QJsonDocument manifestDoc = QJsonDocument::fromJson(manifestBytes, &parseError);
    if (parseError.error != QJsonParseError::NoError || !manifestDoc.isObject()) {
        showError(QStringLiteral("Манифест обновления повреждён."));
        return 8;
    }

    const QJsonObject manifest = manifestDoc.object();
    if (manifest.value(QStringLiteral("schema_version")).toInt() != 1 ||
        manifest.value(QStringLiteral("target_version")).toString() != targetVersion) {
        showError(QStringLiteral("Версия или формат манифеста не совпадают с релизом."));
        return 9;
    }

    if (!manifest.value(QStringLiteral("incremental_updates_available")).toBool(false) ||
        manifest.value(QStringLiteral("baseline_version")).toString() != installedVersion) {
        QMessageBox::information(
            nullptr,
            QStringLiteral("Требуется полная установка"),
            QStringLiteral("Для перехода с версии %1 на %2 пока нет подходящего компактного патча. "
                           "Открою страницу полной загрузки. Личные данные и веса модели хранятся отдельно.")
                .arg(installedVersion, targetVersion));
        QDesktopServices::openUrl(QUrl(releaseUrl));
        return 10;
    }

    const QJsonArray files = manifest.value(QStringLiteral("files")).toArray();
    if (files.isEmpty() || files.size() > 200) {
        showError(QStringLiteral("Список файлов обновления пуст или слишком большой."));
        return 11;
    }

    QHash<QString, QString> assetUrls;
    for (const auto& assetValue : assets) {
        const QJsonObject asset = assetValue.toObject();
        assetUrls.insert(
            asset.value(QStringLiteral("name")).toString(),
            asset.value(QStringLiteral("browser_download_url")).toString());
    }

    const QString stagingRoot =
        QDir(installDir).filePath(QStringLiteral(".broai-update-staging"));
    QDir(stagingRoot).removeRecursively();
    if (!QDir().mkpath(stagingRoot)) {
        showError(QStringLiteral("Не удалось создать временную папку рядом с BRO_AI.exe."));
        return 12;
    }

    struct PendingFile {
        QString path;
        QString assetName;
        QByteArray expectedHash;
        qint64 size = 0;
    };
    QVector<PendingFile> pending;

    for (const auto& fileValue : files) {
        if (!fileValue.isObject()) {
            continue;
        }
        const QJsonObject file = fileValue.toObject();
        PendingFile item;
        item.path = file.value(QStringLiteral("path")).toString();
        item.assetName = file.value(QStringLiteral("asset_name")).toString();
        item.expectedHash = file.value(QStringLiteral("sha256")).toString().toLatin1().toLower();
        item.size = file.value(QStringLiteral("size")).toVariant().toLongLong();

        if (!safeRelativePath(item.path) ||
            item.path == QStringLiteral("BRO_AI_Updater.exe") ||
            item.path == QStringLiteral("BRO_AI_Updater.buildinfo") ||
            item.expectedHash.size() != 64 ||
            item.size <= 0 || item.size > kMaxUpdateFileBytes) {
            QDir(stagingRoot).removeRecursively();
            showError(QStringLiteral("Манифест содержит небезопасный путь или размер файла."));
            return 13;
        }

        const QString destination = QDir(installDir).filePath(item.path);
        const QByteArray localHash = sha256File(destination, nullptr);
        if (QFileInfo::exists(destination) && localHash == item.expectedHash) {
            continue;
        }

        if (item.assetName.isEmpty() || !assetUrls.contains(item.assetName)) {
            QDir(stagingRoot).removeRecursively();
            showError(QStringLiteral("Для изменившегося файла %1 нет патча. Нужна полная установка.")
                .arg(item.path));
            QDesktopServices::openUrl(QUrl(releaseUrl));
            return 14;
        }

        pending.push_back(item);
    }

    if (pending.isEmpty()) {
        QDir(stagingRoot).removeRecursively();
        QMessageBox::information(
            nullptr, QStringLiteral("Обновление BRO AI"),
            QStringLiteral("Файлы программы уже соответствуют версии %1.").arg(targetVersion));
        return 0;
    }

    QProgressDialog progress(
        QStringLiteral("Подготавливаю компактное обновление…"),
        QStringLiteral("Отмена"),
        0,
        pending.size(),
        nullptr);
    progress.setWindowTitle(QStringLiteral("Обновление BRO AI"));
    progress.setWindowModality(Qt::ApplicationModal);
    progress.setMinimumDuration(0);
    progress.setValue(0);

    QVector<StagedChange> stagedChanges;
    for (int index = 0; index < pending.size(); ++index) {
        if (progress.wasCanceled()) {
            QDir(stagingRoot).removeRecursively();
            return 15;
        }

        const auto& item = pending[index];
        const QString stagedPath = QDir(stagingRoot).filePath(item.path);
        const QUrl assetUrl(assetUrls.value(item.assetName));
        if (!downloadToFile(network, assetUrl, stagedPath,
                            item.size + 1024, progress, item.path, &error)) {
            QDir(stagingRoot).removeRecursively();
            showError(error);
            return 16;
        }

        if (QFileInfo(stagedPath).size() != item.size) {
            QDir(stagingRoot).removeRecursively();
            showError(QStringLiteral("Размер файла %1 не совпал с манифестом.")
                .arg(item.path));
            return 17;
        }

        const QByteArray downloadedHash = sha256File(stagedPath, &error);
        if (downloadedHash != item.expectedHash) {
            QDir(stagingRoot).removeRecursively();
            showError(QStringLiteral("Контрольная сумма файла %1 не совпала. Обновление отменено.")
                .arg(item.path));
            return 17;
        }

        stagedChanges.push_back(StagedChange{
            item.path,
            stagedPath,
            QDir(installDir).filePath(item.path),
            {},
            false
        });
        progress.setValue(index + 1);
    }

    progress.setLabelText(QStringLiteral("Проверенные файлы готовы. Применяю обновление…"));
    progress.setRange(0, 0);
    if (!applyChanges(stagedChanges, &error)) {
        QDir(stagingRoot).removeRecursively();
        showError(error);
        return 18;
    }

    QDir(stagingRoot).removeRecursively();
    if (!QProcess::startDetached(appPath, {}, installDir)) {
        showError(QStringLiteral("Обновление установлено, но не удалось автоматически запустить BRO_AI.exe."));
        return 19;
    }

    QMessageBox::information(
        nullptr, QStringLiteral("BRO AI обновлена"),
        QStringLiteral("Установлена версия %1. Веса модели, чаты и база знаний сохранены.")
            .arg(targetVersion));
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("BRO AI Updater"));

    QCommandLineParser parser;
    parser.addOption({QStringLiteral("repo"), QStringLiteral("GitHub repository in owner/name form."), QStringLiteral("repo")});
    parser.addOption({QStringLiteral("install-dir"), QStringLiteral("Folder containing BRO_AI.exe."), QStringLiteral("path")});
    parser.addOption({QStringLiteral("installed-version"), QStringLiteral("Currently installed BRO AI version."), QStringLiteral("version")});
    parser.addOption({QStringLiteral("parent-pid"), QStringLiteral("Process ID of the running BRO_AI.exe."), QStringLiteral("pid")});
    parser.process(app);

    const QString repo = parser.value(QStringLiteral("repo"));
    const QString installDir = QDir::cleanPath(parser.value(QStringLiteral("install-dir")));
    const QString installedVersion = parser.value(QStringLiteral("installed-version"));
    const quint32 parentPid = parser.value(QStringLiteral("parent-pid")).toUInt();

    if (repo != QStringLiteral("dimochkaekb66-cloud/-") ||
        installDir.isEmpty() || installedVersion.isEmpty()) {
        showError(QStringLiteral("Неверные параметры обновлятора."));
        return 1;
    }

    return runUpdater(repo, installDir, installedVersion, parentPid);
}
