#include "bro/model.hpp"

#include <torch/cuda.h>

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QStandardPaths>
#include <QTemporaryDir>

#include <atomic>
#include <cmath>
#include <iostream>

int main(int argc, char* argv[]) {
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("BRO_AI"));

    const QString reportDirectory =
        QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    QDir().mkpath(reportDirectory);
    const QString reportPath =
        QDir(reportDirectory).filePath(QStringLiteral("gpu_training_test.txt"));
    QString report;

    const auto record = [&](const QString& line) {
        report += line + QLatin1Char('\n');
        std::cout << line.toStdString() << std::endl;
        QFile file(reportPath);
        if (file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            file.write(report.toUtf8());
        }
    };

    record(QStringLiteral("BRO AI 0.12.3 RC — real GPU training smoke test"));
    record(QStringLiteral("Report: %1").arg(reportPath));
    record(QStringLiteral("GPU compatibility probe: %1").arg(bro::cudaDeviceDiagnostic()));

    if (!torch::cuda::is_available()) {
        record(QStringLiteral(
            "SKIP: LibTorch reports no CUDA device. No CPU training was attempted."));
        return 77;
    }

    try {
        QTemporaryDir temporary;
        if (!temporary.isValid()) {
            record(QStringLiteral("FAIL: could not create a temporary checkpoint directory."));
            return 1;
        }

        QString corpus;
        for (int index = 0; index < 80; ++index) {
            corpus += QStringLiteral(
                "BRO AI GPU test. Привет, видеокарта! "
                "The quick brown fox learns a tiny transformer. "
                "Матрицы, градиенты, AdamW и обучение на GPU.\n");
        }

        auto config = bro::trainingConfigForPreset(0, 1);
        config.blockSize = 64;
        config.embedding = 128;
        config.layers = 2;
        config.heads = 4;
        config.batchSize = 2;
        config.useGpu = true;
        config.trainUntilMaxErrors = false;

        const QString checkpoint =
            QDir(temporary.path()).filePath(QStringLiteral("gpu_smoke_checkpoint.pt"));
        std::atomic_bool stopRequested{false};
        int progressUpdates = 0;

        record(QStringLiteral("Starting actual trainModel() on the CUDA device: 3 steps."));
        const auto result = bro::trainModel(
            corpus,
            checkpoint.toStdString(),
            3,
            config,
            [&progressUpdates](int, int, double, double, int64_t, int64_t) {
                ++progressUpdates;
            },
            stopRequested);

        if (!result.usedGpu || result.completedSteps != 3 ||
            !std::isfinite(result.smoothedLoss) || !QFile::exists(checkpoint)) {
            record(QStringLiteral(
                "FAIL: training did not confirm GPU use, complete 3 steps and save a checkpoint."));
            return 2;
        }

        record(QStringLiteral(
            "PASS: trainModel() completed %1 optimizer steps with usedGpu=true; loss=%2; progress callbacks=%3.")
            .arg(result.completedSteps)
            .arg(result.smoothedLoss, 0, 'g', 8)
            .arg(progressUpdates));

        const auto restored = bro::loadModel(checkpoint.toStdString());
        const QString generated = bro::generateText(
            *restored, QStringLiteral("Привет"), 8, 0.8, 20);
        if (generated.isEmpty()) {
            record(QStringLiteral("FAIL: GPU checkpoint could not be loaded for CPU generation."));
            return 3;
        }

        record(QStringLiteral(
            "PASS: checkpoint saved by the GPU training path loaded successfully; generation returned %1 characters.")
            .arg(generated.size()));
        record(QStringLiteral("RESULT: GPU TRAINING INTEGRATION TEST PASSED."));
        return 0;
    } catch (const std::exception& exception) {
        record(QStringLiteral("FAIL: %1").arg(QString::fromUtf8(exception.what())));
        record(QStringLiteral("RESULT: GPU TRAINING INTEGRATION TEST FAILED."));
        return 1;
    } catch (...) {
        record(QStringLiteral("FAIL: unknown exception."));
        record(QStringLiteral("RESULT: GPU TRAINING INTEGRATION TEST FAILED."));
        return 1;
    }
}
