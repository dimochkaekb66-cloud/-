#include "bro/model.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <torch/cuda.h>

#include <atomic>
#include <cmath>
#include <iostream>

int main(int argc, char* argv[]) {
    QCoreApplication app(argc, argv);

    QTemporaryDir temporary;
    if (!temporary.isValid()) {
        std::cerr << "Could not create temporary directory\n";
        return 1;
    }

    QString text;
    for (int index = 0; index < 70; ++index) {
        text += QStringLiteral("Привет, мир! BRO AI учится на собственном тексте.\n");
    }

    const QString checkpoint =
        QDir(temporary.path()).filePath(QStringLiteral("native_test.pt"));

    std::atomic_bool stopRequested{false};
    int progressUpdates = 0;

    auto config = bro::trainingConfigForPreset(0, bro::cpuThreadCount());
    config.useGpu = false;
    const auto result = bro::trainModel(
        text,
        checkpoint.toStdString(),
        8,
        config,
        [&progressUpdates](int, int, double, double, int64_t, int64_t) {
            ++progressUpdates;
        },
        stopRequested);

    if (result.completedSteps != 8 || progressUpdates == 0 ||
        !QFile::exists(checkpoint) || !std::isfinite(result.smoothedLoss)) {
        std::cerr << "Training or checkpoint smoke test failed\n";
        return 2;
    }

    if (!torch::cuda::is_available()) {
        auto forcedGpuConfig = bro::trainingConfigForPreset(0, 1);
        forcedGpuConfig.blockSize = 64;
        forcedGpuConfig.embedding = 128;
        forcedGpuConfig.layers = 2;
        forcedGpuConfig.heads = 4;
        forcedGpuConfig.batchSize = 1;
        forcedGpuConfig.useGpu = true;
        const QString forcedGpuCheckpoint =
            QDir(temporary.path()).filePath(QStringLiteral("must_not_fall_back.pt"));
        bool rejectedCpuFallback = false;
        try {
            (void)bro::trainModel(
                text, forcedGpuCheckpoint.toStdString(), 1, forcedGpuConfig,
                [](int, int, double, double, int64_t, int64_t) {},
                stopRequested);
        } catch (const std::exception& exception) {
            rejectedCpuFallback =
                std::string(exception.what()).find("CPU fallback") != std::string::npos;
        }
        if (!rejectedCpuFallback || QFile::exists(forcedGpuCheckpoint)) {
            std::cerr << "Explicit GPU request unexpectedly fell back to CPU\n";
            return 7;
        }
        std::cout << "Explicit GPU request correctly refused CPU fallback\n";
    }

    auto targetConfig = bro::trainingConfigForPreset(0, 4);
    targetConfig.blockSize = 64;
    targetConfig.embedding = 128;
    targetConfig.layers = 2;
    targetConfig.heads = 4;
    targetConfig.batchSize = 4;
    targetConfig.useGpu = false;
    targetConfig.trainUntilMaxErrors = true;
    targetConfig.targetMaxValidationErrors = 1000000;
    targetConfig.validationPatience = 3;

    const QString targetCheckpoint =
        QDir(temporary.path()).filePath(QStringLiteral("target_test.pt"));
    const auto targetResult = bro::trainModel(
        text,
        targetCheckpoint.toStdString(),
        8,
        targetConfig,
        [](int, int, double, double, int64_t, int64_t) {},
        stopRequested);

    if (!targetResult.targetReached || targetResult.completedSteps != 300 ||
        targetResult.usedGpu || !std::isfinite(targetResult.validationLoss) ||
        targetResult.validationTokens <= 0 ||
        targetResult.validationErrors > targetConfig.targetMaxValidationErrors) {
        std::cerr << "Train-until-validation-errors smoke test failed\n";
        return 6;
    }

    const auto model = bro::loadModel(checkpoint.toStdString());
    const QString answer = bro::generateText(
        *model, QStringLiteral("Привет"), 12, 0.8, 20);

    const auto economy = bro::trainingConfigForPreset(0, 4);
    const auto pro = bro::trainingConfigForPreset(2, 8);
    const auto maximum = bro::trainingConfigForPreset(3, 16);
    if (economy.layers != 4 || pro.layers != 8 || maximum.layers != 10 ||
        maximum.blockSize <= pro.blockSize || bro::recommendedRamGb(3) != 32) {
        std::cerr << "Training profile configuration test failed\n";
        return 4;
    }

    if (model->network->blockSize != config.blockSize) {
        std::cerr << "Dynamic architecture was not restored from checkpoint\n";
        return 5;
    }

    if (answer.isEmpty()) {
        std::cerr << "Native generation returned an empty string\n";
        return 3;
    }

    std::cout << "Native C++ LibTorch smoke test passed\n";
    std::cout << "Steps: " << result.completedSteps
              << ", loss: " << result.smoothedLoss << '\n';
    std::cout << "Target-error stop test: " << targetResult.completedSteps
              << " steps, " << targetResult.validationErrors << '/'
              << targetResult.validationTokens << " validation errors\n";
    return 0;
}
