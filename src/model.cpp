#include "bro/model.hpp"

#include <torch/nn/functional/loss.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/optim.h>
#include <torch/serialize.h>
#include <torch/cuda.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include <QVector>

namespace bro {
namespace {

using torch::indexing::Slice;
constexpr double kLearningRate = 2.0e-4;

std::vector<int64_t> toCodepoints(const QString& text) {
    const QVector<uint> utf32 = text.toUcs4();
    std::vector<int64_t> result;
    result.reserve(static_cast<size_t>(utf32.size()));
    for (const uint codepoint : utf32) {
        result.push_back(static_cast<int64_t>(codepoint));
    }
    return result;
}

QString fromCodepoints(const std::vector<int64_t>& codepoints) {
    QString result;
    for (const int64_t value : codepoints) {
        const char32_t codepoint = static_cast<char32_t>(value);
        result += QString::fromUcs4(&codepoint, 1);
    }
    return result;
}

torch::TensorOptions cpuLongOptions() {
    return torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
}

std::pair<torch::Tensor, torch::Tensor> makeBatch(
    const torch::Tensor& source,
    const std::vector<int64_t>& starts,
    int64_t blockSize,
    const torch::Device& device) {

    const int64_t batchSize = static_cast<int64_t>(starts.size());
    const auto contiguousSource = source.contiguous();
    const auto sourceData = contiguousSource.accessor<int64_t, 1>();
    std::vector<int64_t> xValues(static_cast<size_t>(batchSize * blockSize));
    std::vector<int64_t> yValues(static_cast<size_t>(batchSize * blockSize));

    for (int64_t row = 0; row < batchSize; ++row) {
        const int64_t start = starts[static_cast<size_t>(row)];
        for (int64_t column = 0; column < blockSize; ++column) {
            xValues[static_cast<size_t>(row * blockSize + column)] =
                sourceData[start + column];
            yValues[static_cast<size_t>(row * blockSize + column)] =
                sourceData[start + column + 1];
        }
    }

    auto x = torch::tensor(xValues, cpuLongOptions()).view({batchSize, blockSize});
    auto y = torch::tensor(yValues, cpuLongOptions()).view({batchSize, blockSize});
    if (device.is_cuda()) {
        x = x.to(device);
        y = y.to(device);
    }
    return {x, y};
}

std::vector<int64_t> randomStarts(
    int64_t batchSize,
    int64_t maximumStart,
    std::mt19937_64& random) {

    std::uniform_int_distribution<int64_t> distribution(0, maximumStart);
    std::vector<int64_t> starts(static_cast<size_t>(batchSize));
    for (auto& start : starts) {
        start = distribution(random);
    }
    return starts;
}

double scheduledLearningRate(int step, int totalSteps, double baseRate) {
    const int warmupSteps = std::min(50, std::max(5, totalSteps / 20));
    if (step < warmupSteps) {
        return baseRate * static_cast<double>(step + 1) /
               static_cast<double>(warmupSteps);
    }

    const double progress = std::clamp(
        static_cast<double>(step - warmupSteps) /
            static_cast<double>(std::max(1, totalSteps - warmupSteps)),
        0.0, 1.0);
    const double minimumRate = baseRate * 0.1;
    return minimumRate + 0.5 * (baseRate - minimumRate) *
           (1.0 + std::cos(std::acos(-1.0) * progress));
}

struct EvaluationResult {
    double loss = std::numeric_limits<double>::quiet_NaN();
    int64_t errors = 0;
    int64_t tokens = 0;
};

EvaluationResult evaluateModel(
    BROAI& model,
    const torch::Tensor& validationData,
    const std::vector<int64_t>& starts,
    int64_t blockSize,
    int64_t batchSize,
    const torch::Device& device) {

    if (starts.empty()) {
        return {};
    }

    model->eval();
    torch::NoGradGuard noGrad;
    double weightedLoss = 0.0;
    int64_t tokenCount = 0;
    int64_t errorCount = 0;

    const size_t batchLimit = static_cast<size_t>(std::max<int64_t>(1, batchSize));
    for (size_t offset = 0; offset < starts.size(); offset += batchLimit) {
        const size_t end = std::min(starts.size(), offset + batchLimit);
        std::vector<int64_t> batchStarts(
            starts.begin() + static_cast<std::ptrdiff_t>(offset),
            starts.begin() + static_cast<std::ptrdiff_t>(end));

        auto [x, y] = makeBatch(validationData, batchStarts, blockSize, device);
        const auto logits = model->forward(x);
        const auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, model->vocabularySize}),
            y.reshape({-1}));

        const int64_t currentTokens = y.numel();
        weightedLoss += loss.item<double>() * static_cast<double>(currentTokens);
        errorCount += logits.argmax(-1).ne(y).sum().item<int64_t>();
        tokenCount += currentTokens;
    }

    return EvaluationResult{
        tokenCount > 0
            ? weightedLoss / static_cast<double>(tokenCount)
            : std::numeric_limits<double>::quiet_NaN(),
        errorCount,
        tokenCount
    };
}

void saveCheckpoint(
    const std::string& path,
    BROAI& model,
    const std::vector<int64_t>& vocabulary,
    int steps,
    double trainingLoss,
    double validationLoss,
    const TrainingConfig& config) {

    const std::filesystem::path destination(path);
    if (!destination.parent_path().empty()) {
        std::filesystem::create_directories(destination.parent_path());
    }

    const std::string temporaryPath = path + ".tmp";
    torch::serialize::OutputArchive archive;
    model->save(archive);

    const auto vocabularyTensor = torch::tensor(vocabulary, cpuLongOptions());
    const auto configTensor = torch::tensor(
        std::vector<int64_t>{config.blockSize, config.embedding, config.layers, config.heads, config.batchSize, config.cpuThreads, config.profileId},
        cpuLongOptions());
    const auto statsTensor = torch::tensor(
        std::vector<double>{
            static_cast<double>(steps), trainingLoss, validationLoss
        },
        torch::TensorOptions().dtype(torch::kDouble).device(torch::kCPU));

    archive.write("vocabulary", vocabularyTensor);
    archive.write("config", configTensor);
    archive.write("stats", statsTensor);
    archive.save_to(temporaryPath);

    const std::filesystem::path backupPath = path + ".bak";
    std::error_code fileError;
    std::filesystem::remove(backupPath, fileError);
    fileError.clear();

    const bool hadPreviousCheckpoint = std::filesystem::exists(destination);
    if (hadPreviousCheckpoint) {
        std::filesystem::rename(destination, backupPath, fileError);
        if (fileError) {
            std::filesystem::remove(temporaryPath);
            throw std::runtime_error(
                "Не удалось безопасно сохранить предыдущий чекпоинт: " +
                fileError.message());
        }
    }

    std::filesystem::rename(temporaryPath, destination, fileError);
    if (fileError) {
        if (hadPreviousCheckpoint) {
            std::error_code restoreError;
            std::filesystem::rename(backupPath, destination, restoreError);
        }
        std::filesystem::remove(temporaryPath);
        throw std::runtime_error(
            "Не удалось установить новый чекпоинт: " + fileError.message());
    }

    if (hadPreviousCheckpoint) {
        std::filesystem::remove(backupPath, fileError);
    }
}

} // namespace

CausalSelfAttentionImpl::CausalSelfAttentionImpl(
    int64_t embedding, int64_t heads, int64_t blockSize)
    : heads_(heads), headDimension_(embedding / heads) {

    if (embedding % heads != 0) {
        throw std::invalid_argument("Размер embedding должен делиться на число голов.");
    }

    qkv = register_module("qkv", torch::nn::Linear(embedding, 3 * embedding));
    projection = register_module("proj", torch::nn::Linear(embedding, embedding));
    attentionDropout = register_module("attn_dropout", torch::nn::Dropout(0.1));
    residualDropout = register_module("resid_dropout", torch::nn::Dropout(0.1));

    causalMask = register_buffer(
        "mask",
        torch::tril(torch::ones({blockSize, blockSize}))
            .view({1, 1, blockSize, blockSize}));
}

torch::Tensor CausalSelfAttentionImpl::forward(const torch::Tensor& input) {
    const int64_t batch = input.size(0);
    const int64_t time = input.size(1);
    const int64_t channels = input.size(2);

    const auto qkvParts = qkv->forward(input).chunk(3, -1);
    const auto query = qkvParts[0]
        .view({batch, time, heads_, headDimension_}).transpose(1, 2);
    const auto key = qkvParts[1]
        .view({batch, time, heads_, headDimension_}).transpose(1, 2);
    const auto value = qkvParts[2]
        .view({batch, time, heads_, headDimension_}).transpose(1, 2);

    auto scores = torch::matmul(query, key.transpose(-2, -1)) /
                  std::sqrt(static_cast<double>(headDimension_));
    const auto mask = causalMask.index(
        {Slice(), Slice(), Slice(0, time), Slice(0, time)});
    scores = scores.masked_fill(
        mask.eq(0), -std::numeric_limits<float>::infinity());

    const auto weights = attentionDropout->forward(torch::softmax(scores, -1));
    auto output = torch::matmul(weights, value);
    output = output.transpose(1, 2).contiguous().view({batch, time, channels});
    return residualDropout->forward(projection->forward(output));
}

TransformerBlockImpl::TransformerBlockImpl(
    int64_t embedding, int64_t heads, int64_t blockSize) {

    norm1 = register_module(
        "ln1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({embedding})));
    attention = register_module(
        "attn", CausalSelfAttention(embedding, heads, blockSize));
    norm2 = register_module(
        "ln2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({embedding})));

    feedForward = register_module(
        "ff",
        torch::nn::Sequential(
            torch::nn::Linear(embedding, 4 * embedding),
            torch::nn::GELU(),
            torch::nn::Linear(4 * embedding, embedding),
            torch::nn::Dropout(0.1)));
}

torch::Tensor TransformerBlockImpl::forward(const torch::Tensor& input) {
    auto output = input + attention->forward(norm1->forward(input));
    return output + feedForward->forward(norm2->forward(output));
}

BROAIImpl::BROAIImpl(
    int64_t vocabularySize,
    int64_t blockSize,
    int64_t embedding,
    int64_t layers,
    int64_t heads)
    : vocabularySize(vocabularySize), blockSize(blockSize) {

    tokenEmbedding = register_module(
        "token_embedding", torch::nn::Embedding(vocabularySize, embedding));
    positionEmbedding = register_module(
        "position_embedding", torch::nn::Embedding(blockSize, embedding));

    blocks = register_module("blocks", torch::nn::Sequential());
    for (int64_t index = 0; index < layers; ++index) {
        blocks->push_back(TransformerBlock(embedding, heads, blockSize));
    }

    finalNorm = register_module(
        "ln_f", torch::nn::LayerNorm(torch::nn::LayerNormOptions({embedding})));
    languageHead = register_module(
        "lm_head",
        torch::nn::Linear(
            torch::nn::LinearOptions(embedding, vocabularySize).bias(false)));

    initializeWeights();
}

torch::Tensor BROAIImpl::forward(const torch::Tensor& tokenIds) {
    const int64_t time = tokenIds.size(1);
    if (time > blockSize) {
        throw std::invalid_argument("Входной текст длиннее допустимого контекста.");
    }

    const auto positions = torch::arange(
        time, torch::TensorOptions().dtype(torch::kLong).device(tokenIds.device()));
    auto output = tokenEmbedding->forward(tokenIds) +
                  positionEmbedding->forward(positions).unsqueeze(0);
    output = blocks->forward(output);
    return languageHead->forward(finalNorm->forward(output));
}

void BROAIImpl::initializeWeights() {
    for (const auto& module : modules(false)) {
        if (auto* linear = dynamic_cast<torch::nn::LinearImpl*>(module.get())) {
            torch::nn::init::normal_(linear->weight, 0.0, 0.02);
            if (linear->bias.defined()) {
                torch::nn::init::zeros_(linear->bias);
            }
        } else if (auto* embedding =
                       dynamic_cast<torch::nn::EmbeddingImpl*>(module.get())) {
            torch::nn::init::normal_(embedding->weight, 0.0, 0.02);
        }
    }
}

NativeModel::NativeModel(BROAI model, std::vector<int64_t> modelVocabulary)
    : network(std::move(model)), vocabulary(std::move(modelVocabulary)) {

    for (size_t index = 0; index < vocabulary.size(); ++index) {
        tokenToId[vocabulary[index]] = static_cast<int64_t>(index);
    }
    network->eval();
}

TrainingResult trainModel(
    const QString& text,
    const std::string& checkpointPath,
    int steps,
    const TrainingConfig& config,
    const ProgressCallback& progress,
    const std::atomic_bool& stopRequested) {

    configureCpuThreads(config.cpuThreads);
    if (steps < 1) {
        throw std::invalid_argument("Количество шагов должно быть положительным.");
    }
    if (config.blockSize < 64 || config.blockSize > 1024 ||
        config.embedding < 128 || config.embedding > 512 ||
        config.layers < 2 || config.layers > 12 ||
        config.heads < 2 || config.heads > 16 ||
        config.embedding % config.heads != 0 ||
        config.batchSize < 1 || config.batchSize > 16 ||
        config.validationPatience < 1 || config.validationPatience > 20 ||
        config.targetMaxValidationErrors < 0 ||
        config.targetMaxValidationErrors > 1000000000) {
        throw std::invalid_argument("Недопустимая конфигурация мощности или порога обучения.");
    }

    const auto sourceCodepoints = toCodepoints(text);
    std::set<int64_t> uniqueCodepoints(
        sourceCodepoints.begin(), sourceCodepoints.end());
    if (uniqueCodepoints.size() < 2) {
        throw std::invalid_argument(
            "В TXT слишком мало разных символов. Добавь больше текста.");
    }
    if (sourceCodepoints.size() < static_cast<size_t>(config.blockSize + 20)) {
        throw std::invalid_argument(
            "Мало текста: нужно хотя бы не менее контекста модели плюс 20 символов.");
    }

    std::vector<int64_t> vocabulary(uniqueCodepoints.begin(), uniqueCodepoints.end());
    std::unordered_map<int64_t, int64_t> tokenToId;
    for (size_t index = 0; index < vocabulary.size(); ++index) {
        tokenToId[vocabulary[index]] = static_cast<int64_t>(index);
    }

    std::vector<int64_t> tokenIds;
    tokenIds.reserve(sourceCodepoints.size());
    for (const int64_t codepoint : sourceCodepoints) {
        tokenIds.push_back(tokenToId.at(codepoint));
    }

    const size_t split = tokenIds.size() >= static_cast<size_t>(config.blockSize * 5)
        ? static_cast<size_t>(tokenIds.size() * 0.9)
        : tokenIds.size();

    std::vector<int64_t> trainingIds(tokenIds.begin(), tokenIds.begin() + split);
    std::vector<int64_t> validationIds;
    if (split < tokenIds.size()) {
        validationIds.assign(tokenIds.begin() + split, tokenIds.end());
    }

    if (trainingIds.size() <= static_cast<size_t>(config.blockSize + 1)) {
        throw std::invalid_argument("Недостаточно текста для обучающей выборки.");
    }

    const auto trainingData = torch::tensor(trainingIds, cpuLongOptions());
    const auto validationData = validationIds.empty()
        ? torch::Tensor()
        : torch::tensor(validationIds, cpuLongOptions());

    const bool cudaAvailable = torch::cuda::is_available();
    if (config.useGpu && !cudaAvailable) {
        throw std::runtime_error(
            "GPU was explicitly requested, but LibTorch cannot see a CUDA device. "
            "CPU fallback is disabled so the app cannot report GPU training while running on CPU.");
    }
    const bool usedGpu = config.useGpu;
    const torch::Device device = usedGpu
        ? torch::Device(torch::kCUDA)
        : torch::Device(torch::kCPU);

    auto model = BROAI(
        static_cast<int64_t>(vocabulary.size()),
        config.blockSize,
        config.embedding,
        config.layers,
        config.heads);
    model->to(device);
    if (usedGpu) {
        for (const auto& parameter : model->parameters()) {
            if (!parameter.is_cuda()) {
                throw std::runtime_error(
                    "GPU was requested, but a model parameter remained on the CPU after model.to(cuda).");
            }
        }
    }

    torch::optim::AdamW optimizer(
        model->parameters(),
        torch::optim::AdamWOptions(kLearningRate)
            .betas(std::make_tuple(0.9, 0.95))
            .weight_decay(0.01));

    std::mt19937_64 random(std::random_device{}());
    std::vector<int64_t> validationStarts;
    if (validationData.defined() &&
        validationData.size(0) > config.blockSize + 1) {
        const int64_t maximumStart = validationData.size(0) - config.blockSize - 1;
        const int64_t sampleCount = std::min<int64_t>(128, maximumStart + 1);
        validationStarts.reserve(static_cast<size_t>(sampleCount));
        for (int64_t index = 0; index < sampleCount; ++index) {
            validationStarts.push_back(
                sampleCount == 1
                    ? 0
                    : index * maximumStart / (sampleCount - 1));
        }
    }

    if (config.trainUntilMaxErrors && validationStarts.empty()) {
        throw std::invalid_argument(
            "Для режима ограничения ошибок нужен достаточно длинный TXT, "
            "чтобы отделить проверочную выборку. Добавь больше текста или отключи этот режим.");
    }

    double smoothedLoss = std::numeric_limits<double>::quiet_NaN();
    double validationLoss = std::numeric_limits<double>::quiet_NaN();
    int completed = 0;
    int consecutiveTargetChecks = 0;
    bool targetReached = false;
    int64_t validationErrors = 0;
    int64_t validationTokens = 0;

    model->train();
    while ((config.trainUntilMaxErrors || completed < steps) &&
           !stopRequested.load()) {
        const int64_t maximumStart =
            trainingData.size(0) - config.blockSize - 1;
        const auto starts = randomStarts(config.batchSize, maximumStart, random);
        auto [x, y] = makeBatch(trainingData, starts, config.blockSize, device);

        const double currentRate =
            scheduledLearningRate(
                completed,
                config.trainUntilMaxErrors ? std::numeric_limits<int>::max() : steps,
                kLearningRate);
        for (auto& group : optimizer.param_groups()) {
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(currentRate);
        }

        optimizer.zero_grad();
        const auto logits = model->forward(x);
        if (usedGpu && (!x.is_cuda() || !y.is_cuda() || !logits.is_cuda())) {
            throw std::runtime_error(
                "GPU was requested, but training inputs or forward output are not CUDA tensors.");
        }
        const auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, model->vocabularySize}),
            y.reshape({-1}));
        if (usedGpu && !loss.is_cuda()) {
            throw std::runtime_error(
                "GPU was requested, but the training loss was computed on the CPU.");
        }

        if (!torch::isfinite(loss).item<bool>()) {
            throw std::runtime_error(
                "Loss стал NaN или бесконечным. Проверь текст и настройки обучения.");
        }

        loss.backward();
        if (usedGpu) {
            bool checkedCudaGradient = false;
            for (const auto& parameter : model->parameters()) {
                const auto gradient = parameter.grad();
                if (gradient.defined()) {
                    if (!gradient.is_cuda()) {
                        throw std::runtime_error(
                            "GPU was requested, but a training gradient was produced on the CPU.");
                    }
                    if (!torch::isfinite(gradient).all().item<bool>()) {
                        throw std::runtime_error(
                            "GPU training produced a NaN or infinite gradient.");
                    }
                    checkedCudaGradient = true;
                    break;
                }
            }
            if (!checkedCudaGradient) {
                throw std::runtime_error(
                    "GPU training did not produce any parameter gradients.");
            }
        }
        torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
        optimizer.step();

        ++completed;
        const double currentLoss = loss.item<double>();
        smoothedLoss = std::isnan(smoothedLoss)
            ? currentLoss
            : 0.9 * smoothedLoss + 0.1 * currentLoss;

        if (!validationStarts.empty() &&
            (completed % 100 == 0 || (!config.trainUntilMaxErrors && completed == steps))) {
            const auto evaluation = evaluateModel(
                model, validationData, validationStarts,
                config.blockSize, config.batchSize, device);
            validationLoss = evaluation.loss;
            validationErrors = evaluation.errors;
            validationTokens = evaluation.tokens;
            model->train();

            if (config.trainUntilMaxErrors) {
                if (validationTokens > 0 &&
                    validationErrors <= config.targetMaxValidationErrors) {
                    ++consecutiveTargetChecks;
                } else {
                    consecutiveTargetChecks = 0;
                }
                targetReached = consecutiveTargetChecks >=
                    std::max(1, config.validationPatience);
            }
        }

        const int progressTotal = config.trainUntilMaxErrors ? 0 : steps;
        if (progress && (completed % 5 == 0 || completed == 1 || completed == steps)) {
            progress(completed, progressTotal, smoothedLoss, validationLoss,
                     validationErrors, validationTokens);
        }
        if (targetReached) {
            break;
        }
    }

    if (!validationStarts.empty()) {
        const auto finalEvaluation = evaluateModel(
            model, validationData, validationStarts,
            config.blockSize, config.batchSize, device);
        validationLoss = finalEvaluation.loss;
        validationErrors = finalEvaluation.errors;
        validationTokens = finalEvaluation.tokens;
    }

    // Keep checkpoints portable: store weights on CPU regardless of the training device.
    model->to(torch::kCPU);
    saveCheckpoint(
        checkpointPath, model, vocabulary, completed,
        smoothedLoss, validationLoss, config);

    return TrainingResult{
        completed, smoothedLoss, validationLoss,
        validationErrors, validationTokens, targetReached, usedGpu
    };
}

std::shared_ptr<NativeModel> loadModel(const std::string& checkpointPath) {
    torch::serialize::InputArchive archive;
    archive.load_from(checkpointPath, torch::Device(torch::kCPU));

    torch::Tensor config;
    torch::Tensor vocabularyTensor;
    archive.read("config", config);
    archive.read("vocabulary", vocabularyTensor);

    config = config.to(torch::kCPU).to(torch::kLong).contiguous();
    vocabularyTensor = vocabularyTensor.to(torch::kCPU).to(torch::kLong).contiguous();

    const auto configValues = config.accessor<int64_t, 1>();
    const int64_t vocabularySize = vocabularyTensor.numel();
    const auto vocabularyValues = vocabularyTensor.accessor<int64_t, 1>();

    std::vector<int64_t> vocabulary(
        vocabularyValues.data(), vocabularyValues.data() + vocabularySize);

    auto model = BROAI(
        vocabularySize,
        configValues[0],
        configValues[1],
        configValues[2],
        configValues[3]);

    model->load(archive);
    model->eval();
    return std::make_shared<NativeModel>(model, std::move(vocabulary));
}

QString generateText(
    NativeModel& nativeModel,
    const QString& prompt,
    int maxNewTokens,
    double temperature,
    int topK) {

    if (!nativeModel.network || nativeModel.vocabulary.empty()) {
        throw std::invalid_argument("Модель BRO AI не загружена.");
    }
    if (maxNewTokens < 1 || maxNewTokens > 4096) {
        throw std::invalid_argument("Длина генерации должна быть от 1 до 4096 токенов.");
    }

    std::vector<int64_t> sequence;
    const auto promptCodepoints = toCodepoints(prompt.isEmpty() ? QStringLiteral("Привет!") : prompt);
    sequence.reserve(promptCodepoints.size() + static_cast<size_t>(maxNewTokens));
    for (const int64_t codepoint : promptCodepoints) {
        const auto found = nativeModel.tokenToId.find(codepoint);
        if (found != nativeModel.tokenToId.end()) {
            sequence.push_back(found->second);
        }
    }
    if (sequence.empty()) {
        sequence.push_back(0);
    }

    std::vector<int64_t> generated;
    generated.reserve(static_cast<size_t>(maxNewTokens));
    nativeModel.network->eval();
    torch::NoGradGuard noGrad;

    const double safeTemperature = std::max(temperature, 1.0e-4);
    for (int index = 0; index < maxNewTokens; ++index) {
        const size_t contextStart = sequence.size() > static_cast<size_t>(nativeModel.network->blockSize)
            ? sequence.size() - static_cast<size_t>(nativeModel.network->blockSize)
            : 0;
        const std::vector<int64_t> context(
            sequence.begin() + static_cast<std::ptrdiff_t>(contextStart),
            sequence.end());

        const auto input = torch::tensor(context, cpuLongOptions())
            .view({1, static_cast<int64_t>(context.size())});
        auto logits = nativeModel.network->forward(input);
        logits = logits.select(1, logits.size(1) - 1).squeeze(0) / safeTemperature;

        if (topK > 0) {
            const int64_t count = std::min<int64_t>(topK, logits.size(0));
            const auto topValues = std::get<0>(torch::topk(logits, count));
            const auto threshold = topValues.select(0, count - 1);
            logits = logits.masked_fill(
                logits < threshold, -std::numeric_limits<float>::infinity());
        }

        const auto probabilities = torch::softmax(logits, -1);
        const int64_t nextToken =
            torch::multinomial(probabilities, 1).item<int64_t>();
        sequence.push_back(nextToken);
        generated.push_back(
            nativeModel.vocabulary[static_cast<size_t>(nextToken)]);
    }

    return fromCodepoints(generated);
}

int cpuThreadCount() {
    const unsigned int detected = std::thread::hardware_concurrency();
    const int count = detected == 0 ? 4 : static_cast<int>(detected);
    at::set_num_threads(count);
    try {
        at::set_num_interop_threads(1);
    } catch (...) {
        // PyTorch parallel workers may already have been initialized.
    }
    return count;
}

int configureCpuThreads(int requestedThreads) {
    const unsigned int detected = std::thread::hardware_concurrency();
    const int maximum = detected == 0 ? 4 : static_cast<int>(detected);
    const int selected = std::clamp(requestedThreads, 1, maximum);
    at::set_num_threads(selected);
    try {
        at::set_num_interop_threads(1);
    } catch (...) {
        // PyTorch parallel workers may already have been initialized.
    }
    return selected;
}

QString cudaDeviceDiagnostic() {
    // Cache the result because the probe initializes the CUDA runtime and
    // exercises the same core operations used by training.
    static const QString diagnostic = []() {
        QString stage = QStringLiteral("инициализация CUDA и поиск устройства");
        try {
            if (!torch::cuda::is_available()) {
                return QStringLiteral(
                    "GPU не готова: LibTorch не обнаружил CUDA-устройство "
                    "(torch::cuda::is_available() вернул false). "
                    "Проверь, что BRO_AI.exe запущен через комплектный ZLUDA runtime, "
                    "а AMD HIP SDK установлен.");
            }

            const torch::Device device(torch::kCUDA, 0);
            stage = QStringLiteral("создание тестовой модели");
            auto probe = BROAI(32, 64, 128, 2, 4);
            auto cpuReference = BROAI(32, 64, 128, 2, 4);

            stage = QStringLiteral("копирование весов CPU-эталона без градиентов");
            {
                // Parameter tensors are leaf variables with requires_grad=true.
                // Synchronizing the CPU reference must not build an autograd graph
                // or perform an in-place write while gradient tracking is enabled.
                torch::NoGradGuard noGrad;
                auto cpuParameters = cpuReference->named_parameters();
                for (const auto& parameter : probe->named_parameters()) {
                    cpuParameters[parameter.key()].copy_(parameter.value());
                }
            }

            stage = QStringLiteral("перенос тестовой модели на GPU");
            probe->to(device);

            const auto cpuOptions = torch::TensorOptions()
                .dtype(torch::kLong)
                .device(torch::kCPU);
            const auto gpuOptions = torch::TensorOptions()
                .dtype(torch::kLong)
                .device(device);
            const auto cpuInput = torch::randint(32, {2, 64}, cpuOptions);
            const auto cpuTarget = torch::randint(32, {2, 64}, cpuOptions);

            stage = QStringLiteral("перенос тестовых данных на GPU");
            const auto gpuInput = cpuInput.to(device);
            const auto gpuTarget = cpuTarget.to(device);

            stage = QStringLiteral("прямой проход (forward) на GPU");
            probe->eval();
            cpuReference->eval();
            const auto cpuLogits = cpuReference->forward(cpuInput);
            const auto gpuLogits = probe->forward(gpuInput).to(torch::kCPU);
            if (!torch::isfinite(gpuLogits).all().item<bool>()) {
                return QStringLiteral(
                    "GPU не готова: прямой проход вернул NaN или бесконечность.");
            }

            // ZLUDA/AMD may differ slightly from the CPU floating-point path.
            // A 1e-2 tolerance avoids rejecting harmless rounding differences,
            // while still catching materially incorrect forward results.
            stage = QStringLiteral("сравнение результатов GPU и CPU");
            if (!torch::allclose(cpuLogits, gpuLogits, 1.0e-2, 1.0e-2)) {
                return QStringLiteral(
                    "GPU не готова: forward завершился, но результат GPU заметно "
                    "отличается от CPU даже с допуском 1%. "
                    "Нужно проверить точность вычислений ZLUDA/cuBLAS.");
            }

            stage = QStringLiteral("подготовка функции ошибки и AdamW");
            probe->train();
            torch::optim::AdamW optimizer(
                probe->parameters(),
                torch::optim::AdamWOptions(1.0e-4));
            optimizer.zero_grad();

            stage = QStringLiteral("вычисление loss на GPU");
            const auto logits = probe->forward(gpuInput);
            const auto loss = torch::nn::functional::cross_entropy(
                logits.reshape({-1, 32}), gpuTarget.reshape({-1}));
            if (!torch::isfinite(loss).item<bool>()) {
                return QStringLiteral(
                    "GPU не готова: функция ошибки вернула NaN или бесконечность.");
            }

            stage = QStringLiteral("обратное распространение ошибки (backward)");
            loss.backward();
            for (const auto& parameter : probe->parameters()) {
                const auto gradient = parameter.grad();
                if (!gradient.defined() ||
                    !torch::isfinite(gradient).all().item<bool>()) {
                    return QStringLiteral(
                        "GPU не готова: backward не создал корректные конечные градиенты.");
                }
            }

            stage = QStringLiteral("ограничение градиента");
            torch::nn::utils::clip_grad_norm_(probe->parameters(), 1.0);

            stage = QStringLiteral("обновление весов оптимизатором AdamW");
            optimizer.step();
            for (const auto& parameter : probe->parameters()) {
                if (!torch::isfinite(parameter).all().item<bool>()) {
                    return QStringLiteral(
                        "GPU не готова: AdamW создал NaN или бесконечность в весах.");
                }
            }

            return QStringLiteral(
                "GPU готова: CUDA, forward, backward, градиенты, clip и AdamW прошли проверку.");
        } catch (const std::exception& exception) {
            return QStringLiteral("GPU не готова. Сбой на этапе «%1». Ошибка LibTorch/ZLUDA: %2")
                .arg(stage, QString::fromUtf8(exception.what()));
        } catch (...) {
            return QStringLiteral(
                "GPU не готова. Сбой на этапе «%1»: неизвестная ошибка LibTorch/ZLUDA.")
                .arg(stage);
        }
    }();

    return diagnostic;
}

bool cudaDeviceAvailable() {
    return cudaDeviceDiagnostic().startsWith(QStringLiteral("GPU готова:"));
}

TrainingConfig trainingConfigForPreset(int profileId, int cpuThreads) {
    TrainingConfig config;
    config.profileId = std::clamp(profileId, 0, 3);
    config.cpuThreads = std::max(1, cpuThreads);

    switch (config.profileId) {
    case 0: // Economy
        config.blockSize = 192;
        config.embedding = 192;
        config.layers = 4;
        config.heads = 6;
        config.batchSize = 4;
        break;
    case 1: // Recommended for a 16 GB desktop
        config.blockSize = 256;
        config.embedding = 256;
        config.layers = 6;
        config.heads = 8;
        config.batchSize = 8;
        break;
    case 2: // Pro
        config.blockSize = 384;
        config.embedding = 320;
        config.layers = 8;
        config.heads = 8;
        config.batchSize = 8;
        break;
    case 3: // Extreme
        config.blockSize = 512;
        config.embedding = 384;
        config.layers = 10;
        config.heads = 8;
        config.batchSize = 8;
        break;
    }
    return config;
}

QString trainingPresetName(int profileId) {
    switch (profileId) {
    case 0: return QStringLiteral("Экономный");
    case 1: return QStringLiteral("Сбалансированный");
    case 2: return QStringLiteral("PRO");
    case 3: return QStringLiteral("Максимум");
    default: return QStringLiteral("Неизвестный профиль");
    }
}

int recommendedRamGb(int profileId) {
    switch (profileId) {
    case 0: return 8;
    case 1: return 16;
    case 2: return 16;
    case 3: return 32;
    default: return 16;
    }
}

} // namespace bro
