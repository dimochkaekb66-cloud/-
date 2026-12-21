#pragma once

#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <QString>

namespace bro {

// Balanced next-step architecture for a Ryzen 7 5700X (8C/16T) and 16 GB RAM.
constexpr int64_t kBlockSize = 256;
constexpr int64_t kEmbedding = 256;
constexpr int64_t kLayers = 6;
constexpr int64_t kHeads = 8;
constexpr int64_t kBatchSize = 8;

struct CausalSelfAttentionImpl final : torch::nn::Module {
    CausalSelfAttentionImpl(int64_t embedding, int64_t heads, int64_t blockSize);
    torch::Tensor forward(const torch::Tensor& input);

    int64_t heads_;
    int64_t headDimension_;
    torch::nn::Linear qkv{nullptr};
    torch::nn::Linear projection{nullptr};
    torch::nn::Dropout attentionDropout{nullptr};
    torch::nn::Dropout residualDropout{nullptr};
    torch::Tensor causalMask;
};
TORCH_MODULE(CausalSelfAttention);

struct TransformerBlockImpl final : torch::nn::Module {
    TransformerBlockImpl(int64_t embedding, int64_t heads, int64_t blockSize);
    torch::Tensor forward(const torch::Tensor& input);

    torch::nn::LayerNorm norm1{nullptr};
    CausalSelfAttention attention{nullptr};
    torch::nn::LayerNorm norm2{nullptr};
    torch::nn::Sequential feedForward{nullptr};
};
TORCH_MODULE(TransformerBlock);

struct BROAIImpl final : torch::nn::Module {
    explicit BROAIImpl(
        int64_t vocabularySize,
        int64_t blockSize = kBlockSize,
        int64_t embedding = kEmbedding,
        int64_t layers = kLayers,
        int64_t heads = kHeads);

    torch::Tensor forward(const torch::Tensor& tokenIds);
    void initializeWeights();

    int64_t vocabularySize;
    int64_t blockSize;
    torch::nn::Embedding tokenEmbedding{nullptr};
    torch::nn::Embedding positionEmbedding{nullptr};
    torch::nn::Sequential blocks{nullptr};
    torch::nn::LayerNorm finalNorm{nullptr};
    torch::nn::Linear languageHead{nullptr};
};
TORCH_MODULE(BROAI);

class NativeModel final {
public:
    NativeModel(BROAI network, std::vector<int64_t> vocabulary);

    BROAI network;
    std::vector<int64_t> vocabulary;
    std::unordered_map<int64_t, int64_t> tokenToId;
};

struct TrainingConfig {
    int64_t blockSize = kBlockSize;
    int64_t embedding = kEmbedding;
    int64_t layers = kLayers;
    int64_t heads = kHeads;
    int64_t batchSize = kBatchSize;
    int cpuThreads = 12;
    int profileId = 1;
    bool useGpu = false;
    bool trainUntilMaxErrors = false;
    int64_t targetMaxValidationErrors = 1;
    int validationPatience = 3;
};

TrainingConfig trainingConfigForPreset(int profileId, int cpuThreads);
QString trainingPresetName(int profileId);
int recommendedRamGb(int profileId);

struct TrainingResult {
    int completedSteps = 0;
    double smoothedLoss = 0.0;
    double validationLoss = 0.0;
    int64_t validationErrors = 0;
    int64_t validationTokens = 0;
    bool targetReached = false;
    bool usedGpu = false;
};

using ProgressCallback =
    std::function<void(int, int, double, double, int64_t, int64_t)>;

TrainingResult trainModel(
    const QString& text,
    const std::string& checkpointPath,
    int steps,
    const TrainingConfig& config,
    const ProgressCallback& progress,
    const std::atomic_bool& stopRequested);

std::shared_ptr<NativeModel> loadModel(const std::string& checkpointPath);

QString generateText(
    NativeModel& model,
    const QString& prompt,
    int maxNewTokens = 220,
    double temperature = 0.8,
    int topK = 40);

int cpuThreadCount();
int configureCpuThreads(int requestedThreads);
bool cudaDeviceAvailable();
QString cudaDeviceDiagnostic();

} // namespace bro
