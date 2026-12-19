#include <torch/torch.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/serialize.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;
using torch::indexing::Slice;

namespace {

constexpr int64_t kBlockSize = 128;
constexpr int64_t kEmbedding = 128;
constexpr int64_t kLayers = 4;
constexpr int64_t kHeads = 4;
constexpr int64_t kBatchSize = 16;
constexpr double kLearningRate = 2.0e-4;

std::vector<int64_t> decode_utf8(const std::string& text) {
    std::vector<int64_t> output;
    output.reserve(text.size());

    for (size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i]);
        int64_t codepoint = 0;
        size_t count = 0;

        if (first < 0x80) {
            codepoint = first;
            count = 1;
        } else if ((first & 0xE0) == 0xC0 && i + 1 < text.size()) {
            codepoint = first & 0x1F;
            count = 2;
        } else if ((first & 0xF0) == 0xE0 && i + 2 < text.size()) {
            codepoint = first & 0x0F;
            count = 3;
        } else if ((first & 0xF8) == 0xF0 && i + 3 < text.size()) {
            codepoint = first & 0x07;
            count = 4;
        } else {
            output.push_back(0xFFFD);
            ++i;
            continue;
        }

        bool valid = true;
        for (size_t j = 1; j < count; ++j) {
            const auto next = static_cast<unsigned char>(text[i + j]);
            if ((next & 0xC0) != 0x80) {
                valid = false;
                break;
            }
            codepoint = (codepoint << 6) | (next & 0x3F);
        }

        const bool overlong =
            (count == 2 && codepoint < 0x80) ||
            (count == 3 && codepoint < 0x800) ||
            (count == 4 && codepoint < 0x10000);
        if (!valid || overlong || codepoint > 0x10FFFF ||
            (codepoint >= 0xD800 && codepoint <= 0xDFFF)) {
            output.push_back(0xFFFD);
            ++i;
            continue;
        }

        output.push_back(codepoint);
        i += count;
    }
    return output;
}

std::string encode_utf8(const std::vector<int64_t>& codepoints) {
    std::string output;
    for (const int64_t raw : codepoints) {
        const uint32_t cp = static_cast<uint32_t>(raw);
        if (cp <= 0x7F) {
            output.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            output.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            output.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            output.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            output.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            output.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            output.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return output;
}

struct CausalSelfAttentionImpl : torch::nn::Module {
    CausalSelfAttentionImpl(int64_t embedding, int64_t heads, int64_t block_size)
        : n_heads(heads), head_dim(embedding / heads) {
        if (embedding % heads != 0) {
            throw std::invalid_argument("Embedding size must be divisible by head count.");
        }

        qkv = register_module("qkv", torch::nn::Linear(embedding, 3 * embedding));
        projection = register_module("proj", torch::nn::Linear(embedding, embedding));
        attention_dropout = register_module("attn_dropout", torch::nn::Dropout(0.1));
        residual_dropout = register_module("resid_dropout", torch::nn::Dropout(0.1));

        auto causal_mask = torch::tril(torch::ones({block_size, block_size}));
        mask = register_buffer("mask", causal_mask.view({1, 1, block_size, block_size}));
    }

    torch::Tensor forward(const torch::Tensor& input) {
        const auto batch = input.size(0);
        const auto time = input.size(1);
        const auto channels = input.size(2);

        auto pieces = qkv->forward(input).chunk(3, -1);
        auto query = pieces[0].view({batch, time, n_heads, head_dim}).transpose(1, 2);
        auto key = pieces[1].view({batch, time, n_heads, head_dim}).transpose(1, 2);
        auto value = pieces[2].view({batch, time, n_heads, head_dim}).transpose(1, 2);

        auto scores = torch::matmul(query, key.transpose(-2, -1)) /
                      std::sqrt(static_cast<double>(head_dim));
        auto causal = mask.index({Slice(), Slice(), Slice(0, time), Slice(0, time)});
        scores = scores.masked_fill(causal.eq(0), -std::numeric_limits<float>::infinity());

        auto weights = attention_dropout->forward(torch::softmax(scores, -1));
        auto result = torch::matmul(weights, value);
        result = result.transpose(1, 2).contiguous().view({batch, time, channels});
        return residual_dropout->forward(projection->forward(result));
    }

    int64_t n_heads;
    int64_t head_dim;
    torch::nn::Linear qkv{nullptr}, projection{nullptr};
    torch::nn::Dropout attention_dropout{nullptr}, residual_dropout{nullptr};
    torch::Tensor mask;
};
TORCH_MODULE(CausalSelfAttention);

struct TransformerBlockImpl : torch::nn::Module {
    TransformerBlockImpl(int64_t embedding, int64_t heads, int64_t block_size) {
        norm1 = register_module("ln1", torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({embedding})));
        attention = register_module("attn",
            CausalSelfAttention(embedding, heads, block_size));
        norm2 = register_module("ln2", torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({embedding})));

        feed_forward = register_module("ff", torch::nn::Sequential(
            torch::nn::Linear(embedding, 4 * embedding),
            torch::nn::GELU(),
            torch::nn::Linear(4 * embedding, embedding),
            torch::nn::Dropout(0.1)
        ));
    }

    torch::Tensor forward(const torch::Tensor& input) {
        auto x = input + attention->forward(norm1->forward(input));
        return x + feed_forward->forward(norm2->forward(x));
    }

    torch::nn::LayerNorm norm1{nullptr}, norm2{nullptr};
    CausalSelfAttention attention{nullptr};
    torch::nn::Sequential feed_forward{nullptr};
};
TORCH_MODULE(TransformerBlock);

struct BROAIImpl : torch::nn::Module {
    explicit BROAIImpl(int64_t vocab_size,
                       int64_t block_size = kBlockSize,
                       int64_t embedding = kEmbedding,
                       int64_t layers = kLayers,
                       int64_t heads = kHeads)
        : vocab_size(vocab_size), block_size(block_size) {
        token_embedding = register_module("token_embedding",
            torch::nn::Embedding(vocab_size, embedding));
        position_embedding = register_module("position_embedding",
            torch::nn::Embedding(block_size, embedding));

        blocks = register_module("blocks", torch::nn::Sequential());
        for (int64_t i = 0; i < layers; ++i) {
            blocks->push_back(TransformerBlock(embedding, heads, block_size));
        }

        final_norm = register_module("ln_f", torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({embedding})));
        language_head = register_module("lm_head",
            torch::nn::Linear(torch::nn::LinearOptions(embedding, vocab_size).bias(false)));

        initialize_weights();
    }

    torch::Tensor forward(const torch::Tensor& token_ids) {
        const auto time = token_ids.size(1);
        if (time > block_size) {
            throw std::invalid_argument("Input context exceeds the configured block size.");
        }

        auto positions = torch::arange(
            time, torch::TensorOptions().dtype(torch::kLong).device(token_ids.device()));
        auto x = token_embedding->forward(token_ids) +
                 position_embedding->forward(positions).unsqueeze(0);
        x = blocks->forward(x);
        return language_head->forward(final_norm->forward(x));
    }

    void initialize_weights() {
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

    int64_t vocab_size;
    int64_t block_size;
    torch::nn::Embedding token_embedding{nullptr}, position_embedding{nullptr};
    torch::nn::Sequential blocks{nullptr};
    torch::nn::LayerNorm final_norm{nullptr};
    torch::nn::Linear language_head{nullptr};
};
TORCH_MODULE(BROAI);

struct NativeModel {
    BROAI network;
    std::vector<int64_t> vocabulary;
    std::unordered_map<int64_t, int64_t> token_to_id;

    NativeModel(BROAI model, std::vector<int64_t> vocab)
        : network(std::move(model)), vocabulary(std::move(vocab)) {
        for (size_t i = 0; i < vocabulary.size(); ++i) {
            token_to_id[vocabulary[i]] = static_cast<int64_t>(i);
        }
        network->eval();
    }
};

std::pair<torch::Tensor, torch::Tensor> make_batch(
    const torch::Tensor& source,
    const std::vector<int64_t>& starts,
    int64_t block_size) {

    const int64_t batch_size = static_cast<int64_t>(starts.size());
    auto accessor = source.accessor<int64_t, 1>();
    std::vector<int64_t> x_values(static_cast<size_t>(batch_size * block_size));
    std::vector<int64_t> y_values(static_cast<size_t>(batch_size * block_size));

    for (int64_t row = 0; row < batch_size; ++row) {
        const int64_t start = starts[static_cast<size_t>(row)];
        for (int64_t column = 0; column < block_size; ++column) {
            x_values[static_cast<size_t>(row * block_size + column)] = accessor[start + column];
            y_values[static_cast<size_t>(row * block_size + column)] = accessor[start + column + 1];
        }
    }

    auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    auto x = torch::from_blob(x_values.data(), {batch_size, block_size}, options).clone();
    auto y = torch::from_blob(y_values.data(), {batch_size, block_size}, options).clone();
    return {x, y};
}

std::vector<int64_t> random_starts(
    int64_t count, int64_t max_start, std::mt19937_64& random) {
    std::uniform_int_distribution<int64_t> distribution(0, max_start);
    std::vector<int64_t> starts(static_cast<size_t>(count));
    for (auto& start : starts) {
        start = distribution(random);
    }
    return starts;
}

double evaluate_model(
    BROAI& model,
    const torch::Tensor& validation_data,
    const std::vector<int64_t>& fixed_starts,
    int64_t block_size) {

    if (fixed_starts.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    model->eval();
    torch::NoGradGuard no_grad;
    double weighted_loss = 0.0;
    int64_t token_count = 0;

    constexpr size_t batch_limit = 16;
    for (size_t offset = 0; offset < fixed_starts.size(); offset += batch_limit) {
        const size_t end = std::min(fixed_starts.size(), offset + batch_limit);
        std::vector<int64_t> batch_starts(
            fixed_starts.begin() + static_cast<std::ptrdiff_t>(offset),
            fixed_starts.begin() + static_cast<std::ptrdiff_t>(end));
        auto batch = make_batch(validation_data, batch_starts, block_size);
        auto logits = model->forward(batch.first);
        auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, model->vocab_size}),
            batch.second.reshape({-1}));
        const int64_t count = batch.second.numel();
        weighted_loss += loss.item<double>() * count;
        token_count += count;
    }

    return token_count ? weighted_loss / token_count
                       : std::numeric_limits<double>::quiet_NaN();
}

double scheduled_learning_rate(int64_t step, int64_t total_steps, double base_lr) {
    const int64_t warmup = std::min<int64_t>(50, std::max<int64_t>(5, total_steps / 20));
    if (step < warmup) {
        return base_lr * static_cast<double>(step + 1) / static_cast<double>(warmup);
    }

    const double progress = std::clamp(
        static_cast<double>(step - warmup) /
            static_cast<double>(std::max<int64_t>(1, total_steps - warmup)),
        0.0, 1.0);
    const double min_lr = base_lr * 0.1;
    return min_lr + 0.5 * (base_lr - min_lr) *
        (1.0 + std::cos(std::acos(-1.0) * progress));
}

void save_checkpoint(
    const std::string& path,
    BROAI& model,
    const std::vector<int64_t>& vocabulary,
    int64_t block_size,
    int64_t steps,
    double loss,
    double validation_loss) {

    const std::filesystem::path destination(path);
    if (!destination.parent_path().empty()) {
        std::filesystem::create_directories(destination.parent_path());
    }
    const std::string temporary = path + ".tmp";

    auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    auto vocab_tensor = torch::tensor(vocabulary, options);
    auto config_tensor = torch::tensor(
        std::vector<int64_t>{block_size, kEmbedding, kLayers, kHeads}, options);
    auto stats_tensor = torch::tensor(
        std::vector<double>{static_cast<double>(steps), loss, validation_loss},
        torch::TensorOptions().dtype(torch::kDouble).device(torch::kCPU));

    torch::serialize::OutputArchive archive;
    model->save(archive);
    archive.write("vocabulary", vocab_tensor);
    archive.write("config", config_tensor);
    archive.write("stats", stats_tensor);
    archive.save_to(temporary);

    if (std::filesystem::exists(destination)) {
        std::filesystem::remove(destination);
    }
    std::filesystem::rename(temporary, destination);
}

bool should_stop(py::function& stop_callback) {
    py::gil_scoped_acquire acquire;
    return stop_callback().cast<bool>();
}

void report_progress(
    py::function& callback,
    int64_t step,
    int64_t total,
    double smoothed_loss,
    double validation_loss) {
    py::gil_scoped_acquire acquire;
    callback(step, total, smoothed_loss, validation_loss);
}

py::tuple train_model(
    const std::string& text,
    const std::string& save_path,
    int64_t steps,
    py::function progress_callback,
    py::function stop_callback) {

    auto encoded = decode_utf8(text);
    std::sort(encoded.begin(), encoded.end());
    encoded.erase(std::unique(encoded.begin(), encoded.end()), encoded.end());
    // Rebuild the input sequence after creating a sorted Unicode vocabulary.
    const auto full_text = decode_utf8(text);
    if (encoded.size() < 2) {
        throw std::invalid_argument("В TXT слишком мало разных символов. Добавь больше текста.");
    }
    if (full_text.size() < static_cast<size_t>(kBlockSize + 20)) {
        throw std::invalid_argument("Мало текста: нужно хотя бы примерно 148 символов.");
    }

    std::unordered_map<int64_t, int64_t> stoi;
    for (size_t i = 0; i < encoded.size(); ++i) {
        stoi[encoded[i]] = static_cast<int64_t>(i);
    }

    std::vector<int64_t> token_ids;
    token_ids.reserve(full_text.size());
    for (const auto codepoint : full_text) {
        token_ids.push_back(stoi.at(codepoint));
    }

    if (steps < 1) {
        throw std::invalid_argument("Количество шагов должно быть положительным.");
    }

    const size_t split = token_ids.size() >= static_cast<size_t>(kBlockSize * 5)
        ? static_cast<size_t>(token_ids.size() * 0.9)
        : token_ids.size();
    if (split <= static_cast<size_t>(kBlockSize + 1)) {
        throw std::invalid_argument("Слишком мало текста для обучения.");
    }

    std::vector<int64_t> train_ids(token_ids.begin(), token_ids.begin() + split);
    std::vector<int64_t> validation_ids;
    if (split < token_ids.size()) {
        validation_ids.assign(token_ids.begin() + split, token_ids.end());
    }

    auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    auto train_data = torch::tensor(train_ids, options);
    auto validation_data = validation_ids.empty()
        ? torch::Tensor()
        : torch::tensor(validation_ids, options);

    auto model = BROAI(static_cast<int64_t>(encoded.size()));
    model->to(torch::kCPU);

    torch::optim::AdamW optimizer(
        model->parameters(),
        torch::optim::AdamWOptions(kLearningRate)
            .betas(std::make_tuple(0.9, 0.95))
            .weight_decay(0.01));

    std::mt19937_64 random(std::random_device{}());
    std::vector<int64_t> validation_starts;
    if (validation_data.defined() && validation_data.size(0) > kBlockSize + 1) {
        const auto max_start = validation_data.size(0) - kBlockSize - 1;
        validation_starts = random_starts(
            std::min<int64_t>(128, max_start + 1), max_start, random);
    }

    double smoothed_loss = std::numeric_limits<double>::quiet_NaN();
    double validation_loss = std::numeric_limits<double>::quiet_NaN();
    int64_t completed = 0;

    {
        py::gil_scoped_release release;
        model->train();

        while (completed < steps) {
            if (should_stop(stop_callback)) {
                break;
            }

            const auto max_start = train_data.size(0) - kBlockSize - 1;
            auto starts = random_starts(kBatchSize, max_start, random);
            auto batch = make_batch(train_data, starts, kBlockSize);

            const double lr = scheduled_learning_rate(completed, steps, kLearningRate);
            for (auto& group : optimizer.param_groups()) {
                static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
            }

            optimizer.zero_grad();
            auto logits = model->forward(batch.first);
            auto loss = torch::nn::functional::cross_entropy(
                logits.reshape({-1, model->vocab_size}),
                batch.second.reshape({-1}));

            if (!torch::isfinite(loss).item<bool>()) {
                throw std::runtime_error(
                    "Loss стал NaN или бесконечным. Проверь TXT-файл и скорость обучения.");
            }

            loss.backward();
            torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
            optimizer.step();

            ++completed;
            const double batch_loss = loss.item<double>();
            smoothed_loss = std::isnan(smoothed_loss)
                ? batch_loss
                : 0.9 * smoothed_loss + 0.1 * batch_loss;

            if (!validation_starts.empty() &&
                (completed % 100 == 0 || completed == steps)) {
                validation_loss = evaluate_model(
                    model, validation_data, validation_starts, kBlockSize);
                model->train();
            }

            if (completed % 5 == 0 || completed == 1 || completed == steps) {
                report_progress(
                    progress_callback, completed, steps,
                    smoothed_loss, validation_loss);
            }
        }
    }

    if (!validation_starts.empty()) {
        validation_loss = evaluate_model(
            model, validation_data, validation_starts, kBlockSize);
    }

    save_checkpoint(
        save_path, model, encoded, kBlockSize, completed,
        smoothed_loss, validation_loss);

    return py::make_tuple(completed, smoothed_loss);
}

std::shared_ptr<NativeModel> load_model(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path, torch::Device(torch::kCPU));

    torch::Tensor config_tensor;
    torch::Tensor vocab_tensor;
    archive.read("config", config_tensor);
    archive.read("vocabulary", vocab_tensor);

    config_tensor = config_tensor.to(torch::kCPU).to(torch::kLong).contiguous();
    vocab_tensor = vocab_tensor.to(torch::kCPU).to(torch::kLong).contiguous();
    const auto* config = config_tensor.data_ptr<int64_t>();
    const auto* vocab_data = vocab_tensor.data_ptr<int64_t>();

    const int64_t vocab_size = vocab_tensor.numel();
    std::vector<int64_t> vocabulary(vocab_data, vocab_data + vocab_size);

    auto model = BROAI(vocab_size, config[0], config[1], config[2], config[3]);
    model->load(archive);
    model->eval();

    return std::make_shared<NativeModel>(model, std::move(vocabulary));
}

std::string generate(
    const std::shared_ptr<NativeModel>& model,
    const std::string& prompt,
    int64_t max_new_tokens,
    double temperature,
    int64_t top_k) {

    if (!model || model->vocabulary.empty()) {
        throw std::invalid_argument("Модель не загружена.");
    }
    if (max_new_tokens < 1 || max_new_tokens > 4096) {
        throw std::invalid_argument("Длина генерации должна быть от 1 до 4096 токенов.");
    }

    const auto prompt_codepoints = decode_utf8(prompt);
    std::vector<int64_t> sequence;
    sequence.reserve(prompt_codepoints.size() + static_cast<size_t>(max_new_tokens));

    for (const auto cp : prompt_codepoints) {
        const auto found = model->token_to_id.find(cp);
        if (found != model->token_to_id.end()) {
            sequence.push_back(found->second);
        }
    }
    if (sequence.empty()) {
        sequence.push_back(0);
    }

    std::vector<int64_t> generated;
    generated.reserve(static_cast<size_t>(max_new_tokens));
    model->network->eval();
    torch::NoGradGuard no_grad;

    const double safe_temperature = std::max(temperature, 1.0e-4);
    for (int64_t step = 0; step < max_new_tokens; ++step) {
        const size_t context_start = sequence.size() > kBlockSize
            ? sequence.size() - static_cast<size_t>(kBlockSize)
            : 0;
        std::vector<int64_t> context(
            sequence.begin() + static_cast<std::ptrdiff_t>(context_start),
            sequence.end());
        auto input = torch::tensor(
            context, torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU)
        ).view({1, static_cast<int64_t>(context.size())});

        auto logits = model->network->forward(input);
        logits = logits.select(1, logits.size(1) - 1).squeeze(0) / safe_temperature;

        if (top_k > 0) {
            const auto count = std::min<int64_t>(top_k, logits.size(0));
            auto top_values = std::get<0>(torch::topk(logits, count));
            const auto threshold = top_values.select(0, count - 1);
            logits = logits.masked_fill(
                logits < threshold, -std::numeric_limits<float>::infinity());
        }

        auto probabilities = torch::softmax(logits, -1);
        const int64_t next_id = torch::multinomial(probabilities, 1).item<int64_t>();
        sequence.push_back(next_id);
        generated.push_back(model->vocabulary[static_cast<size_t>(next_id)]);
    }

    return encode_utf8(generated);
}

} // namespace

PYBIND11_MODULE(_bro_native, module) {
    unsigned int cores = std::thread::hardware_concurrency();
    int threads = cores ? static_cast<int>(cores) : 4;
    if (const char* configured = std::getenv("BRO_AI_CPU_THREADS")) {
        try {
            threads = std::max(1, std::stoi(configured));
        } catch (...) {
            // Keep the automatically detected thread count.
        }
    }

    at::set_num_threads(threads);
    try {
        at::set_num_interop_threads(1);
    } catch (...) {
        // PyTorch may already have initialized inter-op workers.
    }

    py::class_<NativeModel, std::shared_ptr<NativeModel>>(module, "NativeModel");
    module.def("engine_info", [threads]() {
        return std::string("C++ / LibTorch CPU · ") + std::to_string(threads) + " потоков";
    });
    module.def("train_model", &train_model,
        py::arg("text"),
        py::arg("save_path"),
        py::arg("steps"),
        py::arg("progress_callback"),
        py::arg("stop_callback"));
    module.def("load_model", &load_model, py::arg("path"));
    module.def("generate", &generate,
        py::arg("model"),
        py::arg("prompt"),
        py::arg("max_new_tokens") = 220,
        py::arg("temperature") = 0.8,
        py::arg("top_k") = 40);
}
