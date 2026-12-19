# BRO AI — Native C++ Edition

BRO AI is a small experimental character/codepoint-level decoder-only Transformer trained from randomly initialized weights.

## Native application

The desktop application is written in C++20. It uses Qt 6 Widgets for the interface and LibTorch C++ for all model computation.

- Native C++ desktop interface. No Python or PySide6 runtime.
- Native C++ Transformer, causal self-attention and feed-forward blocks.
- Training, backpropagation, AdamW optimization and text generation in LibTorch C++.
- TXT corpus import, training progress, smoothed training loss and validation loss.
- Saved chat history and local model checkpoint.
- No Qwen, Llama, Gemma, Ollama or downloaded pretrained model weights.

## Default model configuration (Balanced profile)

- Transformer layers: 6
- Embedding dimension: 256
- Attention heads: 8
- Context length: 256 codepoints
- Batch size: 8
- CPU threads: detected from the host processor using LibTorch

This configuration is a moderate increase from 0.6.0 and is intended for desktop CPUs such as Ryzen 7 5700X with 16 GB RAM. Larger dimensions increase compute and memory use; they do not guarantee lower training time or better language ability without sufficient training data.

## Built-in web training 0.9.0

The **Источники** tab can now collect and train on explicit pages from an embedded allowlist:

- Russian and English Wikipedia.
- MDN Web Docs for JavaScript, HTML, CSS and Web APIs.
- Python and Node.js official documentation.
- cppreference for C and C++.
- Microsoft Learn C++ / Windows documentation.
- Qt 6 documentation.

The allowlist is embedded into the executable as a Qt resource; editing the adjacent JSON file does not expand the runtime allowlist. Select allowed hosts and optionally paste one HTTPS page URL per line. If the field is empty, the app uses the configured starter page for each selected source.

Web training is intentionally bounded:
- Exact approved host and allowed path only; HTTPS and standard TLS verification.
- Redirects are manual, revalidated and limited to the same exact host/path scope.
- No crawling or following links. Only explicitly selected pages/default seed pages are fetched.
- HTML/XHTML only. No browser engine, JavaScript execution, saved cookies, downloads, uploads, shell commands or program execution.
- Maximum 10 pages per job, 2 MiB response per page, 250,000 extracted characters per page and 1,000,000 characters per job.
- Request timeout is 20 seconds; a 750 ms pause is inserted between pages.
- Page text and source URLs are saved locally to `%LOCALAPPDATA%\\BRO_AI\\web_training.txt`.

Page text is untrusted data and cannot change the app policy. Preserve source URLs and check the relevant page licenses/terms before reusing material; a public web page is not automatically public-domain training data.

**Training limitation:** the current character-level Transformer creates fresh random weights on every training run. If a checkpoint already exists, BRO AI asks before replacing it. This is not yet incremental fine-tuning or retrieval-based answering. Website collection is not equivalent to learning all facts on a site; only the selected pages are used. User-added hosts and videos are not included yet.

## Using website training

1. Open the **Источники** tab.
2. Select one or more of the eight built-in sources.
3. Leave the URL box empty to use one starter page per selected source, or paste exact HTTPS page URLs from the selected domains, one per line.
4. Choose the number of training steps and click **Собрать страницы и начать обучение**.
5. The collected text and source URLs are saved to `%LOCALAPPDATA%\\BRO_AI\\web_training.txt`; model training then starts.

The first run may take longer while pages are fetched. A stop request takes effect after the current page request completes.

## Important limitations

This is an experimental next-codepoint language model, not a ChatGPT replacement. It may generate incoherent text, especially with small datasets. The standard Windows release uses CPU LibTorch. A separate experimental GPU package uses CUDA-enabled LibTorch through ZLUDA and is intended for compatible AMD hardware; see the GPU section below.

The old Python checkpoint `bro_ai.pt` is separate and is not converted automatically. The native C++ model is stored in `%LOCALAPPDATA%\\BRO_AI\\bro_ai_cpp.pt`; the checkpoint records its architecture and vocabulary. Each new training run starts with fresh random weights rather than fine-tuning the previous model, and BRO AI asks before replacing an existing native checkpoint.

## Training power profiles 0.11.0

The training tab exposes four CPU profiles:
- Economy: 4 Transformer layers, embedding 192, context 192, batch 4.
- Balanced: 6 layers, embedding 256, context 256, batch 8; recommended starting point for 16 GB RAM.
- PRO: 8 layers, embedding 320, context 384, batch 8.
- Maximum: 10 layers, embedding 384, context 512, batch 8; recommend 32 GB RAM.

CPU thread count is selectable up to the number of logical processors detected. The app warns before starting a profile whose recommended RAM is above the detected physical RAM. More compute does not guarantee better language quality; data quality and training steps remain essential. The checkpoint stores the chosen architecture, so generation uses the same context length after reloading.

The **Учиться до целевого числа ошибок** mode removes the fixed step limit. It evaluates top-1 next-codepoint predictions on a held-out validation sample and stops only after the configured maximum error count is met on three consecutive checks (checks occur every 100 training steps). The default is one incorrect character prediction. This is a strict target and may never be reached on a large or varied corpus; the validation check samples up to 128 context windows, so the exact number of compared predictions depends on the selected context size. Training can always be stopped manually. This count is not the same as cross-entropy loss and is not a count of misspelled words or incorrect answers to questions.

## Experimental AMD GPU build

The normal Windows package remains CPU-only. An additional experimental workflow builds BRO AI against CUDA-enabled LibTorch 2.3.0+cu118, which can be exposed to the AMD Radeon RX 9060 XT through the community ZLUDA + HIP compatibility stack.

The referenced Windows compatibility project currently identifies the RX 9060 XT (gfx1200) as its validated reference and records a stack of ZLUDA v6-preview.69, AMD HIP SDK 6.4, and LibTorch 2.3.0+cu118. This is not official AMD ROCm training support and does not guarantee that every model operation works. BRO AI runs a small real forward/backward/AdamW test before enabling the GPU checkbox; if that test fails, the app leaves GPU mode disabled. The GPU package is experimental and must be launched through the ZLUDA runner.

Setup overview for the experimental package:
1. Install a current AMD graphics driver and AMD HIP SDK 6.4 with HIP libraries.
2. Follow the install instructions in [CUDA-for-AMD-Windows](https://github.com/Speedstu/CUDA-for-AMD-Windows), using its installer with -SkipLibTorch because this BRO AI package already contains CUDA LibTorch.
3. Extract the separate GPU ZIP. Run BRO_AI.exe through scripts/run-zluda.ps1 from the CUDA-for-AMD-Windows folder, passing the full path to BRO_AI.exe.
4. In BRO AI, confirm that the training tab reports a tested CUDA-compatible GPU and select **Использовать GPU**. During training, the device label must say GPU; otherwise the run is using CPU.

The GPU CI workflow installs only the CUDA compiler/runtime/cuBLAS components and builds with the MSVC developer environment plus Ninja; it deliberately avoids the CUDA Visual Studio Integration installer component, which can fail on hosted Windows runners. This build-system workaround does not change the required local AMD/ZLUDA runtime.

A successful GPU detection check alone is not proof of correct computations. The app's startup probe exercises the same major LibTorch operations used by training, but the actual Chekhov corpus run still needs to be validated on the user's machine. ZLUDA is incomplete; keep the CPU package as a fallback. The Windows compatibility project documents unsupported CUDA features and asks users to report numerical or runtime failures.

## Differential updates

The package includes `BRO_AI_Updater.exe`. The app checks GitHub Releases and starts the updater when available. It downloads only changed files listed in the SHA-256-verified release manifest, verifies SHA-256, stages replacements next to the app, and rolls back already-replaced files if a later replacement fails. It never writes to the user-data folder `%LOCALAPPDATA%\\BRO_AI`.

The first 0.10.0 install is the updater bootstrap and still requires the full ZIP once. Later releases can publish compact per-file patches based on the last installed release. If the baseline version does not match or no safe patch exists, the updater opens the full installer page instead.

## Windows build

The GitHub Actions workflow installs Qt, downloads the official CPU LibTorch C++ distribution, configures CMake, compiles the native C++ app and runs native model and website-policy tests. It then packages BRO_AI.exe, BRO_AI_Updater.exe and their required Qt and LibTorch DLLs.

Download BRO_AI-Windows-x64.zip from the latest GitHub Release or Actions artifact. Extract the archive and double-click BRO_AI.exe. No Python installation is required.

## Local data

On Windows, chats, model weights and training corpus are stored under %LOCALAPPDATA%\BRO_AI.

## Build locally

Requirements: Visual Studio 2022 C++ tools, CMake 3.24+, Qt 6 Widgets and the CPU LibTorch C++ distribution.

Configure CMake with CMAKE_PREFIX_PATH pointing to both the LibTorch directory and the Qt installation, then build the BRO_AI target in Release mode.
