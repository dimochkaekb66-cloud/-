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

## Model configuration 0.7.0

- Transformer layers: 6
- Embedding dimension: 256
- Attention heads: 8
- Context length: 256 codepoints
- Batch size: 8
- CPU threads: detected from the host processor using LibTorch

This configuration is a moderate increase from 0.6.0 and is intended for desktop CPUs such as Ryzen 7 5700X with 16 GB RAM. Larger dimensions increase compute and memory use; they do not guarantee lower training time or better language ability without sufficient training data.

## Built-in web-source catalogue 0.8.0

The application ships with a machine-readable allowlist in `config/web_sources.json`:

- Russian and English Wikipedia.
- MDN Web Docs for JavaScript, HTML, CSS and Web APIs.
- Python and Node.js official documentation.
- cppreference for C and C++.
- Microsoft Learn C++ / Windows documentation.
- Qt 6 documentation.

The catalog is shown in the **Источники** tab. Wikipedia should be queried through its MediaWiki REST API where possible. Preserve article/source links and attribution, and check page-level licenses before reusing text in a training corpus.

**Important:** this release adds the source catalog and safety policy only. The web reader is not implemented yet (`web_reader_enabled: false`); BRO AI still trains only from user-selected TXT files and does not crawl, download or learn from websites. User-added domains and video sources are reserved for later versions.

The future reader is designed for HTTPS and exact host allowlisting, with redirect targets revalidated. Subdomains, downloads, uploads, page-script execution, file execution and shell commands are disabled by default. Page text is untrusted content and cannot override application policy.

## Important limitations

This is an experimental next-codepoint language model, not a ChatGPT replacement. It may generate incoherent text, especially with small datasets. The current build uses CPU LibTorch. It does not use a discrete GPU for acceleration.

The old Python checkpoint bro_ai.pt and the 0.6.0 native checkpoint are not overwritten. The new architecture is stored in the native C++ checkpoint bro_ai_cpp.pt. The checkpoint records the architecture configuration so the matching model shape is restored when loaded. Train the 0.7.0 model once to create a checkpoint with the new architecture.

## Windows build

The GitHub Actions workflow installs Qt, downloads the official CPU LibTorch C++ distribution, configures CMake, compiles the native C++ app and runs a smoke test that trains, saves, reloads and generates text. It then packages BRO_AI.exe with its required Qt and LibTorch DLLs.

Download BRO_AI-Windows-x64.zip from the latest GitHub Release or Actions artifact. Extract the archive and double-click BRO_AI.exe. No Python installation is required.

## Local data

On Windows, chats, model weights and training corpus are stored under %LOCALAPPDATA%\BRO_AI.

## Build locally

Requirements: Visual Studio 2022 C++ tools, CMake 3.24+, Qt 6 Widgets and the CPU LibTorch C++ distribution.

Configure CMake with CMAKE_PREFIX_PATH pointing to both the LibTorch directory and the Qt installation, then build the BRO_AI target in Release mode.
