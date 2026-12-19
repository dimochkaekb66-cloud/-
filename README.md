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

## Important limitations

This is an experimental small language model, not a ChatGPT replacement. It learns next-codepoint prediction and may generate incoherent text, especially with small datasets. The current build uses CPU LibTorch. It does not use the RX 9060 XT for GPU acceleration.

The old Python checkpoint bro_ai.pt is not overwritten. The native C++ model is stored separately as bro_ai_cpp.pt and needs to be trained once because the checkpoint formats differ.

## Windows build

The GitHub Actions workflow installs Qt, downloads the official CPU LibTorch C++ distribution, configures CMake, compiles the native C++ app and runs a smoke test that trains, saves, reloads and generates text. It then packages BRO_AI.exe with its required Qt and LibTorch DLLs.

Download BRO_AI-Windows-x64.zip from the latest GitHub Release or Actions artifact. Extract the archive and double-click BRO_AI.exe. No Python installation is required.

## Local data

On Windows, chats, model weights and training corpus are stored under %LOCALAPPDATA%\BRO_AI.

## Build locally

Requirements: Visual Studio 2022 C++ tools, CMake 3.24+, Qt 6 Widgets and the CPU LibTorch C++ distribution.

Configure CMake with CMAKE_PREFIX_PATH pointing to both the LibTorch directory and the Qt installation, then build the BRO_AI target in Release mode.
