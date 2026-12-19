# BRO AI

Experimental desktop chatbot with a small decoder-only Transformer initialized from random weights.

## Features
- Train the model from TXT files selected in the desktop app.
- Display training progress, smoothed loss and validation loss.
- Run Transformer training, backpropagation, AdamW and text generation in a compiled C++/LibTorch CPU engine.
- Chat interface with saved conversations.
- Save and reload model weights locally.
- No Qwen, Llama, Gemma, Ollama or downloaded pretrained model weights.

## Important
This is an experimental Unicode-codepoint language model, not a ChatGPT replacement. It may produce incoherent text, especially with small datasets. The desktop interface is Python/PySide6; the model's training and inference are performed by the compiled C++ extension using LibTorch on CPU. The RX 9060 XT is not used for acceleration.

## Windows build
A GitHub Actions workflow first compiles the native C++ extension against the CPU PyTorch/LibTorch package, runs a native train-save-load-generate smoke test, then bundles the extension and its libraries into one GUI executable named BRO_AI.exe using Python 3.12, PySide6 and PyInstaller. The build uses PyInstaller --onefile --windowed, so it does not open a console window.

When the workflow finishes successfully, download the BRO_AI-Windows-EXE artifact from the Actions run. The artifact contains BRO_AI.exe.

## Local data
On Windows, chats, model weights and training corpus are stored under %LOCALAPPDATA%\BRO_AI. They persist across app updates. The new native checkpoint is saved as bro_ai_cpp.pt. Any previous Python checkpoint (bro_ai.pt) is left untouched, but must be retrained once because the native checkpoint format is different.

Do not train on passwords, private documents or private conversations.
