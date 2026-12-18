# BRO AI

Experimental desktop chatbot with a small decoder-only Transformer initialized from random weights.

## Features
- Train the model from TXT files selected in the desktop app.
- Display training progress and loss.
- Chat interface with saved conversations.
- Save and reload model weights locally.
- No Qwen, Llama, Gemma, Ollama or downloaded pretrained model weights.

## Important
This is an experimental character-level language model, not a ChatGPT replacement. It may produce incoherent text, especially with small datasets. It uses CPU only in this version. The RX 9060 XT is not used for acceleration.

## Windows build
A GitHub Actions workflow builds one GUI executable named BRO_AI.exe using Python 3.12, CPU PyTorch, PySide6 and PyInstaller. The build uses PyInstaller --onefile --windowed, so it does not open a console window.

When the workflow finishes successfully, download the BRO_AI-Windows-EXE artifact from the Actions run. The artifact contains BRO_AI.exe.

## Local data
On Windows, chats, model weights and training corpus are stored under %LOCALAPPDATA%\BRO_AI. They persist across app updates.

Do not train on passwords, private documents or private conversations.
