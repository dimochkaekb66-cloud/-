"""Python bridge to the native C++ / LibTorch training engine.

The desktop interface stays in Python. All model math, optimization,
checkpoint I/O and text generation are performed by the compiled extension.
"""
from pathlib import Path

try:
    # Import torch first so its bundled CPU DLL directory is registered on Windows.
    import torch as _torch  # noqa: F401
    from . import _bro_native
    _ENGINE_ERROR = None
except Exception as exc:  # Keep the UI launchable if a developer forgot to build the extension.
    _bro_native = None
    _ENGINE_ERROR = str(exc)

ENGINE_INFO = (
    _bro_native.engine_info()
    if _bro_native is not None
    else "C++ engine unavailable"
)


def _require_engine():
    if _bro_native is None:
        raise RuntimeError(
            "Не удалось загрузить нативный C++-движок BRO AI. "
            "Переустанови приложение из готовой сборки. "
            f"Подробности: {_ENGINE_ERROR}"
        )


def train_model(
    text,
    save_path,
    progress_callback,
    stop_flag,
    steps=1200,
    block_size=128,
    batch_size=16,
    learning_rate=2e-4,
):
    """Run native C++ training. The model architecture is built in LibTorch."""
    _require_engine()
    if block_size != 128 or batch_size != 16:
        raise ValueError(
            "Текущий нативный движок использует context=128 и batch=16."
        )

    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    return _bro_native.train_model(
        text,
        str(destination),
        int(steps),
        progress_callback,
        stop_flag,
    )


def load_model(path):
    """Load a native LibTorch checkpoint and preserve the old UI tuple interface."""
    _require_engine()
    model = _bro_native.load_model(str(path))
    return model, None, None


def reply(model, stoi, itos, prompt, max_new_tokens=220):
    """Generate continuation tokens using the native C++ inference path."""
    _require_engine()
    return _bro_native.generate(
        model,
        prompt or "Привет!",
        int(max_new_tokens),
        0.8,
        40,
    ).strip() or "Я пока учусь. Добавь больше обучающих текстов и обучи меня ещё."
