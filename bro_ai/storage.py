import json
import os
import sys
from pathlib import Path


def _get_data_dir() -> Path:
    """Return a stable writable folder for chats, weights and training data."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "BRO_AI"
    return Path.home() / ".bro_ai"


DATA_DIR = _get_data_dir()
CHATS_FILE = DATA_DIR / "chats.json"

# Legacy Python checkpoint is intentionally kept intact during the C++ migration.
MODEL_FILE = DATA_DIR / "bro_ai.pt"
NATIVE_MODEL_FILE = DATA_DIR / "bro_ai_cpp.pt"
CORPUS_FILE = DATA_DIR / "training.txt"


def load_chats():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CHATS_FILE.exists():
        try:
            data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []
    return []


def save_chats(chats):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHATS_FILE.write_text(
        json.dumps(chats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
