from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from .model import BROAI

DEVICE = torch.device("cpu")


class CharDataset(Dataset):
    def __init__(self, text, block_size, stoi):
        self.data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size - 1)

    def __getitem__(self, i):
        chunk = self.data[i:i + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def train_model(text, save_path, progress_callback, stop_flag,
                steps=1200, block_size=128, batch_size=16, learning_rate=3e-4):
    text = text.replace("\r\n", "\n")
    chars = sorted(set(text))
    if len(chars) < 2:
        raise ValueError("В TXT слишком мало разных символов. Добавь больше текста.")
    if len(text) < block_size + 20:
        raise ValueError(f"Мало текста: нужно хотя бы примерно {block_size + 20} символов.")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    dataset = CharDataset(text, block_size, stoi)
    if len(dataset) == 0:
        raise ValueError("Недостаточно текста для выбранного размера контекста.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("Добавь больше текста: не хватает данных для одного batch.")

    model = BROAI(len(chars), block_size=block_size, n_embd=128, n_layer=4, n_head=4)
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    running = 0.0
    completed = 0
    while completed < steps and not stop_flag():
        for xb, yb in loader:
            if stop_flag() or completed >= steps:
                break
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            completed += 1
            running = float(loss.item())
            if completed % 5 == 0 or completed == 1:
                progress_callback(completed, steps, running)

    payload = {
        "model_state": model.state_dict(),
        "chars": chars,
        "config": {"block_size": block_size, "n_embd": 128, "n_layer": 4, "n_head": 4},
        "steps": completed,
        "final_loss": running,
    }
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)
    return completed, running


def load_model(path):
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = payload["config"]
    model = BROAI(len(payload["chars"]), **cfg)
    model.load_state_dict(payload["model_state"])
    model.eval()
    stoi = {ch: i for i, ch in enumerate(payload["chars"])}
    itos = {i: ch for ch, i in stoi.items()}
    return model, stoi, itos


def reply(model, stoi, itos, prompt, max_new_tokens=220):
    if not prompt:
        prompt = "Привет!"
    ids = [stoi[ch] for ch in prompt if ch in stoi]
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)[0].tolist()
    generated = "".join(itos[i] for i in out[len(ids):])
    return generated.strip() or "Я пока учусь. Добавь больше обучающих текстов и обучи меня ещё."
