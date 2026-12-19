from pathlib import Path
import math

import torch
from torch.utils.data import Dataset, DataLoader, Subset

from .model import BROAI

DEVICE = torch.device("cpu")


class CharDataset(Dataset):
    """Sliding character windows over an already encoded text tensor."""

    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, index):
        chunk = self.data[index:index + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def _evaluate(model, loader, max_batches=8):
    """Stable loss estimate on fixed validation examples."""
    if loader is None:
        return float("nan")

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():
        for batch_index, (xb, yb) in enumerate(loader):
            if batch_index >= max_batches:
                break
            _, loss = model(xb.to(DEVICE), yb.to(DEVICE))
            token_count = yb.numel()
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count

    model.train()
    return total_loss / total_tokens if total_tokens else float("nan")


def _scheduled_lr(step, total_steps, base_lr):
    """Short warm-up followed by a gentle cosine decay."""
    warmup_steps = min(50, max(5, total_steps // 20))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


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
    text = text.replace("\r\n", "\n")
    chars = sorted(set(text))
    if len(chars) < 2:
        raise ValueError("В TXT слишком мало разных символов. Добавь больше текста.")
    if len(text) < block_size + 20:
        raise ValueError(
            f"Мало текста: нужно хотя бы примерно {block_size + 20} символов."
        )

    stoi = {ch: index for index, ch in enumerate(chars)}
    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    # Keep a contiguous tail of the text aside for validation. For very small
    # files, train on all available text instead of creating a useless split.
    if len(encoded) >= block_size * 5:
        split_at = int(len(encoded) * 0.9)
        train_data = encoded[:split_at]
        val_data = encoded[split_at:]
    else:
        train_data = encoded
        val_data = None

    train_dataset = CharDataset(train_data, block_size)
    if len(train_dataset) < batch_size:
        raise ValueError(
            "Слишком мало обучающего текста для одного batch. "
            "Добавь более длинный TXT-файл."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    val_loader = None
    if val_data is not None:
        val_dataset = CharDataset(val_data, block_size)
        if len(val_dataset) > 0:
            sample_count = min(128, len(val_dataset))
            sample_indices = torch.linspace(
                0, len(val_dataset) - 1, steps=sample_count
            ).round().long().tolist()
            val_loader = DataLoader(
                Subset(val_dataset, sample_indices),
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
            )

    model = BROAI(
        len(chars),
        block_size=block_size,
        n_embd=128,
        n_layer=4,
        n_head=4,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    model.train()
    loss_ema = None
    completed = 0
    last_val_loss = float("nan")
    val_interval = 100

    while completed < steps and not stop_flag():
        for xb, yb in train_loader:
            if stop_flag() or completed >= steps:
                break

            current_lr = _scheduled_lr(completed, steps, learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Loss стал NaN или бесконечным. "
                    "Попробуй уменьшить скорость обучения или проверить TXT-файл."
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            completed += 1
            batch_loss = float(loss.item())
            loss_ema = (
                batch_loss if loss_ema is None
                else 0.9 * loss_ema + 0.1 * batch_loss
            )

            should_evaluate = (
                val_loader is not None
                and (completed % val_interval == 0 or completed == steps)
            )
            if should_evaluate:
                last_val_loss = _evaluate(model, val_loader)

            if completed % 5 == 0 or completed == 1 or completed == steps:
                progress_callback(
                    completed, steps, loss_ema, last_val_loss
                )

    # Evaluate once more when training is stopped manually between intervals.
    if val_loader is not None and completed > 0 and completed % val_interval != 0:
        last_val_loss = _evaluate(model, val_loader)

    payload = {
        "model_state": model.state_dict(),
        "chars": chars,
        "config": {
            "block_size": block_size,
            "n_embd": 128,
            "n_layer": 4,
            "n_head": 4,
        },
        "steps": completed,
        "final_loss": loss_ema if loss_ema is not None else float("nan"),
        "validation_loss": last_val_loss,
    }

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, save_path)

    if loss_ema is None:
        loss_ema = float("nan")
    return completed, loss_ema


def load_model(path):
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = payload["config"]
    model = BROAI(len(payload["chars"]), **cfg)
    model.load_state_dict(payload["model_state"])
    model.eval()
    stoi = {ch: index for index, ch in enumerate(payload["chars"])}
    itos = {index: ch for ch, index in stoi.items()}
    return model, stoi, itos


def reply(model, stoi, itos, prompt, max_new_tokens=220):
    if not prompt:
        prompt = "Привет!"

    ids = [stoi[ch] for ch in prompt if ch in stoi]
    if not ids:
        ids = [0]

    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
    )[0].tolist()

    generated = "".join(itos[index] for index in out[len(ids):])
    return generated.strip() or (
        "Я пока учусь. Добавь больше обучающих текстов и обучи меня ещё."
    )
