from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from src.config import Config
from src.dataset import make_loader
from src.model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg: Config) -> torch.device:
    if cfg.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(cfg.device)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Config) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return float(step + 1) / float(cfg.warmup_steps)

        decay_steps = max(1, cfg.max_steps - cfg.warmup_steps)
        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / decay_steps))

        if cfg.scheduler == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        if cfg.scheduler == "linear":
            return 1.0 - progress
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


def train(cfg: Config, mode: str) -> list[dict[str, Any]]:
    if mode not in {"baseline", "structured"}:
        raise ValueError(f"unknown mode {mode!r}, expected baseline or structured")

    cache_path = Path(cfg.data_cache)
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"cache not ready: {cache_path}. Run scripts/extract_features.py first"
        )

    set_seed(cfg.seed)
    device = resolve_device(cfg)
    cfg.ensure_dirs()

    model = build_model(cfg, mode=mode)
    model.to(device)
    model.train()

    loader = make_loader(
        cache_path,
        cfg.ctx,
        cfg.batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_scheduler(optimizer, cfg)

    history: list[dict[str, Any]] = []
    step = 0

    print(f"mode: {mode}")
    print(f"device: {device}")
    print(f"steps: {cfg.max_steps}")
    print(f"batch: {cfg.batch_size}, ctx: {cfg.ctx}")

    while step < cfg.max_steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            feat = batch["feat"].to(device) if mode == "structured" else None

            logits = model(input_ids, feat)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            value = float(loss.item())
            history.append(
                {
                    "step": step + 1,
                    "loss": value,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )

            if (step + 1) % 50 == 0 or step == 0:
                print(f"step {step + 1}/{cfg.max_steps} loss {value:.4f}", flush=True)

            step += 1
            if step >= cfg.max_steps:
                break

    checkpoint = {
        "model": model.state_dict(),
        "config": cfg.to_dict(),
        "mode": mode,
        "step": step,
        "history": history,
    }
    checkpoint_path = Path(cfg.output_dir) / "checkpoints" / f"{mode}_final.pt"
    torch.save(checkpoint, checkpoint_path)

    curve_path = Path(cfg.output_dir) / "curves" / f"{mode}_curve.json"
    with curve_path.open("w", encoding="utf-8") as handle:
        json.dump({"mode": mode, "history": history}, handle, indent=2)

    final_loss = history[-1]["loss"] if history else float("nan")
    print(f"saved checkpoint: {checkpoint_path}")
    print(f"saved curve: {curve_path}")
    print(f"final loss: {final_loss:.4f}")

    return history
