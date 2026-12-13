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
from src.dataset import make_loaders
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


def evaluate_loss(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    mode: str,
    max_batches: int = 50,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            feat = batch["feat"].to(device) if mode == "structured" else None

            logits = model(input_ids, feat)
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_tokens += int(labels.numel())

    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


def train(
    cfg: Config,
    mode: str,
    seed: int | None = None,
    run_name: str | None = None,
    val_fraction: float = 0.1,
    eval_every: int = 200,
) -> list[dict[str, Any]]:
    valid_modes = {"baseline", "baseline_ln", "learned_control", "structured"}
    if mode not in valid_modes:
        raise ValueError(f"unknown mode {mode!r}, expected one of {sorted(valid_modes)}")

    cache_path = Path(cfg.data_cache)
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"cache not ready: {cache_path}. Run scripts/extract_features.py first"
        )

    actual_seed = cfg.seed if seed is None else seed
    set_seed(actual_seed)
    device = resolve_device(cfg)
    cfg.ensure_dirs()

    model = build_model(cfg, mode=mode)
    model.to(device)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model.train()

    train_loader, val_loader = make_loaders(
        cache_path,
        cfg.ctx,
        cfg.batch_size,
        val_fraction=val_fraction,
        seed=actual_seed,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_scheduler(optimizer, cfg)

    history: list[dict[str, Any]] = []
    step = 0
    name = run_name or mode

    print(f"run: {name}")
    print(f"mode: {mode}")
    print(f"seed: {actual_seed}")
    print(f"device: {device}")
    print(f"steps: {cfg.max_steps}")
    print(f"val fraction: {val_fraction}")
    print(f"train batches per epoch: {len(train_loader)}")
    print(f"val batches: {len(val_loader)}")

    while step < cfg.max_steps:
        for batch in train_loader:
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
            record: dict[str, Any] = {
                "step": step + 1,
                "loss": value,
                "lr": float(scheduler.get_last_lr()[0]),
            }

            if (step + 1) % eval_every == 0 or step + 1 == cfg.max_steps:
                record["val_loss"] = evaluate_loss(
                    model,
                    val_loader,
                    device,
                    mode,
                )

            history.append(record)

            if (step + 1) % 50 == 0 or step == 0:
                message = f"{name} step {step + 1}/{cfg.max_steps} loss {value:.4f}"
                if "val_loss" in record:
                    message += f" val {record['val_loss']:.4f}"
                print(message, flush=True)

            step += 1
            if step >= cfg.max_steps:
                break

    saved_model = (
        model.module.state_dict()
        if isinstance(model, torch.nn.DataParallel)
        else model.state_dict()
    )

    checkpoint = {
        "model": saved_model,
        "config": cfg.to_dict(),
        "mode": mode,
        "seed": actual_seed,
        "step": step,
        "history": history,
    }
    checkpoint_path = Path(cfg.output_dir) / "checkpoints" / f"{name}_final.pt"
    torch.save(checkpoint, checkpoint_path)

    curve_path = Path(cfg.output_dir) / "curves" / f"{name}_curve.json"
    with curve_path.open("w", encoding="utf-8") as handle:
        json.dump({"run": name, "mode": mode, "seed": actual_seed, "history": history}, handle, indent=2)

    final_loss = history[-1]["loss"] if history else float("nan")
    final_val = history[-1].get("val_loss") if history else None
    print(f"saved checkpoint: {checkpoint_path}")
    print(f"saved curve: {curve_path}")
    print(f"final loss: {final_loss:.4f}")
    if final_val is not None:
        print(f"final val loss: {final_val:.4f}")

    return history
