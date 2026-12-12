from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embeddings import structured_prefix
from src.model import TinyGPT


def curve_summary(path: Path) -> dict[str, float]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    losses = [float(item["loss"]) for item in payload["history"]]
    if not losses:
        raise ValueError(f"empty curve: {path}")

    return {
        "final": losses[-1],
        "last50": statistics.mean(losses[-50:]),
        "last100": statistics.mean(losses[-100:]),
        "min": min(losses),
    }


def compare_curves(baseline_path: Path, structured_path: Path) -> dict[str, Any]:
    baseline = curve_summary(baseline_path)
    structured = curve_summary(structured_path)
    keys = ("final", "last50", "last100", "min")

    return {
        "baseline": baseline,
        "structured": structured,
        "delta": {key: baseline[key] - structured[key] for key in keys},
    }


def prefix_integrity(model: TinyGPT, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    emb = getattr(model, "emb", None)
    if emb is None or not hasattr(emb, "fixed_dims") or emb.fixed_dims == 0:
        return {"available": False}

    input_ids = batch["input_ids"]
    feat = batch["feat"]
    fixed = emb.fixed_dims
    scale = float(getattr(emb, "scale", 1.0))

    actual = model._embed(input_ids, feat, ablate=False)[..., :fixed]
    expected = scale * structured_prefix(
        feat,
        emb.arch,
        device=input_ids.device,
    )

    max_error = float((actual - expected).abs().max().item())
    return {
        "available": True,
        "fixed_dims": fixed,
        "max_abs_error": max_error,
        "ok": max_error < 1e-5,
    }


def ablation_losses(
    model: TinyGPT,
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    feat = batch.get("feat")

    with torch.no_grad():
        normal = model(input_ids, feat)
        ablated = model.ablated(input_ids, feat)

        normal_loss = F.cross_entropy(
            normal.reshape(-1, normal.size(-1)),
            labels.reshape(-1),
        )
        ablated_loss = F.cross_entropy(
            ablated.reshape(-1, ablated.size(-1)),
            labels.reshape(-1),
        )

    normal_value = float(normal_loss.item())
    ablated_value = float(ablated_loss.item())

    return {
        "normal": normal_value,
        "ablated": ablated_value,
        "delta": ablated_value - normal_value,
    }


FEATURE_GROUPS = {
    "time": (0, 4),
    "definiteness": (4, 7),
    "gender": (7, 9),
    "is_verb": (9, 10),
}


def group_ablation_losses(
    model: TinyGPT,
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Zero one feature group at a time and report the loss increase."""
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    feat = batch["feat"]

    with torch.no_grad():
        normal = model(input_ids, feat)
        normal_loss = float(
            F.cross_entropy(
                normal.reshape(-1, normal.size(-1)),
                labels.reshape(-1),
            ).item()
        )

        output: dict[str, float] = {"normal": normal_loss}
        for name, (start, end) in FEATURE_GROUPS.items():
            changed = feat.clone()
            changed[..., start:end] = 0
            logits = model(input_ids, changed)
            loss = float(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                ).item()
            )
            output[f"{name}_delta"] = loss - normal_loss

    return output


PROBE_HEADS = {
    "time": (0, 4, 4),
    "definiteness": (4, 7, 3),
    "gender": (7, 9, 2),
    "is_verb": (9, 10, 2),
}


def labels_from_features(
    feat: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build probe labels and validity masks from cached fixed features."""
    output: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for name, (start, end, classes) in PROBE_HEADS.items():
        if name == "is_verb":
            labels = (feat[..., start] > 0).long()
            valid = torch.ones_like(labels, dtype=torch.bool)
        else:
            block = feat[..., start:end]
            labels = block.argmax(dim=-1)
            valid = block.sum(dim=-1) > 0

        output[name] = (labels, valid)

    return output


def extract_hidden_data(
    model: TinyGPT,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    mode: str,
    ablate: bool = False,
    max_batches: int = 10,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Extract frozen hidden states and aligned probe labels."""
    model.eval()
    hidden_parts: dict[str, list[torch.Tensor]] = {name: [] for name in PROBE_HEADS}
    label_parts: dict[str, list[torch.Tensor]] = {name: [] for name in PROBE_HEADS}

    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            feat = batch["feat"].to(device)
            use_feat = feat if mode == "structured" else None

            if ablate:
                _, hidden = model.ablated(input_ids, use_feat, return_hidden=True)
            else:
                _, hidden = model(input_ids, use_feat, return_hidden=True)

            hidden_flat = hidden.reshape(-1, hidden.size(-1))
            labels = labels_from_features(feat)

            for name in PROBE_HEADS:
                values, valid = labels[name]
                mask = valid.reshape(-1)
                hidden_parts[name].append(hidden_flat[mask].cpu())
                label_parts[name].append(values.reshape(-1)[mask].cpu())

    data: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for name in PROBE_HEADS:
        if not hidden_parts[name]:
            raise ValueError(f"no hidden states extracted for {name}")
        data[name] = (
            torch.cat(hidden_parts[name], dim=0),
            torch.cat(label_parts[name], dim=0),
        )

    return data


def train_linear_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    classes: int,
    seed: int = 0,
    epochs: int = 30,
    lr: float = 0.003,
) -> dict[str, float]:
    """Train a small linear classifier on frozen hidden states."""
    torch.manual_seed(seed)

    probe = nn.Linear(x_train.shape[1], classes)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        probe.train()
        logits = probe(x_train)
        loss = criterion(logits, y_train)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        predictions = probe(x_val).argmax(dim=-1)

    correct = (predictions == y_val).float().mean().item()

    f1_values = []
    per_class_f1: dict[str, float] = {}
    for cls in range(classes):
        tp = ((predictions == cls) & (y_val == cls)).float().sum().item()
        fp = ((predictions == cls) & (y_val != cls)).float().sum().item()
        fn = ((predictions != cls) & (y_val == cls)).float().sum().item()
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        f1_values.append(f1)
        per_class_f1[str(cls)] = float(f1)

    return {
        "accuracy": float(correct),
        "macro_f1": float(sum(f1_values) / len(f1_values)),
        "support": int(y_val.numel()),
        "per_class_f1": per_class_f1,
    }


def write_results(results: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


def load_results(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
