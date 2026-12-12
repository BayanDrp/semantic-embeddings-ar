from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import torch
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


def write_results(results: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


def load_results(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
