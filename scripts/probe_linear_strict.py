from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.dataset import strict_eval_loaders
from src.evaluation import (
    PROBE_HEADS,
    ablation_losses,
    extract_hidden_data,
    group_ablation_losses,
    train_linear_probe,
    write_results,
)
from src.model import build_model

SIZES = {
    "5m": dict(d_model=256, n_layers=4, nhead=4, d_ffn=1024, ctx=128),
    "15m": dict(d_model=384, n_layers=6, nhead=6, d_ffn=1536, ctx=128),
    "30m": dict(d_model=512, n_layers=8, nhead=8, d_ffn=2048, ctx=128),
    "60m": dict(d_model=768, n_layers=8, nhead=12, d_ffn=3072, ctx=128),
}

CONDITIONS = {
    "baseline": dict(checkpoint="baseline", mode="baseline", ablate=False),
    "structured": dict(checkpoint="structured", mode="structured", ablate=False),
    "structured_ablated": dict(checkpoint="structured", mode="structured", ablate=True),
}


def summarize(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    ci = 1.96 * std / math.sqrt(len(values)) if values else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95": ci,
        "min": min(values),
        "max": max(values),
    }


def summarize_probes(runs: list[dict[str, Any]]) -> dict[str, Any]:
    accuracy = summarize([run["accuracy"] for run in runs])
    macro_f1 = summarize([run["macro_f1"] for run in runs])

    per_class: dict[str, dict[str, float]] = {}
    for cls in runs[0]["per_class_f1"]:
        per_class[cls] = summarize(
            [run["per_class_f1"][cls] for run in runs]
        )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class,
        "support": runs[0]["support"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict linear probe and ablation")
    parser.add_argument("--scale", default="5m", choices=list(SIZES))
    parser.add_argument("--probe-seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if args.probe_seeds <= 0:
        parser.error("--probe-seeds must be positive")

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_scaling"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    base = load()
    cfg = replace(base, device="cpu", **SIZES[args.scale])

    groups = strict_eval_loaders(
        Path(cfg.data_cache),
        cfg.ctx,
        cfg.batch_size,
        val_fraction=0.1,
        seed=cfg.seed,
        val_loss_batches=50,
        probe_train_batches=10,
        probe_eval_batches=10,
        ablation_batches=20,
    )

    results: dict[str, Any] = {
        "scale": args.scale,
        "probe_seeds": list(range(args.probe_seeds)),
        "epochs": args.epochs,
        "groups": {
            name: {
                "start": loader.dataset.start,
                "end": loader.dataset.end,
                "windows": len(loader.dataset),
            }
            for name, loader in groups.items()
        },
        "conditions": {},
    }

    for condition, spec in CONDITIONS.items():
        checkpoint_path = (
            out_dir
            / "checkpoints"
            / f"{spec['checkpoint']}_{args.scale}_s42_final.pt"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = build_model(cfg, mode=spec["mode"])
        model.load_state_dict(checkpoint["model"])

        train_data = extract_hidden_data(
            model,
            groups["probe_train"],
            torch.device("cpu"),
            mode=spec["mode"],
            ablate=bool(spec["ablate"]),
            max_batches=10,
        )
        eval_data = extract_hidden_data(
            model,
            groups["probe_eval"],
            torch.device("cpu"),
            mode=spec["mode"],
            ablate=bool(spec["ablate"]),
            max_batches=10,
        )

        condition_results: dict[str, Any] = {}
        for name, (start, end, classes) in PROBE_HEADS.items():
            x_train, y_train = train_data[name]
            x_eval, y_eval = eval_data[name]

            runs = []
            for seed in range(args.probe_seeds):
                runs.append(
                    train_linear_probe(
                        x_train,
                        y_train,
                        x_eval,
                        y_eval,
                        classes=classes,
                        seed=seed,
                        epochs=args.epochs,
                    )
                )

            condition_results[name] = summarize_probes(runs)

        results["conditions"][condition] = condition_results
        print(f"done: {condition}")

    checkpoint_path = (
        out_dir / "checkpoints" / f"structured_{args.scale}_s42_final.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(cfg, mode="structured")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    full = []
    grouped = []
    for index, batch in enumerate(groups["ablation"]):
        if index >= 20:
            break
        full.append(ablation_losses(model, batch))
        grouped.append(group_ablation_losses(model, batch))

    results["ablation"] = {
        "full": {
            key: statistics.mean(item[key] for item in full)
            for key in ("normal", "ablated", "delta")
        },
        "group": {
            key: statistics.mean(item[key] for item in grouped)
            for key in grouped[0]
        },
    }

    results_path = out_dir / f"linear_probe_strict_{args.scale}.json"
    write_results(results, results_path)

    print(f"wrote: {results_path}")
    print("feature         baseline    structured  ablated     best")
    print("-------         --------    ----------  -------     ----")
    for feature in PROBE_HEADS:
        values = {
            condition: results["conditions"][condition][feature]["macro_f1"]["mean"]
            for condition in CONDITIONS
        }
        best = max(values, key=values.get)
        print(
            f"{feature:<15} "
            f"{values['baseline']:>8.4f}  "
            f"{values['structured']:>10.4f}  "
            f"{values['structured_ablated']:>8.4f}  "
            f"{best}"
        )


if __name__ == "__main__":
    main()
