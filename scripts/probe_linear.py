from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.dataset import make_loaders
from src.evaluation import (
    PROBE_HEADS,
    extract_hidden_data,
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


def split_probe_data(
    x: torch.Tensor,
    y: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(x.shape[0], generator=generator)

    n_train = int(x.shape[0] * 0.8)
    train_idx = order[:n_train]
    val_idx = order[n_train:]

    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run linear probes on frozen hidden states")
    parser.add_argument("--scale", default="5m", choices=list(SIZES))
    parser.add_argument("--batches", type=int, default=10, help="validation batches to extract")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if args.batches <= 0:
        parser.error("--batches must be positive")

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_scaling"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    base = load()
    cfg = replace(
        base,
        device="cpu",
        **SIZES[args.scale],
    )

    _, val_loader = make_loaders(
        Path(cfg.data_cache),
        cfg.ctx,
        cfg.batch_size,
        val_fraction=0.1,
        seed=cfg.seed,
    )

    results: dict[str, Any] = {
        "scale": args.scale,
        "batches": args.batches,
        "epochs": args.epochs,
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

        data = extract_hidden_data(
            model,
            val_loader,
            torch.device("cpu"),
            mode=spec["mode"],
            ablate=bool(spec["ablate"]),
            max_batches=args.batches,
        )

        condition_results: dict[str, Any] = {}
        for name, (start, end, classes) in PROBE_HEADS.items():
            x, y = data[name]
            x_train, y_train, x_val, y_val = split_probe_data(x, y, cfg.seed)

            condition_results[name] = train_linear_probe(
                x_train,
                y_train,
                x_val,
                y_val,
                classes=classes,
                epochs=args.epochs,
            )

        results["conditions"][condition] = condition_results
        print(f"done: {condition}")

    results_path = out_dir / f"linear_probe_{args.scale}.json"
    write_results(results, results_path)

    print(f"wrote: {results_path}")
    print("feature         baseline    structured  ablated     best")
    print("-------         --------    ----------  -------     ----")
    for feature in PROBE_HEADS:
        values = {
            condition: results["conditions"][condition][feature]["macro_f1"]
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
