from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.dataset import make_loader
from src.evaluation import ablation_losses, group_ablation_losses, write_results
from src.model import build_model


def curve_metrics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload["history"]
    losses = [float(item["loss"]) for item in history]
    val_losses = [
        float(item["val_loss"])
        for item in history
        if item.get("val_loss") is not None
    ]

    result = {
        "final": losses[-1],
        "last50": statistics.mean(losses[-50:]),
        "last100": statistics.mean(losses[-100:]),
        "min": min(losses),
    }
    if val_losses:
        result["final_val"] = val_losses[-1]
        result["min_val"] = min(val_losses)
    return result


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi seed Kaggle results")
    parser.add_argument("--output-dir", default=None, help="run output directory")
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()

    cfg = replace(load(), device="cpu")

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_final"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    curves_dir = out_dir / "curves"
    checkpoints_dir = out_dir / "checkpoints"

    runs: dict[str, dict[str, dict[str, float]]] = {"baseline": {}, "structured": {}}
    for path in sorted(curves_dir.glob("*_curve.json")):
        name = path.name.replace("_curve.json", "")
        mode = "structured" if name.startswith("structured") else "baseline"
        runs[mode][name] = curve_metrics(path)

    if not runs["baseline"] or not runs["structured"]:
        raise SystemExit("need both baseline and structured curves in outputs_final/curves")

    seeds = sorted(
        set(name.split("_s")[-1] for name in runs["baseline"])
        & set(name.split("_s")[-1] for name in runs["structured"])
    )

    summary: dict[str, Any] = {"seeds": seeds, "runs": runs, "summary": {}}
    keys = ("final", "last50", "last100", "min", "final_val", "min_val")

    for key in keys:
        baseline_values = [
            runs["baseline"][f"baseline_s{seed}"][key]
            for seed in seeds
            if key in runs["baseline"][f"baseline_s{seed}"]
        ]
        structured_values = [
            runs["structured"][f"structured_s{seed}"][key]
            for seed in seeds
            if key in runs["structured"][f"structured_s{seed}"]
        ]
        if not baseline_values or not structured_values:
            continue

        deltas = [b - s for b, s in zip(baseline_values, structured_values)]
        summary["summary"][key] = {
            "baseline": summarize(baseline_values),
            "structured": summarize(structured_values),
            "delta": summarize(deltas),
        }

    first_checkpoint = checkpoints_dir / "structured_s1_final.pt"
    if first_checkpoint.exists():
        checkpoint = torch.load(first_checkpoint, map_location="cpu", weights_only=False)
        model = build_model(cfg, mode="structured")
        model.load_state_dict(checkpoint["model"])
        model.eval()

        loader = make_loader(Path(cfg.data_cache), cfg.ctx, cfg.batch_size, shuffle=False)
        ablations = []
        groups = []
        for index, batch in enumerate(loader):
            ablations.append(ablation_losses(model, batch))
            groups.append(group_ablation_losses(model, batch))
            if index + 1 >= args.batches:
                break

        summary["ablation"] = {
            key: statistics.mean(item[key] for item in ablations)
            for key in ("normal", "ablated", "delta")
        }
        summary["group_ablation"] = {
            key: statistics.mean(item[key] for item in groups)
            for key in groups[0]
        }

    write_results(summary, out_dir / "results.json")

    print(f"wrote: {out_dir / 'results.json'}")
    for key in ("final", "last100", "final_val"):
        if key in summary["summary"]:
            item = summary["summary"][key]
            print(
                f"{key}: baseline {item['baseline']['mean']:.4f} "
                f"+/- {item['baseline']['std']:.4f}, "
                f"structured {item['structured']['mean']:.4f} "
                f"+/- {item['structured']['std']:.4f}, "
                f"delta {item['delta']['mean']:.4f}"
            )


if __name__ == "__main__":
    main()
