from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCALES = ("5m", "60m")
SEEDS = (1, 2, 3)
MODES = ("baseline", "structured")
METRICS = ("final_val", "last5_val", "min_val", "final", "last100")


def curve_metrics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload["history"]

    losses = [float(item["loss"]) for item in history]
    val_losses = [
        float(item["val_loss"])
        for item in history
        if item.get("val_loss") is not None
    ]

    if not losses:
        raise ValueError(f"empty curve: {path}")
    if not val_losses:
        raise ValueError(f"no validation losses in curve: {path}")

    return {
        "final": losses[-1],
        "last100": statistics.mean(losses[-100:]),
        "final_val": val_losses[-1],
        "last5_val": statistics.mean(val_losses[-5:]),
        "min_val": min(val_losses),
    }


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize empty values")

    n = len(values)
    mean = statistics.mean(values)

    if n < 2:
        std = None
        ci95 = None
    else:
        std = statistics.stdev(values)
        critical = float(t.ppf(0.975, df=n - 1))
        ci95 = critical * std / math.sqrt(n)

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95": ci95,
        "ci95_low": mean - ci95 if ci95 is not None else None,
        "ci95_high": mean + ci95 if ci95 is not None else None,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multiseed validation results")
    parser.add_argument("--output-dir", default=None, help="multiseed output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_multiseed"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    curves_dir = out_dir / "curves"
    results: dict[str, Any] = {
        "scales": {},
        "seeds": list(SEEDS),
        "modes": list(MODES),
    }

    for scale in SCALES:
        per_seed: dict[str, dict[str, dict[str, float]]] = {}

        for mode in MODES:
            per_seed[mode] = {}
            for seed in SEEDS:
                path = curves_dir / f"{mode}_{scale}_s{seed}_curve.json"
                if not path.exists():
                    raise FileNotFoundError(f"missing curve: {path}")
                per_seed[mode][str(seed)] = curve_metrics(path)

        summary_by_metric: dict[str, Any] = {}
        for metric in METRICS:
            baseline_values = [
                per_seed["baseline"][str(seed)][metric] for seed in SEEDS
            ]
            structured_values = [
                per_seed["structured"][str(seed)][metric] for seed in SEEDS
            ]
            deltas = [
                baseline - structured
                for baseline, structured in zip(baseline_values, structured_values)
            ]

            summary_by_metric[metric] = {
                "baseline": summarize(baseline_values),
                "structured": summarize(structured_values),
                "delta": summarize(deltas),
            }

        results["scales"][scale] = {
            "per_seed": per_seed,
            "summary": summary_by_metric,
        }

    results_path = out_dir / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"wrote: {results_path}")
    print("metric       scale  baseline mean +/- std  structured mean +/- std  delta")
    print("------       -----  ---------------------  -----------------------  -----")
    for scale in SCALES:
        for metric in ("final_val", "min_val", "final", "last100"):
            item = results["scales"][scale]["summary"][metric]
            print(
                f"{metric:<12} {scale:<5} "
                f"{item['baseline']['mean']:>8.4f} +/- {item['baseline']['std']:.4f}    "
                f"{item['structured']['mean']:>8.4f} +/- {item['structured']['std']:.4f}    "
                f"{item['delta']['mean']:>7.4f}"
            )


if __name__ == "__main__":
    main()
