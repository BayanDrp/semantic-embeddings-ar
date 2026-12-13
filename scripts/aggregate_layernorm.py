from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONDITIONS = ("baseline", "baseline_ln", "learned_control", "structured")
SEEDS = (1, 2, 3)
METRICS = ("final_val", "last5_val", "min_val", "final", "last100")

COMPARISONS = {
    "ln_effect": ("baseline", "baseline_ln"),
    "control_effect": ("baseline", "learned_control"),
    "total_structured_effect": ("baseline", "structured"),
    "morphology_above_ln": ("baseline_ln", "structured"),
    "morphology_above_control": ("learned_control", "structured"),
}


def curve_metrics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload["history"]

    losses = [float(item["loss"]) for item in history]
    val_losses = [
        float(item["val_loss"])
        for item in history
        if item.get("val_loss") is not None
    ]

    if not losses or not val_losses:
        raise ValueError(f"incomplete curve: {path}")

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
    parser = argparse.ArgumentParser(description="Aggregate LayerNorm control results")
    parser.add_argument("--output-dir", default=None, help="control output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_ln_control"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    curves_dir = out_dir / "curves"
    results: dict[str, Any] = {
        "scale": "5m",
        "seeds": list(SEEDS),
        "conditions": {},
        "comparisons": {},
    }

    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    for condition in CONDITIONS:
        per_seed[condition] = {}
        for seed in SEEDS:
            path = curves_dir / f"{condition}_5m_s{seed}_curve.json"
            if not path.exists():
                raise FileNotFoundError(f"missing curve: {path}")
            per_seed[condition][str(seed)] = curve_metrics(path)

        results["conditions"][condition] = {
            metric: summarize(
                [per_seed[condition][str(seed)][metric] for seed in SEEDS]
            )
            for metric in METRICS
        }

    for name, (first, second) in COMPARISONS.items():
        results["comparisons"][name] = {
            metric: summarize(
                [
                    per_seed[first][str(seed)][metric]
                    - per_seed[second][str(seed)][metric]
                    for seed in SEEDS
                ]
            )
            for metric in METRICS
        }

    results["per_seed"] = per_seed

    results_path = ROOT / "results" / "layernorm_control_summary.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"wrote: {results_path}")
    print("condition         final_val mean +/- std")
    print("---------         ------------------------")
    for condition in CONDITIONS:
        item = results["conditions"][condition]["final_val"]
        std = item["std"] if item["std"] is not None else 0.0
        print(f"{condition:<17} {item['mean']:>8.4f} +/- {std:.4f}")

    print()
    print("comparison                       gain mean  95 CI")
    print("----------                       ---------  -----")
    for name in COMPARISONS:
        item = results["comparisons"][name]["final_val"]
        low = item["ci95_low"] if item["ci95_low"] is not None else 0.0
        high = item["ci95_high"] if item["ci95_high"] is not None else 0.0
        print(f"{name:<32} {item['mean']:>9.4f}  [{low:.4f}, {high:.4f}]")


if __name__ == "__main__":
    main()
