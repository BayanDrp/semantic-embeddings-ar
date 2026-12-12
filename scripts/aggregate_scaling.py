from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCALES = ("5m", "15m", "30m", "60m")
SEED = 42


def curve_summary(path: Path) -> dict[str, float]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate scaling sweep results")
    parser.add_argument("--output-dir", default=None, help="scaling output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs_scaling"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    curves_dir = out_dir / "curves"
    results: dict[str, Any] = {"seed": SEED, "scales": {}}

    for scale in SCALES:
        baseline_path = curves_dir / f"baseline_{scale}_s{SEED}_curve.json"
        structured_path = curves_dir / f"structured_{scale}_s{SEED}_curve.json"

        if not baseline_path.exists() or not structured_path.exists():
            raise FileNotFoundError(f"missing curves for scale {scale}")

        baseline = curve_summary(baseline_path)
        structured = curve_summary(structured_path)
        deltas = {
            key: baseline[key] - structured[key]
            for key in baseline
            if key in structured
        }

        results["scales"][scale] = {
            "baseline": baseline,
            "structured": structured,
            "delta": deltas,
        }

    results_path = out_dir / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"wrote: {results_path}")
    print("scale  baseline_val  structured_val  val_delta")
    print("-----  ------------  --------------  ---------")
    for scale in SCALES:
        item = results["scales"][scale]
        print(
            f"{scale:<6} "
            f"{item['baseline']['final_val']:>12.4f}  "
            f"{item['structured']['final_val']:>14.4f}  "
            f"{item['delta']['final_val']:>9.4f}"
        )


if __name__ == "__main__":
    main()
