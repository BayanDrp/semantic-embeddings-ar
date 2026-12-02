from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.evaluation import load_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Print evaluation results")
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--results", default=None, help="results json path")
    args = parser.parse_args()

    cfg = load(args.config) if args.config else load()

    results_path = Path(args.results) if args.results else Path(cfg.output_dir) / "results.json"
    if not results_path.is_absolute():
        results_path = ROOT / results_path

    if not results_path.exists():
        raise SystemExit(
            "results not found. Run first:\n"
            "  python3 scripts/probe.py"
        )

    results = load_results(results_path)
    curves = results["curves"]
    ablation = results["ablation"]

    print("metric        baseline   structured   delta")
    print("------        --------   ----------   -----")
    for key in ("final", "last50", "last100", "min"):
        baseline = curves["baseline"][key]
        structured = curves["structured"][key]
        delta = curves["delta"][key]
        print(f"{key:<13} {baseline:>8.4f}   {structured:>10.4f}   {delta:>6.4f}")

    print()
    print(f"ablation delta: {ablation['delta']:.4f}")
    print(f"prefix ok:      {results.get('prefix_integrity', {}).get('ok')}")


if __name__ == "__main__":
    main()
