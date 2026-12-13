from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline or structured GPT")
    parser.add_argument(
        "--mode",
        choices=["baseline", "baseline_ln", "learned_control", "structured"],
        required=True,
    )
    parser.add_argument("--steps", type=int, default=None, help="override max_steps")
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument("--run-name", default=None, help="checkpoint and curve name")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be a positive integer")

    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be between 0 and 1")

    if args.eval_every <= 0:
        parser.error("--eval-every must be a positive integer")

    cfg = load(args.config) if args.config else load()
    if args.steps is not None:
        cfg = replace(cfg, max_steps=args.steps)

    train(
        cfg,
        mode=args.mode,
        seed=args.seed,
        run_name=args.run_name,
        val_fraction=args.val_fraction,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()
