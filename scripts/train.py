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
    parser.add_argument("--mode", choices=["baseline", "structured"], required=True)
    parser.add_argument("--steps", type=int, default=None, help="override max_steps")
    parser.add_argument("--config", default=None, help="path to YAML config")
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be a positive integer")

    cfg = load(args.config) if args.config else load()
    if args.steps is not None:
        cfg = replace(cfg, max_steps=args.steps)

    train(cfg, mode=args.mode)


if __name__ == "__main__":
    main()
