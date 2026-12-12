from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load
from src.dataset import make_loader
from src.evaluation import ablation_losses, compare_curves, prefix_integrity, write_results
from src.model import build_model
from src.training import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe the trained structured model")
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--batches", type=int, default=3, help="batches for ablation")
    parser.add_argument("--output", default=None, help="results json path")
    parser.add_argument("--checkpoint", default=None, help="structured checkpoint path")
    parser.add_argument("--baseline-curve", default=None, help="baseline curve json path")
    parser.add_argument("--structured-curve", default=None, help="structured curve json path")
    args = parser.parse_args()

    if args.batches <= 0:
        parser.error("--batches must be a positive integer")

    cfg = load(args.config) if args.config else load()
    cfg = replace(cfg, device="cpu")

    output = Path(args.output) if args.output else Path(cfg.output_dir) / "results.json"
    if not output.is_absolute():
        output = ROOT / output

    def resolve(value: str | None, default: Path) -> Path:
        path = Path(value) if value else default
        return path if path.is_absolute() else ROOT / path

    checkpoint_path = resolve(
        args.checkpoint,
        Path(cfg.output_dir) / "checkpoints" / "structured_final.pt",
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    baseline_curve = resolve(
        args.baseline_curve,
        Path(cfg.output_dir) / "curves" / "baseline_curve.json",
    )
    structured_curve = resolve(
        args.structured_curve,
        Path(cfg.output_dir) / "curves" / "structured_curve.json",
    )
    if not baseline_curve.exists() or not structured_curve.exists():
        raise FileNotFoundError("train both baseline and structured before probing")

    device = resolve_device(cfg)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = build_model(cfg, mode="structured")
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    loader = make_loader(
        Path(cfg.data_cache),
        cfg.ctx,
        cfg.batch_size,
        shuffle=False,
    )

    ablations: list[dict[str, float]] = []
    integrity: dict = {}

    for index, batch in enumerate(loader):
        batch = {key: value.to(device) for key, value in batch.items()}
        ablations.append(ablation_losses(model, batch))
        if index == 0:
            integrity = prefix_integrity(model, batch)
        if index + 1 >= args.batches:
            break

    mean_normal = sum(item["normal"] for item in ablations) / len(ablations)
    mean_ablated = sum(item["ablated"] for item in ablations) / len(ablations)
    mean_delta = sum(item["delta"] for item in ablations) / len(ablations)

    results = {
        "mode": "structured",
        "batches": len(ablations),
        "prefix_integrity": integrity,
        "ablation": {
            "normal": mean_normal,
            "ablated": mean_ablated,
            "delta": mean_delta,
        },
        "curves": compare_curves(baseline_curve, structured_curve),
    }

    write_results(results, output)

    print(f"wrote: {output}")
    print(f"prefix ok: {integrity.get('ok')}")
    print(f"ablation delta: {mean_delta:.4f}")
    print(
        "final loss: "
        f"baseline {results['curves']['baseline']['final']:.4f}, "
        f"structured {results['curves']['structured']['final']:.4f}"
    )


if __name__ == "__main__":
    main()
