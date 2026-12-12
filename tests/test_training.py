from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.config import load
from src.dataset import make_loaders, write_cache
from src.model import build_model
from src.training import evaluate_loss, train


def tiny_cache(tmp_path: Path) -> Path:
    cache = tmp_path / "cache.npz"
    n = 300
    rng = np.random.default_rng(3)

    write_cache(
        cache,
        input_ids=rng.integers(0, 100, size=n, dtype=np.int32),
        feat=np.tile(np.array([[0, 0, 1, 0, 0, 0, 0, 1, 0, 1]], dtype=np.int16), (n, 1)),
        word_start=np.ones(n, dtype=np.uint8),
        vocab=[f"tok{i}" for i in range(100)],
    )
    return cache


def test_training_smoke_for_both_modes(tmp_path: Path) -> None:
    base = load()
    cfg = replace(
        base,
        data_cache=tiny_cache(tmp_path),
        output_dir=tmp_path / "outputs",
        ctx=16,
        batch_size=8,
        max_steps=2,
        device="cpu",
    )

    for mode in ("baseline", "structured"):
        name = f"{mode}_test"
        history = train(
            cfg,
            mode=mode,
            seed=7,
            run_name=name,
            val_fraction=0.1,
            eval_every=1,
        )

        assert len(history) == 2
        assert all("loss" in item for item in history)
        assert "val_loss" in history[-1]

        checkpoint_path = cfg.output_dir / "checkpoints" / f"{name}_final.pt"
        curve_path = cfg.output_dir / "curves" / f"{name}_curve.json"
        assert checkpoint_path.exists()
        assert curve_path.exists()

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["mode"] == mode
        assert checkpoint["seed"] == 7


def test_evaluate_loss_preserves_model_mode(tmp_path: Path) -> None:
    base = load()
    cfg = replace(
        base,
        data_cache=tiny_cache(tmp_path),
        output_dir=tmp_path / "outputs",
        ctx=16,
        batch_size=8,
        device="cpu",
    )

    model = build_model(cfg, mode="structured")
    model.eval()
    train_loader, _ = make_loaders(
        Path(cfg.data_cache),
        cfg.ctx,
        cfg.batch_size,
        val_fraction=0.1,
        seed=1,
    )

    value = evaluate_loss(
        model,
        train_loader,
        torch.device("cpu"),
        mode="structured",
        max_batches=1,
    )

    assert value >= 0.0
    assert not model.training
