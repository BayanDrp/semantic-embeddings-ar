import numpy as np

from src.dataset import make_loaders, strict_eval_loaders, write_cache


def test_validation_split_is_token_separated(tmp_path) -> None:
    cache = tmp_path / "cache.npz"
    n = 500
    ctx = 16
    rng = np.random.default_rng(0)

    write_cache(
        cache,
        input_ids=rng.integers(0, 100, size=n, dtype=np.int32),
        feat=np.zeros((n, 10), dtype=np.int16),
        word_start=np.ones(n, dtype=np.uint8),
    )

    train_loader, val_loader = make_loaders(
        cache,
        ctx=ctx,
        batch_size=8,
        val_fraction=0.1,
        seed=1,
    )

    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset

    assert train_dataset.start == 0
    assert val_dataset.start == train_dataset.end
    assert val_dataset.end == n
    assert len(train_dataset) + len(val_dataset) == n - 2 * ctx
    assert len(val_dataset) > 0


def test_strict_eval_groups_are_token_separated(tmp_path) -> None:
    cache = tmp_path / "cache.npz"
    n = 5000
    ctx = 16
    rng = np.random.default_rng(0)

    write_cache(
        cache,
        input_ids=rng.integers(0, 100, size=n, dtype=np.int32),
        feat=np.zeros((n, 10), dtype=np.int16),
        word_start=np.ones(n, dtype=np.uint8),
    )

    groups = strict_eval_loaders(
        cache,
        ctx=ctx,
        batch_size=8,
        val_fraction=0.2,
        seed=1,
        val_loss_batches=2,
        probe_train_batches=2,
        probe_eval_batches=2,
        ablation_batches=2,
    )

    names = ("val_loss", "probe_train", "probe_eval", "ablation")
    for first, second in zip(names, names[1:]):
        assert groups[first].dataset.end <= groups[second].dataset.start
