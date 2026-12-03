import numpy as np

from src.dataset import make_loaders, write_cache


def test_validation_split_is_disjoint(tmp_path) -> None:
    cache = tmp_path / "cache.npz"
    n = 500
    rng = np.random.default_rng(0)

    write_cache(
        cache,
        input_ids=rng.integers(0, 100, size=n, dtype=np.int32),
        feat=np.zeros((n, 10), dtype=np.int16),
        word_start=np.ones(n, dtype=np.uint8),
    )

    train_loader, val_loader = make_loaders(
        cache,
        ctx=16,
        batch_size=8,
        val_fraction=0.1,
        seed=1,
    )

    train_indices = set(train_loader.dataset.indices)
    val_indices = set(val_loader.dataset.indices)

    assert train_indices.isdisjoint(val_indices)
    assert len(train_indices) + len(val_indices) == n - 16
    assert len(val_indices) > 0
