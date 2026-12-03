from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

CACHE_KEYS = ("input_ids", "feat", "word_start", "vocab")


def write_cache(
    path: Path,
    input_ids: Iterable[int],
    feat: Iterable[Iterable[int]],
    word_start: Iterable[int],
    vocab: Iterable[str] | None = None,
) -> None:
    """Write the final npz cache used by training."""
    ids_array = np.asarray(input_ids, dtype=np.int32)
    feat_array = np.asarray(feat, dtype=np.int16)
    start_array = np.asarray(word_start, dtype=np.uint8)

    if feat_array.ndim == 1:
        feat_array = feat_array.reshape(-1, 1)

    if not (len(ids_array) == len(feat_array) == len(start_array)):
        raise ValueError("input_ids, feat, and word_start must have the same length")

    payload: dict[str, Any] = {
        "input_ids": ids_array,
        "feat": feat_array,
        "word_start": start_array,
    }

    if vocab is not None:
        vocab_list = list(vocab)
        width = max((len(word) for word in vocab_list), default=1)
        payload["vocab"] = np.asarray(vocab_list, dtype=f"U{width}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_cache(path: Path) -> dict[str, np.ndarray]:
    """Load the npz cache. Returns only the known keys that exist."""
    with np.load(Path(path), allow_pickle=False) as data:
        return {key: data[key] for key in CACHE_KEYS if key in data.files}


class ArabicDataset(Dataset):
    """Sliding window dataset over cached token ids and fixed features."""

    def __init__(self, cache_path: Path, ctx: int) -> None:
        data = load_cache(cache_path)
        self.input_ids = torch.from_numpy(data["input_ids"].astype(np.int64))
        self.feat = torch.from_numpy(data["feat"].astype(np.float32))
        self.word_start = torch.from_numpy(data["word_start"].astype(np.bool_))
        self.ctx = ctx

        if len(self.input_ids) <= ctx:
            raise ValueError("cache is too short for the configured context")

    def __len__(self) -> int:
        return len(self.input_ids) - self.ctx

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index : index + self.ctx],
            "labels": self.input_ids[index + 1 : index + self.ctx + 1],
            "feat": self.feat[index : index + self.ctx],
            "word_start": self.word_start[index : index + self.ctx],
        }


def make_loader(
    cache_path: Path,
    ctx: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 0,
) -> DataLoader:
    dataset = ArabicDataset(cache_path, ctx)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
        generator=generator,
    )


def make_loaders(
    cache_path: Path,
    ctx: int,
    batch_size: int,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation loaders with a contiguous held out tail."""
    dataset = ArabicDataset(cache_path, ctx)
    total = len(dataset)

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    n_val = max(1, int(total * val_fraction))
    n_train = total - n_val
    if n_train <= 0:
        raise ValueError("validation split leaves no training windows")

    train_indices = list(range(0, n_train))
    val_indices = list(range(n_train, total))

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return train_loader, val_loader
