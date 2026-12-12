from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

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
        raise ValueError(
            "input_ids, feat, and word_start must have the same length"
        )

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
    """Sliding window dataset over a selected token segment."""

    def __init__(
        self,
        cache_path: Path,
        ctx: int,
        start: int = 0,
        end: int | None = None,
        data: dict[str, np.ndarray] | None = None,
    ) -> None:
        if ctx <= 0:
            raise ValueError("ctx must be positive")

        if data is None:
            data = load_cache(cache_path)

        required = ("input_ids", "feat", "word_start")
        if any(key not in data for key in required):
            raise ValueError(f"cache is missing one of {required}")

        ids = data["input_ids"]
        features = data["feat"]
        word_starts = data["word_start"]

        if not (len(ids) == len(features) == len(word_starts)):
            raise ValueError("Cache arrays must have the same length")

        if end is None:
            end = len(ids)

        if not 0 <= start < end <= len(ids):
            raise ValueError("Invalid token segment boundaries")

        self.input_ids = torch.from_numpy(
            ids[start:end].astype(np.int64)
        )
        self.feat = torch.from_numpy(
            features[start:end].astype(np.float32)
        )
        self.word_start = torch.from_numpy(
            word_starts[start:end].astype(np.bool_)
        )
        self.ctx = ctx
        self.start = start
        self.end = end
        self.total_tokens = len(ids)

        if len(self.input_ids) <= ctx:
            raise ValueError(
                "Token segment must contain more tokens than ctx"
            )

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
    """Split tokens first, then create independent sliding-window datasets."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    data = load_cache(cache_path)
    total_tokens = len(data["input_ids"])

    split = int(total_tokens * (1.0 - val_fraction))

    if split <= ctx:
        raise ValueError("Training token segment is too short for ctx")

    if total_tokens - split <= ctx:
        raise ValueError("Validation token segment is too short for ctx")

    train_dataset = ArabicDataset(
        cache_path,
        ctx,
        start=0,
        end=split,
        data=data,
    )

    val_dataset = ArabicDataset(
        cache_path,
        ctx,
        start=split,
        end=total_tokens,
        data=data,
    )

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


def strict_eval_loaders(
    cache_path: Path,
    ctx: int,
    batch_size: int,
    val_fraction: float = 0.1,
    seed: int = 0,
    num_workers: int = 0,
    val_loss_batches: int = 50,
    probe_train_batches: int = 10,
    probe_eval_batches: int = 10,
    ablation_batches: int = 20,
) -> dict[str, DataLoader]:
    """Build non overlapping token level groups inside the validation tail.

    Each group is separated by ctx windows, so no sliding window in one group
    shares tokens with a window in another group.
    """
    data = load_cache(cache_path)
    total_tokens = len(data["input_ids"])

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    split = int(total_tokens * (1.0 - val_fraction))
    val_tokens = total_tokens - split

    if split <= ctx or val_tokens <= ctx:
        raise ValueError("validation tail is too short for strict evaluation")

    gap = ctx
    cursor = 0
    loaders: dict[str, DataLoader] = {}

    def take(name: str, batches: int, shuffle: bool) -> None:
        nonlocal cursor

        window_start = cursor
        window_end = window_start + batches * batch_size

        if window_end + ctx > val_tokens:
            raise ValueError(f"not enough validation tokens for group {name}")

        start = split + window_start
        end = split + window_end + ctx

        dataset = ArabicDataset(
            cache_path,
            ctx,
            start=start,
            end=end,
            data=data,
        )

        generator = (
            torch.Generator().manual_seed(seed) if shuffle else None
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=False,
            generator=generator,
        )

        cursor = window_end + gap

    take("val_loss", val_loss_batches, shuffle=False)
    take("probe_train", probe_train_batches, shuffle=False)
    take("probe_eval", probe_eval_batches, shuffle=False)
    take("ablation", ablation_batches, shuffle=False)

    return loaders
