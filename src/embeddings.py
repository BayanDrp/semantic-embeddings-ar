from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class FeatureSchema:
    """Fixed dimension layout for the supported embedding architectures."""

    A = {
        "fixed_dims": 2,
        "names": ["time", "definiteness"],
    }
    B = {
        "fixed_dims": 10,
        "names": [
            "past",
            "present",
            "future",
            "imperative",
            "definite",
            "indefinite",
            "construct",
            "masculine",
            "feminine",
            "is_verb",
        ],
    }

    @classmethod
    def validate(cls, arch: str) -> str:
        value = arch.upper()
        if value not in {"A", "B"}:
            raise ValueError(f"unknown arch {arch!r}, expected A or B")
        return value

    @classmethod
    def fixed_dims(cls, arch: str) -> int:
        return int(cls.__dict__[cls.validate(arch)]["fixed_dims"])

    @classmethod
    def names(cls, arch: str) -> list[str]:
        return list(cls.__dict__[cls.validate(arch)]["names"])


def structured_prefix(
    feat: Any,
    arch: str = "B",
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build the fixed, non learned prefix from cached feature ids.

    For arch B the cache already contains the 10 one hot dimensions.
    For arch A the 2 scalar dimensions are derived from the B layout.
    """
    arch = FeatureSchema.validate(arch)
    values = torch.as_tensor(feat, dtype=dtype)
    if device is not None:
        values = values.to(device)
    values = values.detach()

    if arch == "B":
        if values.shape[-1] < 10:
            raise ValueError(f"arch B needs at least 10 feature dims, got {values.shape[-1]}")
        return values[..., :10]

    if values.shape[-1] < 6:
        raise ValueError(f"arch A needs at least 6 feature dims, got {values.shape[-1]}")

    time = -values[..., 0] + values[..., 2] + 2.0 * values[..., 3]
    definiteness = values[..., 4] - values[..., 5]
    return torch.stack([time, definiteness], dim=-1)


class StructuredEmbedding(nn.Module):
    """Embedding whose first dimensions have fixed human meaning."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        arch: str = "B",
        scale: float = 2.0,
    ) -> None:
        super().__init__()
        arch = FeatureSchema.validate(arch)
        fixed = FeatureSchema.fixed_dims(arch)
        learned = d_model - fixed

        if learned <= 0:
            raise ValueError("d_model must be larger than the fixed prefix")

        self.arch = arch
        self.d_model = d_model
        self.fixed_dims = fixed
        self.learned_dims = learned
        self.scale = float(scale)

        self.token = nn.Embedding(vocab_size, learned)
        self.norm = nn.LayerNorm(learned)

    def _learned(self, input_ids: Tensor) -> Tensor:
        return self.norm(self.token(input_ids))

    def forward(self, input_ids: Tensor, feat: Any) -> Tensor:
        prefix = structured_prefix(feat, self.arch, device=input_ids.device)
        return torch.cat([self.scale * prefix, self._learned(input_ids)], dim=-1)

    def ablated(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        """Same embedding with the fixed prefix zeroed out."""
        prefix = torch.zeros(
            (*input_ids.shape, self.fixed_dims),
            dtype=torch.float32,
            device=input_ids.device,
        )
        return torch.cat([prefix, self._learned(input_ids)], dim=-1)


class BaselineEmbedding(nn.Module):
    """Normal learnable embedding with the same interface as StructuredEmbedding."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.fixed_dims = 0
        self.learned_dims = d_model
        self.arch = "none"
        self.scale = 0.0
        self.token = nn.Embedding(vocab_size, d_model)

    def forward(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        return self.token(input_ids)

    def ablated(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        return self.token(input_ids)


class BaselineLNEmbedding(nn.Module):
    """Baseline with LayerNorm over all learned embedding dimensions."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.fixed_dims = 0
        self.learned_dims = d_model
        self.arch = "none"
        self.scale = 0.0
        self.token = nn.Embedding(vocab_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        return self.norm(self.token(input_ids))

    def ablated(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        return self.norm(self.token(input_ids))


class LearnedControlEmbedding(nn.Module):
    """Architecture matched control with 10 learned dims in the prefix slot.

    The first 10 dims are learned, not morphological, but receive the same
    scale, LayerNorm scope, position scope, and dropout scope as Structured.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        control_dims: int = 10,
        scale: float = 2.0,
    ) -> None:
        super().__init__()

        learned = d_model - control_dims
        if learned <= 0:
            raise ValueError("d_model must be larger than control_dims")

        self.d_model = d_model
        self.fixed_dims = control_dims
        self.learned_dims = learned
        self.arch = "learned_control"
        self.scale = float(scale)

        self.control = nn.Embedding(vocab_size, control_dims)
        self.token = nn.Embedding(vocab_size, learned)
        self.norm = nn.LayerNorm(learned)

    def _learned(self, input_ids: Tensor) -> Tensor:
        return self.norm(self.token(input_ids))

    def forward(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        control = self.scale * self.control(input_ids)
        return torch.cat([control, self._learned(input_ids)], dim=-1)

    def ablated(self, input_ids: Tensor, feat: Any | None = None) -> Tensor:
        control = torch.zeros(
            (*input_ids.shape, self.fixed_dims),
            dtype=torch.float32,
            device=input_ids.device,
        )
        return torch.cat([control, self._learned(input_ids)], dim=-1)


def build_embedding(
    mode: str,
    vocab_size: int,
    d_model: int,
    arch: str = "B",
    scale: float = 2.0,
) -> nn.Module:
    """Factory used by train.py and probe.py."""
    value = mode.lower().replace("_", "-")

    if value == "baseline":
        return BaselineEmbedding(vocab_size, d_model)
    if value == "baseline-ln":
        return BaselineLNEmbedding(vocab_size, d_model)
    if value == "learned-control":
        return LearnedControlEmbedding(vocab_size, d_model, control_dims=10, scale=scale)
    if value == "structured":
        return StructuredEmbedding(vocab_size, d_model, arch=arch, scale=scale)

    raise ValueError(
        f"unknown embedding mode {mode!r}, expected baseline, baseline_ln, "
        "learned_control, or structured"
    )
