from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Return the repository root, regardless of the current working directory."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    arch: str = "B"
    fixed_dims: int = 10
    vocab_size: int = 4096

    d_model: int = 256
    n_layers: int = 4
    nhead: int = 4
    d_ffn: int = 1024
    ctx: int = 128
    dropout: float = 0.1

    seed: int = 42
    device: str = "auto"

    max_steps: int = 1000
    batch_size: int = 32
    lr: float = 0.0003
    weight_decay: float = 0.01
    warmup_steps: int = 100
    scheduler: str = "cosine"

    data_cache: Path = Path("data/processed/cache.npz")
    output_dir: Path = Path("outputs")

    def __post_init__(self) -> None:
        expected_dims = {"A": 2, "B": 10}.get(self.arch)
        if expected_dims is None:
            raise ValueError(f"unknown arch {self.arch!r}, expected A or B")

        if self.fixed_dims != expected_dims:
            raise ValueError(
                f"arch {self.arch} needs fixed_dims={expected_dims}, "
                f"got {self.fixed_dims}"
            )

        if self.d_model <= self.fixed_dims:
            raise ValueError("d_model must be greater than fixed_dims")

        if self.nhead <= 0 or self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")

        for name in ("vocab_size", "d_model", "n_layers", "ctx", "max_steps", "batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        if self.d_ffn <= 0:
            raise ValueError("d_ffn must be positive")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if self.lr <= 0:
            raise ValueError("lr must be positive")

        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non negative")

        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non negative")

        if self.scheduler not in {"cosine", "linear", "constant"}:
            raise ValueError(f"unknown scheduler {self.scheduler!r}")

        if self.device != "auto" and not (
            self.device == "cpu"
            or self.device == "mps"
            or self.device.startswith("cuda")
        ):
            raise ValueError(f"unknown device {self.device!r}")

    @property
    def learned_dims(self) -> int:
        return self.d_model - self.fixed_dims

    def to_dict(self) -> dict[str, Any]:
        """Return plain values for logging."""
        out: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            out[key] = str(value) if isinstance(value, Path) else value
        return out

    def ensure_dirs(self) -> None:
        """Create output and cache directories when a run starts."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "curves").mkdir(parents=True, exist_ok=True)
        Path(self.data_cache).parent.mkdir(parents=True, exist_ok=True)


_ALIASES = {
    "n_heads": "nhead",
    "d_ff": "d_ffn",
}


def load(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load a YAML config and resolve relative paths from the repo root."""
    root = project_root()

    if path is None:
        cfg_path = root / "configs" / "small.yaml"
    else:
        cfg_path = Path(path)
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = root / cfg_path

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping, got {type(raw).__name__}")

    data = {_ALIASES.get(key, key): value for key, value in raw.items()}
    data.update(overrides)

    if "arch" in data and isinstance(data["arch"], str):
        data["arch"] = data["arch"].upper()

    if "fixed_dims" not in data and "arch" in data:
        data["fixed_dims"] = {"A": 2, "B": 10}[data["arch"]]

    valid_fields = set(Config.__dataclass_fields__)
    unknown = set(data) - valid_fields
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    for key in ("data_cache", "output_dir"):
        if key in data:
            value = Path(data[key])
            if not value.is_absolute():
                value = root / value
            data[key] = value

    return Config(**data)
