from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from src.config import Config
from src.embeddings import BaselineEmbedding, StructuredEmbedding, build_embedding


class TransformerBlock(nn.Module):
    """Pre LayerNorm Transformer block with causal attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ffn: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        h = self.ln1(x)
        attended, _ = self.attn(
            h,
            h,
            h,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = x + attended
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """Small GPT that accepts baseline or structured embeddings."""

    def __init__(self, cfg: Config, mode: str = "structured") -> None:
        super().__init__()

        self.cfg = cfg
        self.mode = mode
        self.emb = build_embedding(
            mode=mode,
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            arch=cfg.arch,
        )

        self.pos = nn.Embedding(cfg.ctx, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            TransformerBlock(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                d_ffn=cfg.d_ffn,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        )

        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        mask = torch.triu(
            torch.ones(cfg.ctx, cfg.ctx, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def _embed(
        self,
        input_ids: Tensor,
        feat: Any | None,
        ablate: bool,
    ) -> Tensor:
        _, time = input_ids.shape

        if time > self.cfg.ctx:
            raise ValueError(f"sequence length {time} exceeds ctx {self.cfg.ctx}")

        positions = torch.arange(time, device=input_ids.device).unsqueeze(0)

        if ablate and hasattr(self.emb, "ablated"):
            embedded = self.emb.ablated(input_ids, feat)
        else:
            embedded = self.emb(input_ids, feat)

        fixed = int(getattr(self.emb, "fixed_dims", 0))
        pos = self.pos(positions)

        if fixed > 0:
            prefix = embedded[..., :fixed]
            learned = embedded[..., fixed:]
            learned = self.emb_drop(learned + pos[..., fixed:])
            return torch.cat([prefix, learned], dim=-1)

        return self.emb_drop(embedded + pos)

    def _forward(
        self,
        input_ids: Tensor,
        feat: Any | None,
        ablate: bool,
        return_hidden: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = self._embed(input_ids, feat, ablate)
        time = x.shape[1]

        mask = self.causal_mask[:time, :time]
        for block in self.blocks:
            x = block(x, mask)

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        if return_hidden:
            return logits, hidden
        return logits

    def forward(
        self,
        input_ids: Tensor,
        feat: Any | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        return self._forward(input_ids, feat, ablate=False, return_hidden=return_hidden)

    def ablated(
        self,
        input_ids: Tensor,
        feat: Any | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Forward pass with the fixed embedding prefix zeroed out."""
        return self._forward(input_ids, feat, ablate=True, return_hidden=return_hidden)


def build_model(cfg: Config, mode: str = "structured") -> TinyGPT:
    """Factory used by training and evaluation scripts."""
    return TinyGPT(cfg, mode=mode)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def get_embedding(model: TinyGPT) -> nn.Module:
    return model.emb
