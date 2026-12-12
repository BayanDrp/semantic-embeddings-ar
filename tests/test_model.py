from dataclasses import replace

import pytest
import torch

from src.config import Config, load
from src.embeddings import BaselineEmbedding, StructuredEmbedding, structured_prefix
from src.evaluation import prefix_integrity
from src.model import build_model, count_parameters, get_embedding


def small_config() -> Config:
    return Config(
        arch="B",
        fixed_dims=10,
        vocab_size=100,
        d_model=64,
        n_layers=2,
        nhead=4,
        d_ffn=128,
        ctx=16,
        dropout=0.0,
        seed=1,
        device="cpu",
        max_steps=10,
        batch_size=2,
        lr=0.001,
        weight_decay=0.0,
        warmup_steps=0,
        scheduler="constant",
    )


def make_batch(cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(cfg.seed)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    feat = torch.zeros(2, 8, 10)
    feat[..., 9] = 1
    return ids, feat


def test_structured_output_shape() -> None:
    cfg = small_config()
    model = build_model(cfg, mode="structured")
    ids, feat = make_batch(cfg)

    out = model(ids, feat)

    assert out.shape == (2, 8, cfg.vocab_size)


def test_return_hidden_shape() -> None:
    cfg = small_config()
    model = build_model(cfg, mode="structured")
    model.eval()
    ids, feat = make_batch(cfg)

    logits, hidden = model(ids, feat, return_hidden=True)

    assert logits.shape == (2, 8, cfg.vocab_size)
    assert hidden.shape == (2, 8, cfg.d_model)


def test_baseline_output_shape_and_ignores_feat() -> None:
    cfg = small_config()
    model = build_model(cfg, mode="baseline")
    ids, feat = make_batch(cfg)

    with_feat = model(ids, feat)
    without_feat = model(ids, None)

    assert with_feat.shape == (2, 8, cfg.vocab_size)
    assert torch.equal(with_feat, without_feat)


def test_causal_mask_hides_future_tokens() -> None:
    cfg = small_config()
    model = build_model(cfg, mode="structured")
    model.eval()

    ids, feat = make_batch(cfg)
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % cfg.vocab_size

    out1 = model(ids, feat)
    out2 = model(changed, feat)

    assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-6)


def test_context_limit_is_enforced() -> None:
    cfg = small_config()
    model = build_model(cfg, mode="structured")
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.ctx + 1))
    feat = torch.zeros(1, cfg.ctx + 1, 10)

    with pytest.raises(ValueError):
        model(ids, feat)


def test_factory_and_embedding_access() -> None:
    cfg = small_config()

    structured = build_model(cfg, mode="structured")
    baseline = build_model(cfg, mode="baseline")

    assert isinstance(get_embedding(structured), StructuredEmbedding)
    assert isinstance(get_embedding(baseline), BaselineEmbedding)

    with pytest.raises(ValueError):
        build_model(cfg, mode="unknown")


def test_fixed_prefix_ignores_position_and_dropout() -> None:
    cfg = replace(small_config(), dropout=0.5)
    model = build_model(cfg, mode="structured")
    model.train()

    ids, feat = make_batch(cfg)
    embedded = model._embed(ids, feat, ablate=False)
    expected = model.emb.scale * structured_prefix(
        feat,
        cfg.arch,
        device=ids.device,
    )

    assert torch.allclose(embedded[..., : cfg.fixed_dims], expected, atol=1e-6)

    ablated = model._embed(ids, feat, ablate=True)
    assert torch.count_nonzero(ablated[..., : cfg.fixed_dims]) == 0

    integrity = prefix_integrity(model, {"input_ids": ids, "feat": feat})
    assert integrity["ok"] is True


def test_real_config_parameter_count() -> None:
    cfg = load()
    model = build_model(cfg, mode="structured")
    total = count_parameters(model)

    assert 5_000_000 < total < 6_000_000
