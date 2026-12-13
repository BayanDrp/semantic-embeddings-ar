import pytest
import torch

from src.embeddings import (
    BaselineEmbedding,
    BaselineLNEmbedding,
    FeatureSchema,
    LearnedControlEmbedding,
    StructuredEmbedding,
    build_embedding,
    structured_prefix,
)

BATCH = 2
TIME = 4
VOCAB = 100
D_MODEL = 256


def make_ids() -> torch.Tensor:
    return torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])


def make_feat() -> torch.Tensor:
    feat = torch.zeros(BATCH, TIME, 10)
    feat[0, 0, 0] = 1
    feat[0, 1, 2] = 1
    feat[1, 0, 4] = 1
    feat[1, 1, 7] = 1
    feat[..., 9] = 1
    return feat


def test_structured_output_shape() -> None:
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch="B")
    out = emb(make_ids(), make_feat())

    assert out.shape == (BATCH, TIME, D_MODEL)
    assert emb.fixed_dims == 10
    assert emb.learned_dims == 246


@pytest.mark.parametrize("arch,fixed", [("A", 2), ("B", 10)])
def test_fixed_dims(arch: str, fixed: int) -> None:
    assert FeatureSchema.fixed_dims(arch) == fixed
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch=arch)
    assert emb.fixed_dims == fixed


def test_token_change_does_not_change_prefix() -> None:
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch="B")
    ids = make_ids()
    changed = ids.clone()
    changed[0, 0] = 99

    out1 = emb(ids, make_feat())
    out2 = emb(changed, make_feat())

    assert torch.equal(out1[0, 0, :10], out2[0, 0, :10])


def test_feature_change_changes_prefix() -> None:
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch="B")
    feat = make_feat()
    changed = feat.clone()
    changed[0, 0] = 0
    changed[0, 0, 2] = 1

    out1 = emb(make_ids(), feat)
    out2 = emb(make_ids(), changed)

    assert not torch.equal(out1[0, 0, :10], out2[0, 0, :10])


def test_ablation_zeros_only_prefix() -> None:
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch="B")
    out = emb(make_ids(), make_feat())
    ablated = emb.ablated(make_ids(), make_feat())

    assert torch.count_nonzero(ablated[..., :10]) == 0
    assert torch.allclose(ablated[..., 10:], out[..., 10:], atol=1e-6)


def test_prefix_is_detached() -> None:
    feat = torch.zeros(1, 1, 10, requires_grad=True)
    prefix = structured_prefix(feat, "B")
    assert not prefix.requires_grad


def test_arch_a_derives_scalar_time() -> None:
    emb = StructuredEmbedding(VOCAB, D_MODEL, arch="A")
    out = emb(make_ids(), make_feat())

    assert out.shape == (BATCH, TIME, D_MODEL)
    assert out[0, 0, 0].item() == pytest.approx(-2.0)
    assert out[0, 1, 0].item() == pytest.approx(2.0)


def test_baseline_ignores_features() -> None:
    emb = BaselineEmbedding(VOCAB, D_MODEL)
    out = emb(make_ids(), make_feat())
    plain = emb(make_ids(), None)

    assert out.shape == (BATCH, TIME, D_MODEL)
    assert emb.fixed_dims == 0
    assert torch.equal(out, plain)


def test_control_embeddings() -> None:
    ids = make_ids()

    baseline_ln = BaselineLNEmbedding(VOCAB, D_MODEL)
    learned_control = LearnedControlEmbedding(VOCAB, D_MODEL, control_dims=10)

    baseline_ln_out = baseline_ln(ids)
    control_out = learned_control(ids)
    control_ablated = learned_control.ablated(ids)

    assert baseline_ln_out.shape == (BATCH, TIME, D_MODEL)
    assert baseline_ln.fixed_dims == 0
    assert learned_control.fixed_dims == 10
    assert control_out.shape == (BATCH, TIME, D_MODEL)
    assert torch.count_nonzero(control_ablated[..., :10]) == 0
    assert not torch.equal(control_out[..., :10], control_ablated[..., :10])


def test_factory_returns_expected_types() -> None:
    baseline = build_embedding("baseline", VOCAB, D_MODEL)
    baseline_ln = build_embedding("baseline_ln", VOCAB, D_MODEL)
    learned_control = build_embedding("learned_control", VOCAB, D_MODEL)
    structured = build_embedding("structured", VOCAB, D_MODEL, arch="B")

    assert isinstance(baseline, BaselineEmbedding)
    assert isinstance(baseline_ln, BaselineLNEmbedding)
    assert isinstance(learned_control, LearnedControlEmbedding)
    assert isinstance(structured, StructuredEmbedding)

    with pytest.raises(ValueError):
        build_embedding("unknown", VOCAB, D_MODEL)


def test_invalid_arch_and_short_feature_vector_raise() -> None:
    with pytest.raises(ValueError):
        FeatureSchema.validate("C")

    with pytest.raises(ValueError):
        structured_prefix(torch.zeros(1, 1, 5), "B")

    with pytest.raises(ValueError):
        structured_prefix(torch.zeros(1, 1, 3), "A")
