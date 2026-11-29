from src.features import (
    ARCH_B_DIMS,
    analyze_sentence,
    features_for_word,
    normalize_text,
    tokenize,
)


def test_kataba_maps_to_past() -> None:
    vector = features_for_word("كتب")
    assert len(vector) == ARCH_B_DIMS
    assert vector[0] == 1
    assert vector[1:4] == [0, 0, 0]


def test_yaktubu_maps_to_present() -> None:
    vector = features_for_word("يكتب")
    assert vector[1] == 1
    assert vector[0] == 0
    assert vector[2] == 0


def test_sayaktubu_maps_to_future_through_sa_fut() -> None:
    vector = features_for_word("سيكتب")
    assert vector[2] == 1
    assert vector[0] == 0
    assert vector[1] == 0


def test_diacritics_are_stripped() -> None:
    raw = "اِ۬لْحَمْدُ"
    normalized = normalize_text(raw)
    assert normalized == "الحمد"
    assert "ِ" not in normalized
    assert "ْ" not in normalized
    assert "ُ" not in normalized


def test_sentence_returns_token_feature_pairs() -> None:
    pairs = analyze_sentence("كتب الولد الكتاب")
    assert len(pairs) == 3
    assert pairs[0][0] == "كتب"
    assert pairs[0][1][0] == 1
    assert all(len(vector) == ARCH_B_DIMS for _, vector in pairs)


def test_tokenize_uses_normalized_text() -> None:
    assert tokenize("سوفَ يكتبونَ") == ["سوف", "يكتبون"]
