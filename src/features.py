from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable
import unicodedata

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.tokenizers.word import simple_word_tokenize
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (
    normalize_alef_ar,
    normalize_alef_maksura_ar,
    normalize_teh_marbuta_ar,
    normalize_unicode,
)

ARCH_B_DIMS = 10

FUTURE_MARKERS = {
    "sa_fut",
    "Ha_fut",
    "laHa_emphfut",
    "laHa_rcfut",
}


@lru_cache(maxsize=1)
def _disambiguator() -> MLEDisambiguator:
    return MLEDisambiguator.pretrained()


def normalize_text(text: str) -> str:
    """Strip diacritics and unify Arabic character variants."""
    value = normalize_unicode(text)
    value = normalize_alef_ar(value)
    value = normalize_alef_maksura_ar(value)
    value = normalize_teh_marbuta_ar(value)
    value = dediac_ar(value)
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    return simple_word_tokenize(normalize_text(text))


def features_from_analysis(analysis: dict[str, Any]) -> list[int]:
    """Map one CamelTools analysis to the 10 fixed dimensions of arch B."""
    vector = [0] * ARCH_B_DIMS

    aspect = analysis.get("asp")
    prc1 = analysis.get("prc1")

    if prc1 in FUTURE_MARKERS:
        vector[2] = 1
    elif aspect == "p":
        vector[0] = 1
    elif aspect == "i":
        vector[1] = 1
    elif aspect == "c":
        vector[3] = 1

    state = analysis.get("stt")
    if state == "d":
        vector[4] = 1
    elif state == "i":
        vector[5] = 1
    elif state == "c":
        vector[6] = 1

    gender = analysis.get("gen")
    if gender == "m":
        vector[7] = 1
    elif gender == "f":
        vector[8] = 1

    pos = analysis.get("pos", "")
    vector[9] = 1 if str(pos).startswith("verb") else -1

    return vector


def analyze_sentence(sentence: str) -> list[tuple[str, list[int]]]:
    """Return (token, feature vector) pairs for one sentence."""
    tokens = tokenize(sentence)
    if not tokens:
        return []

    disambiguated = _disambiguator().disambiguate(tokens)
    output: list[tuple[str, list[int]]] = []

    for token, word in zip(tokens, disambiguated):
        analyses = getattr(word, "analyses", None)
        if analyses:
            analysis = analyses[0].analysis
        else:
            analysis = {}
        output.append((token, features_from_analysis(analysis)))

    return output


def features_for_word(word: str) -> list[int]:
    """Convenience helper for tests and probes on a single word."""
    pairs = analyze_sentence(word)
    if not pairs:
        return [0] * ARCH_B_DIMS
    return pairs[0][1]


def iter_sentences(lines: Iterable[str]) -> Iterable[str]:
    """Yield stripped, non empty lines."""
    for line in lines:
        stripped = line.strip()
        if stripped:
            yield stripped
