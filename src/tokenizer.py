from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def train(
    sentences: Iterable[str],
    vocab_size: int,
    out_path: Path,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a BPE tokenizer on normalized Arabic sentences."""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )

    tokenizer.train_from_iterator(sentences, trainer=trainer, length=None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load(path: Path) -> Tokenizer:
    """Load a trained tokenizer from disk."""
    return Tokenizer.from_file(str(path))


def encode_word(tokenizer: Tokenizer, word: str) -> list[int]:
    """Encode one word into subword ids, without special tokens."""
    ids = tokenizer.encode(word, add_special_tokens=False).ids
    return ids if ids else [UNK_ID]


def encode_words(
    tokenizer: Tokenizer,
    words: Iterable[str],
) -> tuple[list[int], list[int]]:
    """Encode words and mark the first subword of each word."""
    ids: list[int] = []
    word_start: list[int] = []

    for word in words:
        subword_ids = encode_word(tokenizer, word)
        ids.extend(subword_ids)
        word_start.append(1)
        word_start.extend([0] * (len(subword_ids) - 1))

    return ids, word_start


def decode(tokenizer: Tokenizer, ids: Iterable[int]) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=True)


def id_to_token_list(tokenizer: Tokenizer, vocab_size: int) -> list[str]:
    return [tokenizer.id_to_token(i) or "[UNK]" for i in range(vocab_size)]
