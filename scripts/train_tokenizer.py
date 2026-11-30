from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import features
from src.config import load
from src.tokenizer import train


def shard_paths(raw_dir: Path) -> list[Path]:
    shards_dir = raw_dir / "arwiki_books_shards" / "content" / "sharded"
    paths = sorted(shards_dir.glob("wiki_books_training_*.txt"))
    if not paths:
        raise FileNotFoundError(f"no training shards found in {shards_dir}")
    return paths


def collect_sentences(paths: list[Path], limit: int | None) -> list[str]:
    sentences: list[str] = []
    words = 0

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in features.iter_sentences(handle):
                tokens = features.tokenize(line)
                if not tokens:
                    continue

                sentences.append(" ".join(tokens))
                words += len(tokens)

                if limit is not None and words >= limit:
                    return sentences

    return sentences


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer on normalized Arabic sentences",
    )
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--vocab-size", type=int, default=None, help="vocab size override")
    parser.add_argument("--min-frequency", type=int, default=2, help="min frequency")
    parser.add_argument("--output", default=None, help="output tokenizer path")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many words")
    args = parser.parse_args()

    if args.vocab_size is not None and args.vocab_size <= 0:
        parser.error("--vocab-size must be a positive integer")

    if args.min_frequency <= 0:
        parser.error("--min-frequency must be a positive integer")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")

    cfg = load(args.config) if args.config else load()
    vocab_size = args.vocab_size if args.vocab_size is not None else cfg.vocab_size

    output = Path(args.output) if args.output else ROOT / "data" / "processed" / "tokenizer.json"
    if not output.is_absolute():
        output = ROOT / output

    paths = shard_paths(ROOT / "data" / "raw")

    print(f"files: {len(paths)}")
    print(f"vocab size: {vocab_size}")
    print(f"output: {output}")

    sentences = collect_sentences(paths, args.limit)
    print(f"collected {len(sentences):,} normalized sentences")

    tok = train(
        sentences,
        vocab_size=vocab_size,
        out_path=output,
        min_frequency=args.min_frequency,
    )

    print(f"saved tokenizer with {tok.get_vocab_size(with_added_tokens=True):,} tokens")


if __name__ == "__main__":
    main()
