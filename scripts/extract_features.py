from __future__ import annotations

import argparse
import sys
import time
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import dataset, features, tokenizer as tokenizer_module
from src.config import load


def shard_paths(raw_dir: Path) -> list[Path]:
    shards_dir = raw_dir / "arwiki_books_shards" / "content" / "sharded"
    paths = sorted(shards_dir.glob("wiki_books_training_*.txt"))
    if not paths:
        raise FileNotFoundError(f"no training shards found in {shards_dir}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Arabic features using an existing BPE tokenizer",
    )
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--arch", default=None, help="feature architecture, currently B only")
    parser.add_argument("--raw-dir", default=None, help="directory with downloaded txt shards")
    parser.add_argument("--output", default=None, help="output npz path")
    parser.add_argument("--tokenizer", default=None, help="path to existing tokenizer json")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many words")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")

    cfg = load(args.config) if args.config else load()

    arch = (args.arch or cfg.arch).upper()
    if arch != "B":
        raise ValueError("only arch B is implemented in this extractor")

    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / "data" / "raw"
    output = Path(args.output) if args.output else Path(cfg.data_cache)
    if not output.is_absolute():
        output = ROOT / output

    tokenizer_path = (
        Path(args.tokenizer)
        if args.tokenizer
        else ROOT / "data" / "processed" / "tokenizer.json"
    )
    if not tokenizer_path.is_absolute():
        tokenizer_path = ROOT / tokenizer_path

    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_path}. "
            "Train it outside this script, then pass it with --tokenizer"
        )

    paths = shard_paths(raw_dir)
    started = time.perf_counter()

    print(f"arch: {arch}")
    print(f"files: {len(paths)}")
    print(f"output: {output}")

    print(f"loading tokenizer: {tokenizer_path}")
    tok = tokenizer_module.load(tokenizer_path)
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    print(f"tokenizer vocab size: {vocab_size}")

    ids: array[int] = array("i")
    feats: array[int] = array("h")
    word_start: array[int] = array("B")
    words_seen = 0

    for path in paths:
        print(f"reading {path.name}")
        with path.open("r", encoding="utf-8") as handle:
            for line in features.iter_sentences(handle):
                for word, vector in features.analyze_sentence(line):
                    subword_ids = tokenizer_module.encode_word(tok, word)
                    ids.extend(subword_ids)
                    word_start.append(1)
                    word_start.extend([0] * (len(subword_ids) - 1))

                    for _ in subword_ids:
                        feats.extend(vector)

                    words_seen += 1
                    if args.limit is not None and words_seen >= args.limit:
                        break

                if args.limit is not None and words_seen >= args.limit:
                    break

        if args.limit is not None and words_seen >= args.limit:
            break

    elapsed = time.perf_counter() - started

    feat_array = np.frombuffer(feats, dtype=np.int16).reshape(-1, features.ARCH_B_DIMS)
    vocab = tokenizer_module.id_to_token_list(tok, vocab_size)

    dataset.write_cache(
        output,
        input_ids=np.frombuffer(ids, dtype=np.int32),
        feat=feat_array,
        word_start=np.frombuffer(word_start, dtype=np.uint8),
        vocab=vocab,
    )

    rate = words_seen / elapsed if elapsed > 0 else 0.0
    print(f"wrote {words_seen:,} words and {len(ids):,} subword positions")
    print(f"time: {elapsed:.1f}s, speed: {rate:.0f} words/s")

    if args.limit is not None and words_seen < args.limit:
        print(
            f"warning: requested {args.limit:,} words but only "
            f"{words_seen:,} were available"
        )


if __name__ == "__main__":
    main()
