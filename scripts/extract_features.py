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

from src.config import load
from src.features import ARCH_B_DIMS, analyze_sentence, iter_sentences


def shard_paths(raw_dir: Path) -> list[Path]:
    shards_dir = raw_dir / "arwiki_books_shards" / "content" / "sharded"
    paths = sorted(shards_dir.glob("wiki_books_training_*.txt"))
    if not paths:
        raise FileNotFoundError(f"no training shards found in {shards_dir}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Arabic morphology features")
    parser.add_argument("--config", default=None, help="path to YAML config")
    parser.add_argument("--arch", default=None, help="feature architecture, currently B only")
    parser.add_argument("--raw-dir", default=None, help="directory with downloaded txt shards")
    parser.add_argument("--output", default=None, help="output npz path")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many words")
    args = parser.parse_args()

    cfg = load(args.config) if args.config else load()

    arch = (args.arch or cfg.arch).upper()
    if arch != "B":
        raise ValueError("only arch B is implemented in this extractor")

    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / "data" / "raw"
    output = Path(args.output) if args.output else Path(cfg.data_cache)
    if not output.is_absolute():
        output = ROOT / output

    paths = shard_paths(raw_dir)

    ids: array[int] = array("i")
    feats: array[int] = array("h")
    word_start: array[int] = array("B")
    vocab: dict[str, int] = {}

    started = time.perf_counter()
    total = 0

    print(f"arch: {arch}")
    print(f"files: {len(paths)}")
    print(f"output: {output}")

    for path in paths:
        print(f"reading {path.name}")
        with path.open("r", encoding="utf-8") as handle:
            for line in iter_sentences(handle):
                for token, vector in analyze_sentence(line):
                    if token not in vocab:
                        vocab[token] = len(vocab)

                    ids.append(vocab[token])
                    feats.extend(vector)
                    word_start.append(1)
                    total += 1

                    if args.limit is not None and total >= args.limit:
                        break

                if args.limit is not None and total >= args.limit:
                    break

        if args.limit is not None and total >= args.limit:
            break

    elapsed = time.perf_counter() - started

    id_array = np.frombuffer(ids, dtype=np.int32)
    feat_array = np.frombuffer(feats, dtype=np.int16).reshape(-1, ARCH_B_DIMS)
    start_array = np.frombuffer(word_start, dtype=np.uint8)

    if len(vocab) == 0:
        width = 1
    else:
        width = max(len(word) for word in vocab)
    vocab_array = np.array(list(vocab.keys()), dtype=f"U{width}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        input_ids=id_array,
        feat=feat_array,
        word_start=start_array,
        vocab=vocab_array,
    )

    rate = total / elapsed if elapsed > 0 else 0.0
    print(f"wrote {total:,} tokens and {len(vocab):,} vocabulary entries")
    print(f"time: {elapsed:.1f}s, speed: {rate:.0f} words/s")


if __name__ == "__main__":
    main()
