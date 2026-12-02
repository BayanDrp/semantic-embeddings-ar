from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import tokenizer as tk
from src.config import load
from src.features import features_for_word
from src.model import build_model, count_parameters


def main() -> None:
    cfg = load()
    torch.manual_seed(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    tokenizer_path = ROOT / "data" / "processed" / "tokenizer.json"
    if not tokenizer_path.exists():
        raise SystemExit(
            "Tokenizer not found. Run first:\n"
            "  python3 scripts/train_tokenizer.py"
        )

    tok = tk.load(tokenizer_path)
    model = build_model(cfg, mode="structured")
    model.to(device)
    model.eval()

    print(f"device: {device}")
    print(f"parameters: {count_parameters(model):,}")
    print("model is untrained, so predictions are random")

    word = "سيكتب"
    subword_ids = tk.encode_word(tok, word)
    feature = features_for_word(word)

    input_ids = torch.tensor([subword_ids], dtype=torch.long, device=device)
    feat = torch.tensor(
        [[feature for _ in subword_ids]],
        dtype=torch.float32,
        device=device,
    )

    print(f"word: {word}")
    print(f"subword ids: {subword_ids}")
    print(f"feature: {feature}")

    with torch.no_grad():
        logits = model(input_ids, feat)

    next_id = logits[0, -1].argmax().item()
    next_token = tk.decode(tok, [next_id])

    print(f"input_ids shape: {tuple(input_ids.shape)}")
    print(f"feat shape: {tuple(feat.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"predicted next id: {next_id}")
    print(f"predicted next token: {next_token}")


if __name__ == "__main__":
    main()
