# semantic-embeddings-ar

[![CI](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml/badge.svg)](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml)

A small experiment testing whether Arabic morphology can be forced into the first dimensions of a language model token embedding, and whether a trained model actually uses those dimensions.

## Verification

CI passes on `master`. The workflow installs Python dependencies and CamelTools data, runs a compile check, and runs the full test suite. Current test count is 25.

The final clean multi seed run is complete. It uses 3 seeds, 10,000 steps per mode, and a token separated validation split. See the Results section.

## Hypothesis

Normal GPT embeddings learn one vector per token. Their dimensions are unlabeled and entangled. Arabic morphology gives us clean, human readable signals such as tense, definiteness, gender, and verb status.

The question is:

> If we reserve fixed dimensions for those signals inside a small Arabic GPT, does language modeling loss improve, and do the trained models rely on those dimensions?

## Architecture

We use architecture B:

```text
256 dimensional embedding
= 10 fixed morphology dimensions + 246 learned dimensions

e = concat([2 * S, LayerNorm(W_tok(token_id))])
```

Rules:

- `S` is computed from cached morphology features and has no parameters.
- Token identity never touches the fixed dimensions.
- No LayerNorm or dropout is applied to `S`.
- In the first experiment there is no separate learned projection of features, so ablation is meaningful.
- The baseline uses a normal `nn.Embedding` with the same interface.

Fixed dimensions:

| Dims | Feature | Encoding |
|---|---|---|
| 0 to 3 | time | one hot: past, present, future, imperative |
| 4 to 6 | definiteness | one hot: definite, indefinite, construct |
| 7 to 8 | gender | one hot: masculine, feminine |
| 9 | is verb | plus 1 for verbs, minus 1 otherwise |

Root, pattern, voice, person, and case are not fixed dimensions. Root and pattern are too high cardinality. Voice was unreliable on undiacritized text in our tests.

Architecture A with 2 scalar fixed dims is available for smoke tests. Architecture C with 15 fixed dims is postponed.

## Data

We use plain text only.

Source:

```text
abedkhooli/arabic-bert-corpus
3 training shards, 60 MB, about 6.68M words
```

Files:

```text
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_0.txt
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_1.txt
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_2.txt
```

The corpus combines Arabic Wikipedia and books. It is MSA and suitable for CamelTools morphology.

Generated artifacts:

```text
data/processed/tokenizer.json    BPE tokenizer, vocab 4096
data/processed/cache.npz         token ids, fixed features, word starts, vocab
```

Cache shapes:

```text
input_ids  (10,193,730,)       int32
feat       (10,193,730, 10)    int16
word_start (10,193,730,)       uint8
vocab      (4096,)             unicode
```

## Processing pipeline

```text
txt shards
-> strip diacritics and normalize alef, maksura, and teh marbuta
-> word tokenize
-> CamelTools MLE disambiguation
-> 10 morphology ids per word
-> BPE encode words into subwords
-> repeat each word feature vector to all of its subwords
-> cache.npz
```

Using the MLE disambiguator is essential. Raw `Analyzer.analyze` often picks the wrong reading, for example `كتب` as the noun `كِتاب` instead of the verb.

## Model

Small GPT, about 5.25M parameters:

```text
vocab 4096
context 128
4 layers
4 heads
d_model 256
d_ffn 1024
pre LayerNorm Transformer blocks
causal self attention
```

Training:

```text
AdamW, lr 3e-4, weight decay 0.01
100 step warmup, then cosine decay
batch 32
held out validation tail of 10 percent
```

## Results

Lower loss is better.

### 1,000 steps

| Metric | baseline | structured | Improvement |
|---|---:|---:|---:|
| final loss | 6.4877 | 6.2680 | 0.2197 |
| last 50 average | 6.4515 | 6.3550 | 0.0965 |
| last 100 average | 6.4576 | 6.3489 | 0.1087 |
| minimum loss | 6.1307 | 6.0828 | 0.0479 |

### 10,000 steps

| Metric | baseline | structured | Improvement |
|---|---:|---:|---:|
| final loss | 5.3037 | 5.1693 | 0.1344 |
| last 50 average | 5.2999 | 5.0904 | 0.2095 |
| last 100 average | 5.2990 | 5.1074 | 0.1916 |
| minimum loss | 4.7907 | 4.6296 | 0.1611 |

### Multi seed validation, 10,000 steps, old window split

Three seeds per mode, each with a 10 percent held out validation tail. This run used the earlier window based split, where train and validation windows could share boundary tokens. Keep it as an early result, not the clean final validation.

| Metric | baseline mean +/- std | structured mean +/- std | Delta |
|---|---:|---:|---:|
| final train loss | 5.1614 +/- 0.2838 | 4.9642 +/- 0.2633 | 0.1972 |
| last 100 train average | 5.2821 +/- 0.0077 | 5.0799 +/- 0.0118 | 0.2022 |
| final validation loss | 5.3052 +/- 0.0074 | 5.0646 +/- 0.0247 | 0.2406 |
| minimum validation loss | 5.3036 +/- 0.0088 | 5.0630 +/- 0.0236 | 0.2405 |

The final single step is noisy. The late window and validation metrics are stable and clearly favor structured embeddings.

### Multi seed validation, 1,000 steps, fixed token split

This is the clean split. Tokens are separated first, then sliding windows are built inside each segment. Three seeds per mode.

| Metric | baseline mean +/- std | structured mean +/- std | Delta |
|---|---:|---:|---:|
| final train loss | 6.4163 +/- 0.0779 | 6.3359 +/- 0.0663 | 0.0803 |
| last 50 train average | 6.4257 +/- 0.0055 | 6.3369 +/- 0.0114 | 0.0888 |
| last 100 train average | 6.4365 +/- 0.0124 | 6.3477 +/- 0.0039 | 0.0888 |
| minimum train loss | 6.1761 +/- 0.0329 | 6.0913 +/- 0.0388 | 0.0848 |
| final validation loss | 6.6183 +/- 0.0264 | 6.5238 +/- 0.0082 | 0.0944 |

Structured still wins on every stable metric with the corrected split. The absolute numbers are higher because this is only 1,000 steps.

### Multi seed validation, 10,000 steps, fixed token split

This is the final clean run. Tokens are split before windows are built. Three seeds per mode, each with a 10 percent held out validation tail.

| Metric | baseline mean +/- std | structured mean +/- std | Delta |
|---|---:|---:|---:|
| final train loss | 5.2858 +/- 0.0180 | 5.0845 +/- 0.0161 | 0.2012 |
| last 50 train average | 5.2678 +/- 0.0058 | 5.0728 +/- 0.0119 | 0.1950 |
| last 100 train average | 5.2773 +/- 0.0156 | 5.0809 +/- 0.0230 | 0.1964 |
| minimum train loss | 4.7196 +/- 0.1563 | 4.5350 +/- 0.1623 | 0.1846 |
| final validation loss | 5.3191 +/- 0.0088 | 5.0876 +/- 0.0120 | 0.2315 |
| minimum validation loss | 5.3191 +/- 0.0088 | 5.0873 +/- 0.0123 | 0.2319 |

Structured wins on every metric. Standard deviations are small and both modes are stable. This is the result to cite.

### Scaling sweep, 5M to 60M

One seed, 10,000 steps per run, fixed token split, two T4 GPUs with DataParallel. This is a fixed token budget sweep, not a compute optimal scaling law.

| Scale | baseline params | structured params | baseline val | structured val | val delta |
|---|---:|---:|---:|---:|---:|
| 5M | 5,293,568 | 5,253,100 | 5.3242 | 5.0404 | 0.2838 |
| 15M | 13,846,528 | 13,806,316 | 4.8784 | 4.6326 | 0.2458 |
| 30M | 29,484,032 | 29,444,076 | 4.6067 | 4.3532 | 0.2535 |
| 60M | 63,098,368 | 63,058,924 | 4.4061 | 4.1641 | 0.2420 |

The structured advantage does not disappear at 60M. It stays between 0.24 and 0.28 validation loss across all four scales. The 60M model is likely undertrained on the current 10.2M token cache, so this should not be read as a capacity limit result.

### Ablation

Zeroing the fixed prefix on the final clean structured seed 1 checkpoint:

```text
normal loss:   2.7178
ablated loss:  3.3322
delta:        +0.6144
```

Group ablation, one group zeroed at a time:

```text
time delta:          0.0135
definiteness delta:  0.1607
gender delta:        0.1634
is verb delta:       0.0012
```

On these sampled batches, definiteness and gender matter more individually than time and is verb. This does not contradict the full ablation, because features can be redundant with token identity and with each other.

## Limitations

- This is one corpus, not a general claim about all Arabic.
- The model is small and trained for a limited number of steps.
- A probe on the fixed prefix is tautological, because the prefix is fixed by construction. Ablation is the honest test of use.
- Group ablation results depend on the sampled batches and should not be overread.
- The raw corpus is not committed and should not be redistributed.

## Related Work

Masbah, Ababou, and Mazroui (2024) proposed a morphological word embedding for Arabic, motivated by the limitations of conventional contextual and distributional embeddings in representing Arabic morphology.

Our work explores a related direction from a different perspective. Rather than proposing a general morphological word embedding, we investigate whether explicitly fixed and interpretable morphological dimensions within the token embedding layer can improve a small autoregressive language model.

Our approach combines 10 predefined morphological dimensions with 246 learned dimensions in a 256 dimensional embedding. We evaluate this design through language modeling loss comparisons and feature ablation.

**Reference:**

Masbah, A., Ababou, N., & Mazroui, A. (2024). *A Morphological Word Embedding for Arabic Language*. Procedia Computer Science, 244, 178-185. https://doi.org/10.1016/j.procs.2024.10.190

## How to reproduce

```bash


python3 -m pytest tests -q
python3 scripts/train_tokenizer.py
python3 scripts/extract_features.py
python3 scripts/train.py --mode baseline --steps 200
python3 scripts/train.py --mode structured --steps 200
python3 scripts/probe.py
python3 scripts/evaluate.py
```

For the full multi seed run, use a Kaggle GPU script with `enable_gpu` true and run both modes for seeds 1, 2, and 3 with 10,000 steps. After downloading the outputs:

```bash
python3 scripts/aggregate.py --output-dir outputs_final
```

For the scaling sweep:

```bash
python3 scripts/aggregate_scaling.py --output-dir outputs_scaling
```

## Outputs

```text
outputs/           1,000 step run
outputs_10000/     10,000 step single run
outputs_final/     3 seeds at 10,000 steps, held out validation
outputs_scaling/   5M to 60M scaling sweep, seed 42
```

These folders are ignored by git.

## Licensing note

The Arabic BERT Corpus metadata reports `copyright-authors`. Its sources are Arabic Wikipedia and Shamela texts. Wikipedia text is normally CC BY-SA 4.0 and GFDL. Shamela book editions may carry rights. This project uses the data locally for research and education, does not commit raw data, and does not redistribute corpus files.
