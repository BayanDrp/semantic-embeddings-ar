# semantic-embeddings-ar

[![CI](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml/badge.svg)](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml)

A small experiment testing whether Arabic morphology can be forced into the first dimensions of a language model token embedding, and whether a trained model actually uses those dimensions.

## Verification

CI passes on `master`. The workflow installs Python dependencies and CamelTools data, runs a compile check, and runs the test suite. Current test count is 27.

The current results use commit `8efc33f`, which includes the fixed morphology prefix and two GPU support through `DataParallel`.

## Hypothesis

Normal GPT embeddings learn one vector per token. Their dimensions are unlabeled and entangled. Arabic morphology gives us clean, human readable signals such as time, definiteness, gender, and verb status.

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
- LayerNorm is applied only to the learned part.
- Position embedding and dropout are applied only to the learned part.
- In the main experiment there is no learned feature projection, so ablation is meaningful.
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

The model is a small GPT with pre LayerNorm Transformer blocks, causal attention, learned positional embeddings, and a separate language model head.

The scaling sweep uses these sizes:

| Name | d_model | layers | heads | d_ffn | params baseline | params structured |
|---|---:|---:|---:|---:|---:|---:|
| 5M | 256 | 4 | 4 | 1024 | 5,293,568 | 5,253,100 |
| 15M | 384 | 6 | 6 | 1536 | 13,846,528 | 13,806,316 |
| 30M | 512 | 8 | 8 | 2048 | 29,484,032 | 29,444,076 |
| 60M | 768 | 8 | 12 | 3072 | 63,098,368 | 63,058,924 |

Training uses AdamW, gradient clipping, warmup, cosine decay, a 10 percent held out validation tail, and 10,000 steps per run.

## Results

Lower loss is better.

### Scaling sweep, 5M to 60M

One seed, 10,000 steps per run, fixed token split, two T4 GPUs with DataParallel. This is a fixed token budget sweep, not a compute optimal scaling law.

| Scale | baseline val | structured val | val delta |
|---|---:|---:|---:|
| 5M | 5.3242 | 5.0404 | 0.2838 |
| 15M | 4.8784 | 4.6326 | 0.2458 |
| 30M | 4.6067 | 4.3532 | 0.2535 |
| 60M | 4.4061 | 4.1641 | 0.2420 |

The structured advantage remained stable from 5M to 60M parameters, indicating that the benefit is not limited to the smallest model tested.

The 60M model is likely undertrained on the current 10.2M token cache, so this should not be read as a capacity limit result.

### Ablation, post fix

Using the 5M structured seed 42 checkpoint from the scaling sweep, averaged over 10 batches:

```text
normal loss:   2.7524
ablated loss:  4.9773
delta:        +2.2249
```

Prefix integrity check:

```text
max absolute error: 0.0
```

Group ablation, one group zeroed at a time:

```text
time delta:          0.0203
definiteness delta:  1.1278
gender delta:        0.3433
is verb delta:       0.0931
```

The full ablation is much larger than any single group ablation. Definiteness has the largest individual effect in these batches. Features can be redundant with token identity and with each other, so group results should not be overread.

### Historical note

Results produced before commit `529d790` are superseded by the prefix fix. Earlier tables from logs and older output folders should not be cited as final.

## Limitations

- This is one corpus, not a general claim about all Arabic.
- The models are small by modern LLM standards.
- The scaling sweep uses one seed, so it is a signal, not a strong statistical claim.
- The sweep uses a fixed token budget, not a compute optimal scaling law.
- The 60M model is likely undertrained on the current cache.
- There is no downstream Arabic task evaluation yet.
- A probe on the fixed prefix is tautological, because the prefix is fixed by construction. Ablation is the honest test of use.
- Group ablation depends on the sampled batches and should not be overread.
- The raw corpus is not committed and should not be redistributed.

## Related Work

Masbah, Ababou, and Mazroui (2024) proposed a morphological word embedding for Arabic, motivated by the limitations of conventional contextual and distributional embeddings in representing Arabic morphology.

Our work explores a related direction from a different perspective. Rather than proposing a general morphological word embedding, we investigate whether explicitly fixed and interpretable morphological dimensions within the token embedding layer can improve a small autoregressive language model.

Our approach combines 10 predefined morphological dimensions with 246 learned dimensions in a 256 dimensional embedding. We evaluate this design through language modeling loss comparisons, scaling, and feature ablation.

**Reference:**

Masbah, A., Ababou, N., & Mazroui, A. (2024). *A Morphological Word Embedding for Arabic Language*. Procedia Computer Science, 244, 178-185. https://doi.org/10.1016/j.procs.2024.10.190

## How to reproduce

```bash
cd "/home/katcho/Documents/Projects/bayan Drp/semantic-embeddings-ar"

python3 -m pytest tests -q
python3 scripts/train_tokenizer.py
python3 scripts/extract_features.py
python3 scripts/train.py --mode baseline --steps 200
python3 scripts/train.py --mode structured --steps 200
python3 scripts/probe.py
python3 scripts/evaluate.py
```

For the full multi seed run, use a Kaggle GPU notebook with `enable_gpu` true and run both modes for seeds 1, 2, and 3 with 10,000 steps. After downloading the outputs:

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
outputs_final_fixed/   3 seeds at 10,000 steps, fixed token split
outputs_fixed_1000/    3 seeds at 1,000 steps, fixed token split
outputs_scaling/   5M to 60M scaling sweep, seed 42
```

These folders are ignored by git.

## Licensing note

The Arabic BERT Corpus metadata reports `copyright-authors`. Its sources are Arabic Wikipedia and Shamela texts. Wikipedia text is normally CC BY-SA 4.0 and GFDL. Shamela book editions may carry rights. This project uses the data locally for research and education, does not commit raw data, and does not redistribute corpus files.
