# semantic-embeddings-ar

## What we are creating

This is a small, verifiable experiment, not a chatbot and not a big LLM.

The question:

> Can we force Arabic morphology into a few embedding dimensions, keep those dimensions human readable, and does it improve a small language model?

A normal GPT embedding is a learned vector per token. Its dimensions have no clear human meaning. This project builds the embedding from the token id plus its morphological features. A fixed prefix of the vector carries meaning by construction.

## Current state

* Repo path: `/home/katcho/Documents/Projects/bayan Drp/semantic-embeddings-ar`
* Full pipeline implemented: config, features, tokenizer, dataset, embeddings, model, training, and evaluation.
* Raw data in `data/raw/` (137 MB), generated cache in `data/processed/cache.npz` (26 MB), tokenizer in `data/processed/tokenizer.json`.
* CamelTools installed globally and verified.
* Kaggle CLI configured as user `etooooooo9`, 30 GPU hours per week.
* Local torch is CPU only. Use local CPU for debugging and Kaggle GPU for full runs.
* Completed runs: 1,000 steps, 10,000 steps, and 3 seeds at 10,000 steps with held out validation.
* Outputs: `outputs/`, `outputs_10000/`, and `outputs_final/`. All are ignored by git.
* Tests: 24 passed.

## The idea in one paragraph

Arabic morphology gives us clean signals: past, present, future, definite, indefinite, gender, verb or not verb. Instead of hoping the model discovers these, we reserve the first 10 dimensions of every token embedding for them. Those dimensions are fixed and never trained, so dimension 0 always means time, dimension 4 always means definite, and so on. The rest of the embedding stays free for the model to learn. We then compare a normal GPT against this structured GPT on the same data and steps.

## Architecture B, the agreed design

`d_model = 256`, fixed prefix = 10 dims, learned part = 246 dims.

* 10 fixed dims
* 246 learned dims
* total 256

Embedding formula:

```text
e = concat([ 2 * S , LayerNorm(W_tok(token_id)) ])
```

Rules:

* `S` is fixed, has no parameters, gets no gradients, no dropout, no LayerNorm.
* Token identity never touches the fixed dims.
* In run 1 there is no `W_f`. Features exist only in `S`, so the ablation test is honest.
* Baseline mode uses a normal `nn.Embedding`.

Fixed dimensions, one hot:

| Dims | Meaning | Values |
|---|---|---|
| 0-3 | time | past, present, future, imperative, all zero means N/A |
| 4-6 | definiteness | definite, indefinite, construct |
| 7-8 | gender | masculine, feminine |
| 9 | is verb | plus 1 or minus 1 |

Time rule from CamelTools:

* `asp = p` means past
* `prc1 = sa_fut` or `Ha_fut` means future
* `asp = i` means present
* `asp = c` means imperative
* otherwise N/A

Excluded from fixed dims:

* root and pattern, too many values, keep them learned
* voice, was unreliable in our test
* person and case, low value for the first hypothesis

Architecture A exists as a smoke test: 2 scalar fixed dims plus 254 learned dims. Architecture C with 15 fixed dims is postponed.

## Data

We use plain `.txt` only for the first experiment.

Source:

| Source | Kaggle ref | Files | Size | Words |
|---|---|---|---:|---:|
| Arabic BERT Corpus | `abedkhooli/arabic-bert-corpus` | 3 training shards | 60 MB | 6.68M |

Files used:

```text
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_0.txt
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_1.txt
data/raw/arwiki_books_shards/content/sharded/wiki_books_training_2.txt
```

Not used in the txt only run:

* `article_aljazeera.csv`, CSV format, crawled from aljazeera.net.
* `antcorpus.data-1.1/`, SGML style XML files from JawharaFM.
* `bayan Drp/tasmia/data/quran/quran.json`, JSON, vocalized, smoke test only.

These stay in `data/raw/` locally but the pipeline ignores them for now. `data/raw/` is gitignored.

## Legal and licensing notes

This is not legal advice. It is a summary of what the dataset metadata says and how we will handle it.

The Arabic BERT Corpus metadata reports:

* Kaggle license: `copyright-authors`
* Sources: Arabic Wikipedia dumps and a collection of books from Shamela texts
* Author: Abed Khooli

What this means for us:

* `copyright-authors` means the authors retain rights. It is not a permissive open license like CC0 or MIT.
* Arabic Wikipedia text is normally under CC BY-SA 4.0 and GFDL. Attribution and share alike apply if we redistribute text or a corpus derived from it.
* The books come from Shamela texts. Many classical works may be public domain, but specific digital editions and compilations can carry rights. The dataset does not publish a per book license list.
* Kaggle download terms apply to the account that downloaded the data.
* For this project the use is private research and education. We train a small model and do not publish the raw shards.
* Do not commit `data/raw/` to git. It is already ignored.
* If results are published, cite the Kaggle dataset, Arabic Wikipedia, and Shamela, and describe the preprocessing.
* If a model is published later, be careful about memorized text from the corpus. Do not release raw corpus copies.

The unused datasets have their own terms:

* Al Jazeera dataset: Kaggle license `copyright-authors`, source crawled from aljazeera.net.
* ANT Corpus: Kaggle license `other`, source JawharaFM news.

They are not part of the txt only run, so we do not need them for the first experiment.

## Processing pipeline

```text
raw Arabic text
  -> dediacritize and normalize alef / teh marbuta
  -> simple_word_tokenize
  -> MLEDisambiguator.disambiguate
  -> 10 feature ids per word
  -> BPE tokenizer, vocab 4096
  -> propagate word features to all subwords
  -> data/processed/cache.npz
```

Critical rule: use the MLE disambiguator, never the raw analyzer alone. We verified that raw analysis can pick the wrong reading, for example `كتب` as the noun `كِتاب`.

## Model

Tiny GPT, about 5M parameters:

* vocab 4096
* context 128
* 4 layers
* 4 heads
* d_model 256
* d_ff 1024
* pre LayerNorm Transformer blocks
* causal self attention

Optimizer:

* AdamW, lr 3e-4, weight decay 0.01
* 100 step warmup then cosine
* batch 32
* 1000 steps for the first full signal

Baseline and structured runs must use the same data, params, steps, and seed.

## Success criteria

The experiment is useful only if we measure these:

1. Baseline loss versus structured loss.
2. Dim 0 probe: can dims 0 to 3 predict tense from CamelTools labels on 500 held out verbs? Target above 90 percent.
3. Ablation: zero `S` at inference. Loss should get worse.

Any result, positive or negative, is worth writing up if the numbers are honest.

## Planned files

```text
configs/small.yaml
data/raw/
data/processed/cache.npz
scripts/extract_features.py
scripts/train.py
scripts/probe.py
scripts/evaluate.py
src/config.py
src/features.py
src/tokenizer.py
src/dataset.py
src/embeddings.py
src/model.py
src/training.py
src/evaluation.py
tests/test_features.py
tests/test_tokenizer.py
tests/test_embeddings.py
tests/test_model.py
tests/test_data_pipeline.py
outputs/checkpoints/
outputs/curves/
outputs/results.json
```

## Tests to write

* `test_features.py`: كتب past, يكتب present, سيكتب future, normalization works.
* `test_tokenizer.py`: BPE round trip and feature propagation to all subwords.
* `test_embeddings.py`: token change does not alter fixed dims, feature change does, ablation zeros prefix.
* `test_model.py`: output shape, causal mask, parameter count.
* `test_data_pipeline.py`: npz shapes, dtypes, no NaN, labels shifted correctly.

## Run order, after implementation

```bash
cd "/home/katcho/Documents/Projects/bayan Drp/semantic-embeddings-ar"

python3 -m pytest tests -q
python3 scripts/extract_features.py --arch B
python3 scripts/train.py --mode baseline --steps 200
python3 scripts/train.py --mode structured --steps 200
python3 scripts/probe.py --arch B
```

For the full run, push a notebook to Kaggle with GPU enabled and download `outputs/results.json` back here.

## What is out of scope

* No big model.
* No generation quality claims.
* No chatbot.
* No HuggingFace release.
* No API tokens or raw data in git.

## Related Work

Masbah, Ababou, and Mazroui (2024) proposed a morphological word embedding for Arabic, motivated by the limitations of conventional contextual and distributional embeddings in representing Arabic morphology.

Our work explores a related direction from a different perspective. Rather than proposing a general morphological word embedding, we investigate whether explicitly fixed and interpretable morphological dimensions within the token embedding layer can improve a small autoregressive language model.

Our approach combines 10 predefined morphological dimensions with 246 learned dimensions in a 256 dimensional embedding. We evaluate this design through language modeling loss comparisons and feature ablation.

**Reference:**

Masbah, A., Ababou, N., & Mazroui, A. (2024). *A Morphological Word Embedding for Arabic Language*. Procedia Computer Science, 244, 178-185. https://doi.org/10.1016/j.procs.2024.10.190

## Results so far

Lower loss is better. Both runs used the same data, parameters, steps, and seed within the run.

### 1,000 steps

| Metric | baseline | structured | Improvement |
|---|---:|---:|---:|
| final loss | 6.4877 | 6.2680 | 0.2197 |
| last 50 average | 6.4515 | 6.3550 | 0.0965 |
| last 100 average | 6.4576 | 6.3489 | 0.1087 |
| minimum loss | 6.1307 | 6.0828 | 0.0479 |

Ablation on a batch from the cache:

```text
normal loss:   6.2041
ablated loss:  6.6343
delta:        +0.4302
```

### 10,000 steps

| Metric | baseline | structured | Improvement |
|---|---:|---:|---:|
| final loss | 5.3037 | 5.1693 | 0.1344 |
| last 50 average | 5.2999 | 5.0904 | 0.2095 |
| last 100 average | 5.2990 | 5.1074 | 0.1916 |
| minimum loss | 4.7907 | 4.6296 | 0.1611 |

Ablation on three batches from the cache:

```text
normal loss:   3.1963
ablated loss:  3.9099
delta:        +0.7136
```

The fixed prefix stays aligned with the cached morphology features, and zeroing it increases loss. That is the main evidence that the model uses the injected structure, not just that structured loss happens to be lower.

### Multi seed run, 10,000 steps, held out validation

Three seeds were run for each mode. Each run used 10 percent of the token windows as a held out validation tail. Lower is better.

| Metric | baseline mean +/- std | structured mean +/- std | delta |
|---|---:|---:|---:|
| final train loss | 5.1614 +/- 0.2838 | 4.9642 +/- 0.2633 | 0.1972 |
| last 100 train average | 5.2821 +/- 0.0077 | 5.0799 +/- 0.0118 | 0.2022 |
| final validation loss | 5.3052 +/- 0.0074 | 5.0646 +/- 0.0247 | 0.2406 |
| minimum validation loss | 5.3036 +/- 0.0088 | 5.0630 +/- 0.0236 | 0.2405 |

The single final step is noisy, as shown by the larger standard deviation. The late window and validation metrics are stable and clearly favor structured embeddings.

Full ablation on the structured seed 1 checkpoint:

```text
normal loss:   2.7889
ablated loss:  3.3591
delta:        +0.5703
```

Group ablation, where one feature group is zeroed at a time:

```text
timeDelta:          0.0072
definitenessDelta:  0.1464
genderDelta:        0.1506
isVerbDelta:        0.0037
```

On these sampled batches, definiteness and gender matter more than time and is verb when removed alone. This does not contradict the full ablation, because features can be redundant with token identity and with each other. It is a useful result for discussion.

All outputs are stored in `outputs_final/` and are ignored by git.
