# semantic-embeddings-ar

## What we are creating

This is a small, verifiable experiment, not a chatbot and not a big LLM.

The question:

> Can we force Arabic morphology into a few embedding dimensions, keep those dimensions human readable, and does it improve a small language model?

A normal GPT embedding is a learned vector per token. Its dimensions have no clear human meaning. This project builds the embedding from the token id plus its morphological features. A fixed prefix of the vector carries meaning by construction.

## Current state

* Repo path: `/home/katcho/Documents/Projects/bayan Drp/semantic-embeddings-ar`
* Scaffold created, source files are still empty.
* Raw data downloaded into `data/raw/` (137 MB).
* CamelTools installed globally and verified.
* Kaggle CLI configured as user `etooooooo9`, 30 GPU hours per week.
* Local torch is CPU only. Use local CPU for debugging and Kaggle GPU for full runs.
* Git history:
  * `a8c8bbc init: project structure`
  * `68d00a5 chore: ignore downloaded data and generated cache`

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
