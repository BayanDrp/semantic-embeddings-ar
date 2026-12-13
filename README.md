# semantic-embeddings-ar

[![CI](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml/badge.svg)](https://github.com/BayanDrp/semantic-embeddings-ar/actions/workflows/ci.yml)

A small experiment testing whether Arabic morphology can be forced into the first dimensions of a language model token embedding, and whether a trained model actually uses those dimensions.

## Verification

CI passes on `master`. The workflow installs Python dependencies and CamelTools data, runs a compile check, and runs the test suite. Current test count is 30.

Committed summaries are stored in `results/`. Each summary records the source commit used to generate it. The scaling and strict probe summaries were generated from commits `8efc33f` and `0c77941`. The multiseed summary was generated from commit `d8e63ab`.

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

### Exploratory results

The results below were computed before strict separation of validation loss, linear probe, and ablation samples. Keep them as exploratory context. Use the strict evaluation section for the final claim.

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

### Linear probing

Frozen hidden states from the scaling checkpoints were used to train small linear classifiers for each morphological feature. Values are macro-F1. Each probe used 10 validation batches, an 80/20 probe split, and 30 epochs.

| Scale | Condition | time | definiteness | gender | is verb |
|---|---|---:|---:|---:|---:|
| 5M | baseline | 0.4871 | 0.8110 | 0.7516 | 0.6747 |
| 5M | structured | 0.4996 | 0.9968 | 0.9769 | 0.9681 |
| 5M | ablated | 0.4886 | 0.8447 | 0.7899 | 0.7442 |
| 15M | baseline | 0.5000 | 0.9501 | 0.7902 | 0.8702 |
| 15M | structured | 0.5000 | 0.9898 | 0.9423 | 0.9476 |
| 15M | ablated | 0.4965 | 0.8859 | 0.7462 | 0.7177 |
| 30M | baseline | 0.4992 | 0.9666 | 0.7813 | 0.9068 |
| 30M | structured | 0.5000 | 0.9960 | 0.9618 | 0.9794 |
| 30M | ablated | 0.4984 | 0.9636 | 0.9237 | 0.7893 |
| 60M | baseline | 0.4992 | 0.9893 | 0.9739 | 0.9670 |
| 60M | structured | 0.5000 | 0.9983 | 0.9901 | 0.9939 |
| 60M | ablated | 0.4996 | 0.9891 | 0.9823 | 0.9231 |

Structured hidden states give the best probe scores for almost every feature and scale. The gain is largest at 5M and 15M. At 60M the baseline also learns most features strongly, so the explicit advantage becomes smaller but does not disappear.

Time stays near 0.50 across all conditions. This agrees with the group ablation, where time had almost no individual effect. The other three features are clearly encoded in the structured hidden states and weaken when the prefix is ablated.

### Historical note

Results produced before commit `529d790` are superseded by the prefix fix. Earlier tables from logs and older output folders should not be cited as final.

## Strict evaluation

Exploratory probe and ablation samples came from the same validation batches as the LM validation loss. The strict evaluation removes that overlap.

The validation tail is split at token level. Each group is separated by `ctx` windows, so no sliding window shares tokens with another group. Document level split is not possible without regenerating the cache and retraining the checkpoints, so token gaps are used while keeping checkpoints fixed.

| Group | Window indices | Use |
|---|---:|---|
| val loss | 0 to 1599 | LM validation loss |
| probe train | 1728 to 2047 | linear probe training |
| probe eval | 2176 to 2495 | linear probe evaluation |
| ablation | 2624 to 3263 | full and group ablation |

GPT weights are frozen in all strict tests. Linear probes use final LayerNorm hidden states, one linear layer, 30 epochs, 5 probe seeds, and macro-F1. Values below are mean +/- 95 percent confidence interval.

| Scale | Condition | time | definiteness | gender | is verb |
|---|---|---:|---:|---:|---:|
| 5m | baseline | 0.3459 +/- 0.0094 | 0.6058 +/- 0.0091 | 0.5830 +/- 0.0328 | 0.7787 +/- 0.0232 |
| 5m | structured | 0.4646 +/- 0.0026 | 0.8797 +/- 0.0149 | 0.9242 +/- 0.0090 | 0.9420 +/- 0.0071 |
| 5m | structured_ablated | 0.2954 +/- 0.0089 | 0.4727 +/- 0.0109 | 0.5165 +/- 0.0193 | 0.5612 +/- 0.0177 |
| 15m | baseline | 0.3444 +/- 0.0158 | 0.6861 +/- 0.0120 | 0.6353 +/- 0.0267 | 0.8389 +/- 0.0066 |
| 15m | structured | 0.4579 +/- 0.0074 | 0.7852 +/- 0.0084 | 0.9006 +/- 0.0145 | 0.9084 +/- 0.0084 |
| 15m | structured_ablated | 0.2788 +/- 0.0165 | 0.5344 +/- 0.0091 | 0.5406 +/- 0.0272 | 0.6160 +/- 0.0161 |
| 30m | baseline | 0.3824 +/- 0.0123 | 0.6663 +/- 0.0081 | 0.6856 +/- 0.0085 | 0.8342 +/- 0.0051 |
| 30m | structured | 0.4552 +/- 0.0061 | 0.7973 +/- 0.0191 | 0.8642 +/- 0.0048 | 0.9259 +/- 0.0096 |
| 30m | structured_ablated | 0.2736 +/- 0.0055 | 0.5567 +/- 0.0112 | 0.5076 +/- 0.0178 | 0.7152 +/- 0.0152 |
| 60m | baseline | 0.3924 +/- 0.0085 | 0.6700 +/- 0.0098 | 0.6723 +/- 0.0279 | 0.8002 +/- 0.0067 |
| 60m | structured | 0.4249 +/- 0.0042 | 0.7560 +/- 0.0167 | 0.8163 +/- 0.0226 | 0.8850 +/- 0.0151 |
| 60m | structured_ablated | 0.3305 +/- 0.0032 | 0.5572 +/- 0.0074 | 0.5273 +/- 0.0165 | 0.6551 +/- 0.0145 |

Structured beats baseline and ablated on all four features at all four scales under strict evaluation. The gain is strongest at 5M and 15M. It narrows at 60M but remains present.

Strict ablation on the independent ablation group:

| Scale | normal | ablated | full delta | time delta | definiteness delta | gender delta | is verb delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5M | 5.1437 | 6.2765 | 1.1328 | 0.0490 | 0.3871 | 0.4106 | 0.0630 |
| 15M | 4.8078 | 6.2094 | 1.4016 | 0.0518 | 0.3492 | 0.4584 | 0.0592 |
| 30M | 4.5586 | 5.9781 | 1.4195 | 0.0426 | 0.3121 | 0.4469 | 0.0362 |
| 60M | 4.3994 | 5.9238 | 1.5244 | 0.0347 | 0.3103 | 0.4792 | 0.0368 |

Full prefix ablation gets more expensive in loss as scale grows. Group ablation shows that definiteness and gender carry most of the individual effect. Time and is verb have smaller individual effects, but the full prefix still matters.

Per class F1 values, standard deviations, and confidence intervals are stored in:

```text
outputs_scaling/linear_probe_strict_5m.json
outputs_scaling/linear_probe_strict_15m.json
outputs_scaling/linear_probe_strict_30m.json
outputs_scaling/linear_probe_strict_60m.json
```

### Multi seed LM validation

Three GPT seeds were run for baseline and structured at 5M and 60M. Everything else was fixed: data, tokenizer, architecture, 10,000 steps, evaluation split, and 2xT4 GPUs with DataParallel.

Values are mean +/- standard deviation. Confidence intervals use Student's t with two degrees of freedom, and the delta interval is paired by seed.

| Scale | Metric | baseline mean +/- std | structured mean +/- std | delta mean | delta 95 CI |
|---|---|---:|---:|---:|---:|
| 5M | final validation loss | 5.3167 +/- 0.0098 | 5.0474 +/- 0.0049 | 0.2693 | [0.2401, 0.2986] |
| 5M | last 5 validation avg | 5.3439 +/- 0.0079 | 5.0754 +/- 0.0054 | 0.2685 | [0.2387, 0.2982] |
| 5M | min validation loss | 5.3160 +/- 0.0101 | 5.0470 +/- 0.0054 | 0.2690 | [0.2383, 0.2997] |
| 5M | final train loss | 5.2859 +/- 0.0196 | 5.0055 +/- 0.0215 | 0.2804 | [0.2646, 0.2961] |
| 5M | last 100 train avg | 5.2780 +/- 0.0173 | 5.0090 +/- 0.0154 | 0.2690 | [0.2304, 0.3077] |
| 60M | final validation loss | 4.4203 +/- 0.0065 | 4.1731 +/- 0.0310 | 0.2472 | [0.1541, 0.3402] |
| 60M | last 5 validation avg | 4.4583 +/- 0.0075 | 4.2109 +/- 0.0281 | 0.2474 | [0.1590, 0.3359] |
| 60M | min validation loss | 4.4203 +/- 0.0065 | 4.1729 +/- 0.0313 | 0.2474 | [0.1536, 0.3412] |
| 60M | final train loss | 4.2102 +/- 0.0536 | 3.9449 +/- 0.0431 | 0.2653 | [0.2226, 0.3080] |
| 60M | last 100 train avg | 4.1707 +/- 0.0148 | 3.9215 +/- 0.0087 | 0.2491 | [0.2325, 0.2658] |

Per seed final validation loss:

| Seed | Scale | baseline | structured | delta |
|---:|---|---:|---:|---:|
| 1 | 5M | 5.3278 | 5.0453 | 0.2825 |
| 2 | 5M | 5.3093 | 5.0439 | 0.2654 |
| 3 | 5M | 5.3130 | 5.0531 | 0.2599 |
| 1 | 60M | 4.4204 | 4.1724 | 0.2480 |
| 2 | 60M | 4.4268 | 4.1425 | 0.2843 |
| 3 | 60M | 4.4139 | 4.2045 | 0.2094 |

Structured wins in all six seed scale comparisons. The validation loss advantage is stable across seeds at both 5M and 60M.

Full results are stored in:

```text
outputs_multiseed/results.json
```

### LayerNorm control

This experiment isolates the LayerNorm confound at 5M. Three GPT seeds were run for four conditions:

| Condition | learned dims | LayerNorm | prefix | position and dropout |
|---|---:|---|---|---|
| baseline | 256 | no | none | all learned dims |
| baseline_ln | 256 | yes, all 256 | none | all learned dims |
| learned_control | 256 split 10 + 246 | yes, on 246 | 10 learned dims | only 246 learned dims |
| structured | 246 | yes, on 246 | 10 fixed morphology dims | only 246 learned dims |

Final validation loss, mean +/- standard deviation over three seeds:

| Condition | final validation loss |
|---|---:|
| baseline | 5.3167 +/- 0.0098 |
| baseline_ln | 5.3465 +/- 0.0023 |
| learned_control | 5.3595 +/- 0.0174 |
| structured | 5.0474 +/- 0.0049 |

Paired gains, positive means the first condition is better:

| Comparison | gain mean | 95 percent CI |
|---|---:|---:|
| baseline over baseline_ln | -0.0297 | [-0.0595, 0.0001] |
| baseline over learned_control | -0.0428 | [-0.0957, 0.0101] |
| baseline over structured | 0.2693 | [0.2401, 0.2986] |
| baseline_ln over structured | 0.2990 | [0.2848, 0.3133] |
| learned_control over structured | 0.3121 | [0.2812, 0.3429] |

LayerNorm alone did not improve validation loss. The learned 10 dimensional control did not improve it either. Structured is clearly better than both controls. This shows that the gain is not explained by LayerNorm or by the architectural split alone.

This isolates LayerNorm and the learned control. It does not yet test shuffled morphology or document level splits.

Committed summary:

```text
results/layernorm_control_summary.json
```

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
git clone https://github.com/BayanDrp/semantic-embeddings-ar
cd semantic-embeddings-ar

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

For the multi seed sweep:

```bash
python3 scripts/aggregate_multiseed.py --output-dir outputs_multiseed
```

For the LayerNorm control sweep:

```bash
python3 scripts/train.py --mode baseline_ln --steps 10000
python3 scripts/train.py --mode learned_control --steps 10000
python3 scripts/train.py --mode structured --steps 10000
python3 scripts/aggregate_layernorm.py --output-dir outputs_ln_control
```

For exploratory linear probes:

```bash
python3 scripts/probe_linear.py --scale 5m --batches 10 --epochs 30
python3 scripts/probe_linear.py --scale 15m --batches 10 --epochs 30
python3 scripts/probe_linear.py --scale 30m --batches 10 --epochs 30
python3 scripts/probe_linear.py --scale 60m --batches 10 --epochs 30
```

For strict linear probes and strict ablation:

```bash
python3 scripts/probe_linear_strict.py --scale 5m --probe-seeds 5 --epochs 30
python3 scripts/probe_linear_strict.py --scale 15m --probe-seeds 5 --epochs 30
python3 scripts/probe_linear_strict.py --scale 30m --probe-seeds 5 --epochs 30
python3 scripts/probe_linear_strict.py --scale 60m --probe-seeds 5 --epochs 30
```

## Outputs

```text
outputs/           1,000 step run
outputs_10000/     10,000 step single run
outputs_final/     3 seeds at 10,000 steps, held out validation
outputs_final_fixed/   3 seeds at 10,000 steps, fixed token split
outputs_fixed_1000/    3 seeds at 1,000 steps, fixed token split
outputs_scaling/    5M to 60M scaling sweep, seed 42
outputs_multiseed/  5M and 60M, three seeds, 2xT4
outputs_ln_control/  5M LayerNorm and learned control sweep, three seeds

results/             committed summaries with source commit, metrics, and configs
```

These folders are ignored by git.

## Licensing note

The Arabic BERT Corpus metadata reports `copyright-authors`. Its sources are Arabic Wikipedia and Shamela texts. Wikipedia text is normally CC BY-SA 4.0 and GFDL. Shamela book editions may carry rights. This project uses the data locally for research and education, does not commit raw data, and does not redistribute corpus files.
