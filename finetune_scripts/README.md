# Training TurCOMET (fine-tuning xCOMET-XL for EN↔TR)

This directory contains the full training pipeline that produced the released
TurCOMET checkpoint: feature pre-computation, data splitting, fine-tuning, and
held-out evaluation. The inference-only package lives in `../xcomet_tr/`.

The recipe: freeze the 3.5B-parameter **xCOMET-XL** backbone, add a
zero-initialised 330K-parameter feature bottleneck (per *BLEU Meets COMET*,
Glushkova et al. 2023), and fine-tune only the bottleneck on the Turkish subset
of the WMT 2017–2018 Direct Assessment data.

## Files

```
finetune_scripts/
├── smoke_test.py          # eyeball the feature pipeline on a few real rows (no GPU)
├── split.py               # stratified train/val/test split on lp+year
├── train.py               # Lightning driver for the fine-tune
├── eval.py                # Pearson/Spearman/Kendall on the held-out test split
├── features/
│   ├── tr_lemma.py        # Zemberek wrapper (lemma + POS + proper-noun flag)
│   ├── sentence_level.py  # chrF++, LaBSE cosine, length-ratio z, lemma-TER
│   ├── word_level_tags.py # heuristic per-word OK/BAD tags (ablation only, see below)
│   └── precompute.py      # CLI: adds feature columns + score_minmax to a DA CSV
└── model/
    └── xcomet_features.py # XCOMETMetric subclass with the feature bottleneck
```

## 0. Install

Run `../install.sh` (the repo-root installer), then add the two
training-only dependencies:

```bash
pip install "scikit-learn>=1.3.0" "scipy>=1.11"
```

You also need the base **xCOMET-XL** checkpoint. It is a gated Hugging Face
repo: request access on the [model card](https://huggingface.co/Unbabel/XCOMET-XL),
then download `checkpoints/model.ckpt` (~14 GB) — that is the path passed to
`--ckpt` below.

## 1. Data

All training data is published in the
[`wmt-da-en-tr_tr-en`](https://huggingface.co/datasets/TurCOMET/wmt-da-en-tr_tr-en)
dataset: the raw 35,357-row WMT DA Turkish subset
(`wmt-da-en-tr_tr-en.csv`) and the exact pre-featurised train/val/test splits
used for the released checkpoint
(`wmt-da-en-tr_tr-en.feats.{train,val,test}.csv`; 31,821 / 1,768 / 1,768 rows,
90/5/5 stratified by language pair and year). Place them in `../tr-datasets/`:

```bash
hf download TurCOMET/wmt-da-en-tr_tr-en --repo-type dataset --local-dir ../tr-datasets
```

Using the published `.feats.*` splits reproduces the released run exactly.
Alternatively, regenerate them from the raw CSV:

```bash
# sanity-check the feature pipeline first (no GPU needed)
python smoke_test.py

# add feature columns + BLEURT-20-rescaled score_minmax (~30 min; LaBSE dominates)
python -m features.precompute \
    --in  ../tr-datasets/wmt-da-en-tr_tr-en.csv \
    --out ../tr-datasets/wmt-da-en-tr_tr-en.feats.csv

# stratified 90/5/5 split
python split.py \
    --in ../tr-datasets/wmt-da-en-tr_tr-en.feats.csv \
    --out-dir ../tr-datasets \
    --val-frac 0.05 --test-frac 0.05 --seed 12
```

## 2. Fine-tune

The released TurCOMET checkpoint is the bottleneck-only configuration
(everything frozen except the 330K-parameter feature bottleneck, plain `mt`
input, no word-level loss), trained with:

```bash
python train.py \
    --ckpt  /path/to/Unbabel/XCOMET-XL/checkpoints/model.ckpt \
    --train ../tr-datasets/wmt-da-en-tr_tr-en.feats.train.csv \
    --val   ../tr-datasets/wmt-da-en-tr_tr-en.feats.val.csv \
    --out-dir outputs/turcomet \
    --only-bottleneck --use-plain-mt --loss-lambda 0 \
    --max-epochs 6 --patience 3 --batch-size 16 --accum 2 --seed 12
```

All remaining hyperparameters (bottleneck LR 1e-4, AdamW, bf16-mixed,
validation twice per epoch, gradient clip 1.0) are the `train.py` defaults.
Because the bottleneck's output projection is zero-initialised, the model
starts numerically identical to xCOMET-XL and only deviates as the bottleneck
learns. The run takes ~100 minutes on one A100-80GB; expect the best
checkpoint at epoch 5 with validation Kendall's τ ≈ 0.364.

## 3. Evaluate

```bash
# fine-tuned model (checkpoint is named e.g. epoch=5-step=5969-val_kendall=0.364.ckpt)
python eval.py --features --ckpt outputs/turcomet/<best>.ckpt \
               --data ../tr-datasets/wmt-da-en-tr_tr-en.feats.test.csv

# baseline xCOMET-XL on the same rows
python eval.py --baseline-xcomet --ckpt /path/to/XCOMET-XL/checkpoints/model.ckpt \
               --data ../tr-datasets/wmt-da-en-tr_tr-en.feats.test.csv
```

Expected segment-level Kendall's τ on the held-out test split: 0.368 for
baseline xCOMET-XL, 0.394 for the fine-tuned model. Pass `--regression-only`
to score without the word-level MQM blend (matches the `val_kendall` metric
used for model selection).

## Note on the word-level pathway

`features/word_level_tags.py` and the `mt_tagged` column implement heuristic
OK/BAD span supervision (lemma mismatch, number mismatch, unknown proper
noun). This pathway was evaluated as an ablation and **degraded** downstream
correlation, so the released model does not use it: training feeds plain `mt`
(`--use-plain-mt`) with the word-level loss disabled (`--loss-lambda 0`), and
the inherited word-level head stays frozen. The code is kept for
reproducibility of the ablation.
