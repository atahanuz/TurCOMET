# TurCOMET — English↔Turkish MT evaluation


> [!NOTE]  
> **TurCOMET** was formerly known as **xCOMET-TR**. You may still encounter the old name in the codebase and scripts.
> 
A fine-tune of Unbabel's **[xCOMET-XL](https://huggingface.co/Unbabel/XCOMET-XL)**
(3.5B params) specialised for **English↔Turkish** machine-translation quality
estimation, augmented with 5 lexical features fused through a small bottleneck
(per *BLEU Meets COMET*, Glushkova et al. 2023).

It scores a `(source, machine-translation, reference)` triplet and returns a
quality score, roughly in `[0, 1]` — higher is better.

> The fine-tuned checkpoint (BF16, ~7 GB) is distributed separately from this
> code. Place the checkpoint file (`xcomet-xl-tr-v2.bf16.ckpt`) somewhere local
> and pass its path to `load_model(...)`.

## Installation

Requires Python ≥ 3.10 and a CUDA GPU (it runs on CPU but is slow). A working
combination — note the two-step order, because `unbabel-comet` pins
`numpy<2`/`protobuf<5` too tightly:

```bash
bash install.sh
```

`install.sh` runs (after ensuring torch is present):

```bash
pip install "unbabel-comet==2.2.7" "sentence-transformers>=3.0.0" \
            "sacrebleu>=2.4.0" "zemberek-python>=0.2.3" "huggingface_hub>=0.23"
pip install "numpy==2.0.2" "protobuf>=5.29,<6"   # restore a working set
```

The two pip "conflict" warnings about numpy/protobuf from comet are expected and
safe to ignore.

## Usage

Edit `example.py` to point `CKPT_PATH` at your local checkpoint file, then:

```bash
python example.py
```

or in your own code:

```python
from xcomet_tr import load_model, score

model = load_model("path/to/xcomet-xl-tr-v2.bf16.ckpt")   # bf16, GPU if available

# Each triplet: (source, machine_translation, reference, direction)
#   direction is "en-tr" (English source) or "tr-en" (Turkish source)
triplets = [
    ("Istanbul is the largest city in Turkey.",
     "İstanbul, Türkiye'nin en büyük şehridir.",
     "İstanbul, Türkiye'nin en büyük şehridir.", "en-tr"),
    ("Hava bugün çok güzel.",
     "The weather is very nice today.",
     "The weather is very nice today.", "tr-en"),
]
print(score(model, triplets))     # higher = better
```

### API

- `load_model(ckpt_path, device=None, dtype=torch.bfloat16) -> model`
  Loads the checkpoint self-contained (no base-encoder download). Defaults to
  GPU when available.
- `score(model, triplets, batch_size=16) -> list[float]`
  `triplets` is a list of `(src, mt, ref, direction)`. Runs the full xCOMET
  predict_step (regression + word-level MQM blend). LaBSE features are batched
  internally.

## How it works

The model is `XCOMETFeatures` (`xcomet_tr/model.py`), an `XCOMETMetric` subclass
that adds one module: a `[encoder_dim + 5] → 64 → encoder_dim` bottleneck added
residually to the pooled sentence embedding. The 5 features
(`xcomet_tr/features.py`) are, in order:

1. **chrF++**(mt, ref)
2. **LaBSE** cosine(src, mt)
3. **length-ratio z-score** (vs an EN↔TR prior — flags omission/over-translation)
4. **lemma-TER**(mt, ref) — Turkish side lemmatised with Zemberek; computed as a
   fast token-level WER (Levenshtein ÷ ref length, a TER proxy that does not blow
   up on long inputs)
5. **direction flag** (1.0 for en→tr, else 0.0)

## Training

The full training pipeline (feature pre-computation, data splitting,
fine-tuning, held-out evaluation) is in
[`finetune_scripts/`](finetune_scripts/), with a step-by-step README that
reproduces the released checkpoint. The training data — the 35,357-row Turkish
subset of the WMT 2017–2018 Direct Assessment corpus, including the exact
pre-featurised train/val/test splits — is published at
[`TurCOMET/wmt-da-en-tr_tr-en`](https://huggingface.co/datasets/TurCOMET/wmt-da-en-tr_tr-en).

## Notes & limitations

- **BF16.** Published and loaded in bfloat16 (xCOMET-XL was trained bf16-mixed);
  results match fp32 to 2–3 decimals.
- **512-token window.** The XLM-R-XL encoder caps inputs at 512 tokens. xCOMET
  encodes three segments — `mt+src`, `mt+ref`, `mt+src+ref` — so very long
  documents are truncated (`tokens(mt)+tokens(src)+tokens(ref) > ~506`). It is a
  sentence/short-paragraph metric; for long documents, score per sentence and
  average.
- **Domain.** Fine-tuned on news-domain WMT-DA (2017–2018). Expect some shift on
  other domains.
- **The word-level (error-span) head is inherited unchanged from xCOMET-XL** —
  no Turkish span supervision was used. A heuristic word-level pathway was
  evaluated as an ablation, degraded correlation, and is disabled in the
  released model (see `finetune_scripts/`); only the sentence-level bottleneck
  is fine-tuned.

## Credits & license

Built on [Unbabel/COMET](https://github.com/Unbabel/COMET) (xCOMET-XL,
Guerreiro & Rei et al. 2023) with lexical fusion from Glushkova et al. 2023.
Turkish morphology via [Zemberek](https://github.com/ahmetaa/zemberek-nlp)
(zemberek-python).

**License: CC-BY-NC-SA 4.0** — inherited from xCOMET-XL. Non-commercial use only;
derivatives must be shared under the same license.
