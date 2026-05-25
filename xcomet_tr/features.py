"""The 5 sentence-level lexical features the bottleneck consumes, in order:

    [ chrF++(mt, ref),
      LaBSE_cos(src, mt),
      length_ratio_z(src, mt, direction),
      lemma_TER(mt, ref, direction),
      direction_flag ]                      # 1.0 if en->tr else 0.0

`direction` is "en-tr" (English source, Turkish reference/mt) or "tr-en".
Turkish lemmatisation uses Zemberek; lemma-TER is computed as a fast token-level
WER (Levenshtein / ref-length) — TER without the shift search, which avoids the
combinatorial blow-up of pyter on long inputs while staying ~0.9 correlated.
"""
from __future__ import annotations
import functools
import re
from typing import List

import numpy as np
import sacrebleu

SL_FEATURE_COLS = ["feat_chrfpp", "feat_labse", "feat_lenz",
                   "feat_lemmater", "feat_dir_entr"]

# Expected target/source token-length ratios (Tatoeba+OPUS EN<->TR).
LEN_RATIO_PRIOR = {
    "en-tr": dict(mean=0.72, std=0.18),   # TR tokens / EN tokens
    "tr-en": dict(mean=1.38, std=0.32),
}

_WORD_RE = re.compile(r"[\wçğıöşüÇĞİÖŞÜ]+|[^\s\w]", re.UNICODE)


# ------------------------------ LaBSE --------------------------------------- #
@functools.lru_cache(maxsize=1)
def get_labse(device: str | None = None):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/LaBSE")
    if device:
        m = m.to(device)
    return m


def labse_cos_batch(srcs: List[str], mts: List[str], device=None) -> List[float]:
    m = get_labse(device)
    a = m.encode(srcs, normalize_embeddings=True, convert_to_numpy=True,
                 batch_size=32, show_progress_bar=False)
    b = m.encode(mts, normalize_embeddings=True, convert_to_numpy=True,
                 batch_size=32, show_progress_bar=False)
    return (a * b).sum(axis=1).tolist()


def labse_cos(src: str, mt: str, device=None) -> float:
    return labse_cos_batch([src], [mt], device)[0]


# ------------------------------ chrF++ -------------------------------------- #
def chrf_pp(mt: str, ref: str) -> float:
    return sacrebleu.sentence_chrf(mt, [ref], word_order=2).score / 100.0


# --------------------------- length ratio ----------------------------------- #
def length_ratio_z(src: str, mt: str, direction: str) -> float:
    n_src = max(1, len(src.split()))
    r = len(mt.split()) / n_src
    p = LEN_RATIO_PRIOR[direction]
    return (r - p["mean"]) / p["std"]


# --------------------------- Turkish lemmas --------------------------------- #
@functools.lru_cache(maxsize=1)
def _morphology():
    from zemberek import TurkishMorphology
    return TurkishMorphology.create_with_defaults()


def lemmatize_tr(text: str) -> List[str]:
    m = _morphology()
    out = []
    for tok in _WORD_RE.findall(text or ""):
        an = m.analyze(tok)
        first = next(iter(an), None)
        out.append(tok.lower() if first is None or first.is_unknown()
                   else first.item.lemma.lower())
    return out


# ----------------------------- lemma-TER ------------------------------------ #
def _wer(hyp: List[str], ref: List[str]) -> float:
    """Token-level Levenshtein(hyp, ref) / len(ref). Fast O(n*m) TER proxy."""
    if not ref:
        return 1.0
    prev = list(range(len(ref) + 1))
    for i, h in enumerate(hyp, 1):
        cur = [i] + [0] * len(ref)
        for j, r in enumerate(ref, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (h != r))
        prev = cur
    return prev[len(ref)] / len(ref)


def lemma_ter(mt: str, ref: str, direction: str) -> float:
    if direction.endswith("-tr"):       # Turkish side -> lemmatise
        return _wer(lemmatize_tr(mt), lemmatize_tr(ref))
    return _wer(mt.lower().split(), ref.lower().split())  # English side


# --------------------------- public helper ---------------------------------- #
def compute_features(src: str, mt: str, ref: str, direction: str,
                     labse: float | None = None) -> dict:
    """Return the 5 feat_* values for one triplet. Pass `labse` if you have
    pre-computed LaBSE cos(src, mt) in batch; otherwise it is computed here."""
    assert direction in ("en-tr", "tr-en"), "direction must be 'en-tr' or 'tr-en'"
    return {
        "feat_chrfpp":   float(chrf_pp(mt, ref)),
        "feat_labse":    float(labse_cos(src, mt) if labse is None else labse),
        "feat_lenz":     float(length_ratio_z(src, mt, direction)),
        "feat_lemmater": float(lemma_ter(mt, ref, direction)),
        "feat_dir_entr": 1.0 if direction == "en-tr" else 0.0,
    }
