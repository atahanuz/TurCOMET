"""Sentence-level lexical features for EN<->TR.

Returned vector layout (5-d, in this order):
    [ chrF++(mt, ref),
      LaBSE_cos(src, mt),
      length_ratio_z,
      lemma_TER(mt, ref),
      direction_flag ]                 # 1.0 if en->tr else 0.0

Standardise this vector with mean/std from a held-out set before feeding
into the fine-tuned model's bottleneck — see precompute.py.
"""
from __future__ import annotations
import functools
from typing import List, Tuple

import sacrebleu
import numpy as np

from . import tr_lemma


# Expected token-length ratios computed on Tatoeba+OPUS EN<->TR.
LEN_RATIO_PRIOR = {
    "en-tr": dict(mean=0.72, std=0.18),    # TR tokens / EN tokens
    "tr-en": dict(mean=1.38, std=0.32),
}


@functools.lru_cache(maxsize=1)
def get_labse():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/LaBSE")


def chrf_pp(mt: str, ref: str) -> float:
    return sacrebleu.sentence_chrf(mt, [ref], word_order=2).score / 100.0


def labse_cos(src: str, mt: str) -> float:
    model = get_labse()
    embs = model.encode([src, mt], normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)
    return float(np.dot(embs[0], embs[1]))


def labse_cos_batch(srcs: List[str], mts: List[str]) -> List[float]:
    model = get_labse()
    a = model.encode(srcs, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True,
                     batch_size=32)
    b = model.encode(mts, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True,
                     batch_size=32)
    return (a * b).sum(axis=1).tolist()


def length_ratio_z(src: str, mt: str, direction: str) -> float:
    """How many std-devs the |mt|/|src| token ratio is away from its
    EN<->TR prior. Big magnitudes flag omission or over-translation."""
    n_src = max(1, len(src.split()))
    n_mt = len(mt.split())
    r = n_mt / n_src
    prior = LEN_RATIO_PRIOR[direction]
    return (r - prior["mean"]) / prior["std"]


def lemma_ter(mt: str, ref: str, direction: str) -> float:
    """TER on Turkish lemmas (if either side is TR) or on raw tokens (en-en)."""
    if direction.endswith("-tr"):
        mt_toks = tr_lemma.lemmatize_tr(mt)
        ref_toks = tr_lemma.lemmatize_tr(ref)
    elif direction.startswith("tr-"):
        # English side — naive word-level TER is fine
        mt_toks = mt.lower().split()
        ref_toks = ref.lower().split()
    else:
        mt_toks = mt.lower().split()
        ref_toks = ref.lower().split()
    if not ref_toks:
        return 1.0
    try:
        import pyter
        return float(pyter.ter(mt_toks, ref_toks))
    except Exception:
        # Fallback: word-error-rate-like edit ratio
        from difflib import SequenceMatcher
        sm = SequenceMatcher(None, ref_toks, mt_toks, autojunk=False)
        return 1.0 - sm.ratio()


def compute_all(src: str, mt: str, ref: str, direction: str) -> List[float]:
    return [
        chrf_pp(mt, ref),
        labse_cos(src, mt),
        length_ratio_z(src, mt, direction),
        lemma_ter(mt, ref, direction),
        1.0 if direction == "en-tr" else 0.0,
    ]


# Names used as CSV column headers downstream.
FEATURE_NAMES = ["feat_chrfpp", "feat_labse", "feat_lenz", "feat_lemmater", "feat_dir_entr"]
