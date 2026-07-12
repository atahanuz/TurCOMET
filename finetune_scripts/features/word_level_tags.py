"""Heuristic OK/BAD/ERROR tags per MT word.

We have no MQM error spans for TR -> these tags must come from automatic
alignment + lexical heuristics. Three independent channels are produced:

  channel 0 : lemma_ter    (BAD if word isn't matched in the lemma-aligned ref)
  channel 1 : number       (BAD if a numeric token in mt has no literal match in src/ref)
  channel 2 : proper_noun  (BAD if a proper-noun token in mt has no literal match in src/ref)

Each channel emits one of {O, B-minor, B-major, B-critical}, mirroring the
XCOMETMetric label set so the existing CE head can be reused.
"""
from __future__ import annotations
import re
from typing import List, Tuple

from . import tr_lemma

NUM_RE = re.compile(r"\d[\d.,]*")


def _normalize(tok: str) -> str:
    return tok.lower().strip(".,!?;:\"'()[]{}")


def _align_to_ref(mt_tokens: List[str], ref_tokens: List[str]) -> List[bool]:
    """For each mt token, True if its lower-cased form appears in ref."""
    ref_set = {_normalize(t) for t in ref_tokens}
    return [_normalize(t) in ref_set for t in mt_tokens]


def lemma_ter_tags(mt: str, ref: str, direction: str) -> Tuple[List[str], List[str]]:
    """Returns (mt_tokens, tags). tag = 'O' if mt token's lemma is in ref's
    lemma set, else 'B-minor' (the conservative severity)."""
    if direction.endswith("-tr"):
        mt_an = tr_lemma.analyse_tr(mt)
        ref_an = tr_lemma.analyse_tr(ref)
        mt_lemmas = [lem for _, lem, _, _ in mt_an]
        ref_lemmas = {lem for _, lem, _, _ in ref_an}
        mt_tokens = [surf for surf, _, _, _ in mt_an]
    else:
        mt_tokens = mt.split()
        mt_lemmas = [t.lower() for t in mt_tokens]
        ref_lemmas = {t.lower() for t in ref.split()}
    tags = ["O" if lem in ref_lemmas else "B-minor" for lem in mt_lemmas]
    return mt_tokens, tags


def number_mismatch_tags(mt_tokens: List[str], src: str, ref: str) -> List[str]:
    src_ref_nums = set(NUM_RE.findall(src)) | set(NUM_RE.findall(ref))
    tags = []
    for t in mt_tokens:
        nums_in_t = NUM_RE.findall(t)
        if nums_in_t and not all(n in src_ref_nums for n in nums_in_t):
            tags.append("B-critical")
        else:
            tags.append("O")
    return tags


def proper_noun_tags(mt_tokens: List[str], src: str, ref: str,
                     direction: str) -> List[str]:
    """If mt-side is Turkish, use Zemberek to find proper-noun tokens. Otherwise
    fall back to capitalised-token heuristic."""
    if direction.endswith("-tr"):
        an = tr_lemma.analyse_tr(" ".join(mt_tokens))
        is_prop_per_token = []
        # analyse_tr re-tokenises -> realign by surface form
        an_iter = iter(an)
        for t in mt_tokens:
            entry = next(an_iter, None)
            is_prop_per_token.append(bool(entry and entry[3]))
    else:
        is_prop_per_token = [bool(t and t[0].isupper()) and t.lower() != t for t in mt_tokens]

    surface_in_src = {w.lower() for w in re.findall(r"\w+", src)}
    surface_in_ref = {w.lower() for w in re.findall(r"\w+", ref)}
    surface_known = surface_in_src | surface_in_ref

    tags = []
    for tok, is_prop in zip(mt_tokens, is_prop_per_token):
        if is_prop and tok.lower() not in surface_known:
            tags.append("B-major")
        else:
            tags.append("O")
    return tags


def compute_all_tags(src: str, mt: str, ref: str, direction: str) -> List[dict]:
    """Returns a list (length |mt_tokens|) of dicts:
        {'token': str, 'lemma_tag': str, 'num_tag': str, 'prop_tag': str}
    """
    mt_tokens, lemma_tags = lemma_ter_tags(mt, ref, direction)
    num_tags = number_mismatch_tags(mt_tokens, src, ref)
    prop_tags = proper_noun_tags(mt_tokens, src, ref, direction)
    return [
        {"token": t, "lemma_tag": l, "num_tag": n, "prop_tag": p}
        for t, l, n, p in zip(mt_tokens, lemma_tags, num_tags, prop_tags)
    ]


def fold_to_xcomet_label(per_word_tags: List[dict]) -> List[str]:
    """Fold the three channels into XCOMETMetric's BIO scheme. The harshest of
    {prop, num, lemma} wins. Returns 'O' or 'B-{minor,major,critical}'."""
    severity_rank = {"O": 0, "B-minor": 1, "B-major": 2, "B-critical": 3}
    folded = []
    for d in per_word_tags:
        best = "O"
        for k in ("lemma_tag", "num_tag", "prop_tag"):
            if severity_rank[d[k]] > severity_rank[best]:
                best = d[k]
        folded.append(best)
    return folded


def to_inline_span(mt_tokens: List[str], folded_tags: List[str]) -> str:
    """Produce the inline `<v>severity>...</v>` format that
    `UnifiedMetric.read_training_data` consumes."""
    out, i = [], 0
    while i < len(mt_tokens):
        if folded_tags[i].startswith("B-"):
            sev = folded_tags[i].split("-")[1]
            j = i
            while j < len(mt_tokens) and folded_tags[j] != "O":
                j += 1
            out.append(f"<v>{sev}>" + " ".join(mt_tokens[i:j]) + "</v>")
            i = j
        else:
            out.append(mt_tokens[i])
            i += 1
    return " ".join(out)
