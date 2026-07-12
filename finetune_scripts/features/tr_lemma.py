"""Thin Zemberek wrapper that produces lemma/POS/morph for Turkish.

Heavy: TurkishMorphology takes ~3 s to initialise. Use the module-level
singleton via `get_morphology()` so it's loaded once per process.
"""
from __future__ import annotations
import functools
import re
from typing import List, Tuple

_WORD_RE = re.compile(r"[\wçğıöşüÇĞİÖŞÜ]+|[^\s\w]", re.UNICODE)


@functools.lru_cache(maxsize=1)
def get_morphology():
    from zemberek import TurkishMorphology
    return TurkishMorphology.create_with_defaults()


def tokenize_tr(text: str) -> List[str]:
    """Whitespace + punctuation tokenisation that keeps Turkish chars intact."""
    return _WORD_RE.findall(text or "")


def lemmatize_tr(text: str) -> List[str]:
    """Return one lemma per token. Falls back to the surface form if Zemberek
    can't analyse a word (proper names, code-switches, typos)."""
    m = get_morphology()
    out = []
    for tok in tokenize_tr(text):
        an = m.analyze(tok)
        first = next(iter(an), None)
        if first is None or first.is_unknown():
            out.append(tok.lower())
        else:
            out.append(first.item.lemma.lower())
    return out


def analyse_tr(text: str) -> List[Tuple[str, str, str, bool]]:
    """Per token: (surface, lemma, primary_pos, is_proper).
    `is_proper` is True for proper nouns (Zemberek's `Prop` secondary tag)."""
    m = get_morphology()
    out = []
    for tok in tokenize_tr(text):
        an = m.analyze(tok)
        first = next(iter(an), None)
        if first is None or first.is_unknown():
            out.append((tok, tok.lower(), "UNK", False))
            continue
        item = first.item
        pos = item.primary_pos.value
        is_prop = "Prop" in (item.secondary_pos.value or "")
        out.append((tok, item.lemma.lower(), pos, is_prop))
    return out
