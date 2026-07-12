"""End-to-end smoke test of the feature pipeline on real TR rows.

No model is loaded; this just runs Zemberek + chrF + tagging on 5 samples
from each direction so you can eyeball the output before kicking off the
full precompute step (which takes minutes).

Run from ft-scripts/ :
    python smoke_test.py
"""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from features import tr_lemma, sentence_level as sl, word_level_tags as wl


TR_FILE = os.path.join(os.path.dirname(__file__),
                       "..", "tr-datasets", "wmt-da-en-tr_tr-en.csv")


def show(direction: str, n: int = 3):
    df = pd.read_csv(TR_FILE)
    sub = df[df["lp"] == direction].sample(n, random_state=12).reset_index(drop=True)
    print(f"\n{'='*68}\n{direction}   ({len(df[df.lp==direction]):,} rows total)\n{'='*68}")
    for _, r in sub.iterrows():
        print(f"\nsrc:  {r.src}")
        print(f"mt:   {r.mt}")
        print(f"ref:  {r.ref}")
        print(f"raw_score = {r.raw}   z_score = {r['score']:.3f}")

        # 1. lemmas (Turkish side only)
        if direction.endswith("-tr"):
            print(f"  mt lemmas:  {tr_lemma.lemmatize_tr(str(r.mt))}")
            print(f"  ref lemmas: {tr_lemma.lemmatize_tr(str(r.ref))}")

        # 2. sentence-level features (no LaBSE — fast)
        chrf   = sl.chrf_pp(str(r.mt), str(r.ref))
        lenz   = sl.length_ratio_z(str(r.src), str(r.mt), direction)
        ter    = sl.lemma_ter(str(r.mt), str(r.ref), direction)
        print(f"  feats: chrF++={chrf:.3f}  lenz={lenz:+.2f}  lemma-TER={ter:.3f}")

        # 3. word-level tags + inline span
        tags = wl.compute_all_tags(str(r.src), str(r.mt), str(r.ref), direction)
        folded = wl.fold_to_xcomet_label(tags)
        inline = wl.to_inline_span([t["token"] for t in tags], folded)
        n_bad = sum(1 for t in folded if t != "O")
        print(f"  WL tags: {n_bad}/{len(folded)} tokens flagged")
        print(f"  inline:  {inline[:140]}{'...' if len(inline)>140 else ''}")


if __name__ == "__main__":
    print("Smoke test — features pipeline on real WMT-DA TR rows")
    show("en-tr", n=3)
    show("tr-en", n=3)
    print("\n[OK] feature pipeline produced output for all 6 samples.")
