"""Add SL features + inline WL tags as new columns on a DA CSV.

Input columns expected:  lp, src, mt, ref, score, raw, annotators, domain, year
Output columns added:
    feat_chrfpp, feat_labse, feat_lenz, feat_lemmater, feat_dir_entr  (SL)
    mt_tagged                                                          (WL, inline <v>...</v>)
    score_minmax                                                       (BLEURT-20 scaling)

Run:
    python -m features.precompute --in ../tr-datasets/wmt-da-en-tr_tr-en.csv \
                                  --out ../tr-datasets/wmt-da-en-tr_tr-en.feats.csv \
                                  [--no-labse]   # skip the heavy LaBSE feature
"""
from __future__ import annotations
import argparse
import os
import sys
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import sentence_level as sl
from features import word_level_tags as wl


def minmax_scale_bleurt20(df: pd.DataFrame) -> pd.Series:
    """BLEURT-20 trick: μ of z-scores where every annotator gave 0 → min,
    μ where every annotator gave 100 → max. Clip to [0, 1]."""
    multi = df[df["annotators"] > 1]
    z_min = multi.loc[multi["raw"] == 0,   "score"].mean()
    z_max = multi.loc[multi["raw"] == 100, "score"].mean()
    if pd.isna(z_min) or pd.isna(z_max) or z_max == z_min:
        # Fall back: use empirical quantiles (TR data has very few 0/100 annot. items)
        z_min = df["score"].quantile(0.02)
        z_max = df["score"].quantile(0.98)
    print(f"[bleurt-20 scale] z_min={z_min:.3f}  z_max={z_max:.3f}")
    s = (df["score"] - z_min) / (z_max - z_min)
    return s.clip(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in",  dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-labse", action="store_true",
                    help="skip LaBSE (use 0.0 placeholder)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only process first N rows (smoke test)")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"loaded {len(df):,} rows from {args.inp}")

    # Sentence-level features ------------------------------------------------
    print("computing chrF++, length-ratio z, lemma-TER ...")
    chrfs, lenzs, ters = [], [], []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        chrfs.append(sl.chrf_pp(str(r.mt), str(r.ref)))
        lenzs.append(sl.length_ratio_z(str(r.src), str(r.mt), r.lp))
        ters.append(sl.lemma_ter(str(r.mt), str(r.ref), r.lp))
    df["feat_chrfpp"]   = chrfs
    df["feat_lenz"]     = lenzs
    df["feat_lemmater"] = ters
    df["feat_dir_entr"] = (df["lp"] == "en-tr").astype(float)

    if args.no_labse:
        df["feat_labse"] = 0.0
        print("skipped LaBSE (placeholder 0.0)")
    else:
        print("computing LaBSE cos(src, mt) in batches of 32 ...")
        df["feat_labse"] = sl.labse_cos_batch(df["src"].astype(str).tolist(),
                                              df["mt"].astype(str).tolist())

    # Word-level inline tags -------------------------------------------------
    print("tagging MT words (lemma-TER + num + proper-noun) ...")
    inline = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        tags = wl.compute_all_tags(str(r.src), str(r.mt), str(r.ref), r.lp)
        toks = [t["token"] for t in tags]
        folded = wl.fold_to_xcomet_label(tags)
        inline.append(wl.to_inline_span(toks, folded))
    df["mt_tagged"] = inline

    # Score scaling ----------------------------------------------------------
    df["score_minmax"] = minmax_scale_bleurt20(df)

    keep = ["lp", "src", "mt", "mt_tagged", "ref",
            "score", "score_minmax", "raw", "annotators", "domain", "year",
            *sl.FEATURE_NAMES]
    df[keep].to_csv(args.out, index=False)
    print(f"wrote {len(df):,} rows -> {args.out}")


if __name__ == "__main__":
    main()
