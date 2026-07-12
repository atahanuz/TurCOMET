"""Score a held-out TR DA split with a checkpoint, print correlations.

Supports two modes:
  --features            evaluate the fine-tuned XCOMETFeatures with our SL features
  --baseline-xcomet     evaluate vanilla Unbabel/XCOMET-XL on the same rows

Usage:
    # Fine-tuned model
    python eval.py --ckpt outputs/ft-xcomet-xl-tr/best.ckpt \
                   --data ../tr-datasets/wmt-da-en-tr_tr-en.feats.test.csv \
                   --features

    # Baseline (uses XCOMET-XL ckpt directly)
    python eval.py --ckpt ../Unbabel_XCOMET-XL/checkpoints/model.ckpt \
                   --data ../tr-datasets/wmt-da-en-tr_tr-en.feats.test.csv \
                   --baseline-xcomet
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr, kendalltau

import model.xcomet_features as _   # registers + imports class
from model.xcomet_features import XCOMETFeatures


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--score-column", default="score_minmax",
                    help="gold column to correlate against (score_minmax or score)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--features", action="store_true",
                   help="evaluate XCOMETFeatures (with SL feature bottleneck)")
    g.add_argument("--baseline-xcomet", action="store_true",
                   help="evaluate plain Unbabel/XCOMET-XL on the same rows")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--out", default=None,
                    help="optional CSV path to dump per-row predictions")
    ap.add_argument("--regression-only", action="store_true",
                    help="Score = mean(regression head over 3 input segments). "
                         "Matches XCOMETMetric.validation_step (no MQM-from-spans blend). "
                         "Use this for apples-to-apples comparison vs val_kendall.")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    print(f"loaded {len(df):,} rows from {args.data}")
    gold = df[args.score_column].astype(float).tolist()

    if args.baseline_xcomet:
        from comet import load_from_checkpoint
        print(f"loading baseline XCOMET-XL: {args.ckpt}")
        m = load_from_checkpoint(args.ckpt)
        if args.regression_only:
            m.eval().cuda() if torch.cuda.is_available() and args.gpus > 0 else m.eval()
            # baseline uses plain mt; build records ourselves and call prepare_sample
            data = [
                {"src": str(s), "mt": str(t), "ref": str(r), "score": 0.0}
                for s, t, r in zip(df["src"], df["mt"], df["ref"])
            ]
            preds = _regression_only_predict(m, data, args.batch_size)
        else:
            # baseline takes plain mt (not the inline-tagged mt_tagged)
            data = [
                {"src": str(s), "mt": str(t), "ref": str(r)}
                for s, t, r in zip(df["src"], df["mt"], df["ref"])
            ]
            out = m.predict(data, batch_size=args.batch_size, gpus=args.gpus)
            preds = list(out.scores)
    else:
        print(f"loading XCOMETFeatures: {args.ckpt}")
        m = XCOMETFeatures.load_from_checkpoint(args.ckpt, strict=False)
        m.eval()
        m = m.cuda() if torch.cuda.is_available() and args.gpus > 0 else m
        data = m.read_validation_data(args.data)
        if args.regression_only:
            preds = _regression_only_predict(m, data, args.batch_size)
        else:
            from torch.utils.data import DataLoader
            dl = DataLoader(
                data, batch_size=args.batch_size,
                collate_fn=lambda x: m.prepare_sample(x, stage="predict"),
                num_workers=2,
            )
            preds = []
            device = next(m.parameters()).device
            with torch.no_grad():
                for batch in dl:
                    # batch is a list of input dicts; predict_step does the XCOMET-style
                    # weighted-sum + MQM-from-spans blend.
                    out = m.predict_step(_move_to(batch, device))
                    preds.extend(out["scores"].float().cpu().tolist())

    n = min(len(preds), len(gold))
    preds, gold = preds[:n], gold[:n]
    rp = pearsonr(preds, gold)[0]
    rs = spearmanr(preds, gold)[0]
    rk = kendalltau(preds, gold)[0]
    print(f"\nResults on {n:,} rows, gold = {args.score_column}:")
    print(f"  pearson:  {rp:+.4f}")
    print(f"  spearman: {rs:+.4f}")
    print(f"  kendall:  {rk:+.4f}")

    if args.out:
        df.iloc[:n].assign(pred=preds).to_csv(args.out, index=False)
        print(f"  per-row predictions -> {args.out}")


def _move_to(batch, device):
    if isinstance(batch, (list, tuple)):
        return [_move_to(b, device) for b in batch]
    if isinstance(batch, dict):
        return {k: _move_to(v, device) for k, v in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return batch


def _regression_only_predict(m, data, batch_size):
    """Score = mean of regression-head outputs over the 3 XCOMET input segments.
    Matches XCOMETMetric.validation_step (no MQM-from-spans blend)."""
    from torch.utils.data import DataLoader
    dl = DataLoader(
        data, batch_size=batch_size,
        collate_fn=lambda x: m.prepare_sample(x, stage="predict"),
        num_workers=0,
    )
    preds = []
    device = next(m.parameters()).device
    with torch.no_grad():
        for batch in dl:
            batch = _move_to(batch, device)
            seg_scores = [m.forward(**seg).score for seg in batch]
            scores = torch.stack(seg_scores, dim=0).mean(dim=0)
            preds.extend(scores.float().cpu().tolist())
    return preds


if __name__ == "__main__":
    main()
