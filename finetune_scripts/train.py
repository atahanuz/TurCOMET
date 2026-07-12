"""Direct Lightning driver to fine-tune XCOMETFeatures on TR DA data.

We bypass comet's `train_command` because `comet.cli.train.initialize_model`
only knows about the four named config keys (regression_metric, ranking_metric,
referenceless_regression_metric, unified_metric) -- it has no path for our
`XCOMETFeatures` subclass. Lightning's Trainer.fit(model) works directly so we
use that.

Usage:
    python train.py \
        --ckpt ../Unbabel_XCOMET-XL/checkpoints/model.ckpt \
        --train ../tr-datasets/wmt-da-en-tr_tr-en.feats.train.csv \
        --val   ../tr-datasets/wmt-da-en-tr_tr-en.feats.val.csv \
        --out-dir outputs/ft-xcomet-xl-tr \
        --batch-size 16 --accum 2 --max-epochs 2

Run `python train.py --help` for the full flag list.
"""
from __future__ import annotations
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import pytorch_lightning as ptl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

import model.xcomet_features  # noqa: F401  side-effect: register
from model.xcomet_features import XCOMETFeatures


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Path to XCOMET-XL model.ckpt")
    ap.add_argument("--train", required=True, help="CSV with precomputed features (train split)")
    ap.add_argument("--val", required=True, help="CSV with precomputed features (val split)")
    ap.add_argument("--out-dir", default="outputs/ft-xcomet-xl-tr")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--max-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2,
                    help="accumulate_grad_batches; effective batch = batch_size * accum")
    ap.add_argument("--encoder-lr", type=float, default=5e-8)
    ap.add_argument("--head-lr",    type=float, default=5e-7)
    ap.add_argument("--feature-lr", type=float, default=1e-4)
    ap.add_argument("--feature-dim",    type=int, default=5)
    ap.add_argument("--bottleneck-dim", type=int, default=64)
    ap.add_argument("--score-column", default="score_minmax")
    ap.add_argument("--nr-frozen-epochs", type=float, default=0.5,
                    help="fraction of first epoch with encoder frozen")
    ap.add_argument("--loss-lambda", type=float, default=0.1,
                    help="weight on word-level CE loss vs sentence regression")
    ap.add_argument("--max-train-rows", type=int, default=None,
                    help="cap training data for fast smoke runs")
    ap.add_argument("--val-check-interval", type=float, default=0.5,
                    help="how often during one epoch to run validation")
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--monitor", default="val_kendall")
    ap.add_argument("--limit-train-batches", type=float, default=1.0)
    ap.add_argument("--only-bottleneck", action="store_true",
                    help="Freeze every module except feature_bottleneck. "
                         "Since the bottleneck is zero-init residual, the model "
                         "starts numerically equal to the baseline checkpoint and "
                         "can only improve as the bottleneck learns to add signal.")
    ap.add_argument("--use-plain-mt", action="store_true",
                    help="Feed the raw mt column to the model (skip the "
                         "mt_tagged rename in read_training_data). The "
                         "<v>severity>...</v> markers in mt_tagged shift the "
                         "encoder representation in ways the model can't make "
                         "sense of (annotations are not parsed back out), so "
                         "for stable training/inference, prefer plain mt.")
    return ap


def maybe_cap_train(path: str, max_rows: int) -> str:
    """If --max-train-rows is set, write a smaller CSV and return that path."""
    if max_rows is None:
        return path
    import pandas as pd
    df = pd.read_csv(path)
    if len(df) <= max_rows:
        return path
    capped = path.replace(".csv", f".cap{max_rows}.csv")
    df.sample(n=max_rows, random_state=12).to_csv(capped, index=False)
    print(f"[train.py] capped train data to {max_rows} rows -> {capped}")
    return capped


def main():
    args = build_argparser().parse_args()
    ptl.seed_everything(args.seed)

    train_path = maybe_cap_train(args.train, args.max_train_rows)

    print(f"[train.py] loading XCOMET-XL ckpt from {args.ckpt} ...")
    t0 = time.time()
    model = XCOMETFeatures.load_from_checkpoint(
        args.ckpt,
        strict=False,
        # ----- new XCOMETFeatures hparams -----
        feature_dim=args.feature_dim,
        bottleneck_dim=args.bottleneck_dim,
        feature_lr=args.feature_lr,
        score_column=args.score_column,
        use_tagged_mt=(not args.use_plain_mt),
        # ----- override XCOMETMetric hparams to fine-tune-friendly values -----
        train_data=[train_path],
        validation_data=[args.val],
        batch_size=args.batch_size,
        encoder_learning_rate=args.encoder_lr,
        learning_rate=args.head_lr,
        nr_frozen_epochs=args.nr_frozen_epochs,
        loss_lambda=args.loss_lambda,
        keep_embeddings_frozen=True,
        load_pretrained_weights=False,   # we're loading the trained ckpt, not from HF
    )
    print(f"[train.py] checkpoint loaded in {time.time()-t0:.1f}s")
    print(f"[train.py] total params: {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    if args.only_bottleneck:
        # Freeze every module except feature_bottleneck.
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("feature_bottleneck.")
        print("[train.py] --only-bottleneck: trainable params =")
        for name, p in model.named_parameters():
            if p.requires_grad:
                print(f"    {name}: {tuple(p.shape)} = {p.numel()}")

    print(f"[train.py] trainable:    {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e9:.4f}B")

    os.makedirs(args.out_dir, exist_ok=True)
    callbacks = [
        EarlyStopping(
            monitor=args.monitor, min_delta=0.0, patience=args.patience,
            mode="max", strict=True,
        ),
        ModelCheckpoint(
            dirpath=args.out_dir,
            filename="{epoch}-{step}-{" + args.monitor + ":.3f}",
            monitor=args.monitor, mode="max",
            save_top_k=1, save_last=False, save_weights_only=False, verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = ptl.Trainer(
        accelerator="gpu",
        devices=1,
        precision=args.precision,
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.accum,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        val_check_interval=args.val_check_interval,
        log_every_n_steps=25,
        callbacks=callbacks,
        num_sanity_val_steps=2,
        limit_train_batches=args.limit_train_batches,
        default_root_dir=args.out_dir,
    )

    trainer.fit(model)
    print("[train.py] done.")


if __name__ == "__main__":
    main()
