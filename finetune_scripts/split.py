"""Stratified train/val/test split of the Turkish DA feature file.

Usage:
    python split.py --in  ../tr-datasets/wmt-da-en-tr_tr-en.feats.csv \
                    --out-dir ../tr-datasets \
                    --val-frac 0.05 --test-frac 0.05 --seed 12

Writes:  *.feats.train.csv  *.feats.val.csv  *.feats.test.csv
"""
import argparse, os
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac",  type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    df["strat"] = df["lp"] + "_" + df["year"].astype(str)
    train, rest = train_test_split(df, test_size=args.val_frac + args.test_frac,
                                   stratify=df["strat"], random_state=args.seed)
    val, test = train_test_split(rest, test_size=args.test_frac /
                                 (args.val_frac + args.test_frac),
                                 stratify=rest["strat"], random_state=args.seed)
    base = os.path.basename(args.inp).removesuffix(".csv")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        out = os.path.join(args.out_dir, f"{base}.{name}.csv")
        part.drop(columns=["strat"]).to_csv(out, index=False)
        print(f"  {name:5}  {len(part):>6,}  -> {out}")


if __name__ == "__main__":
    main()
