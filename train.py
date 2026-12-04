"""Train and evaluate next-song models.

    python train.py --synthetic                 # demo on generated data
    python train.py --data path/to/my_spotify_data
    python train.py --data plays.csv --choices-only
"""

from __future__ import annotations

import argparse
import pickle
import time

import pandas as pd

from nextsong import pipeline
from nextsong.data import load_history
from nextsong.synth import make_history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="Spotify export folder/file, or a CSV with timestamp,artist,track")
    src.add_argument("--synthetic", action="store_true", help="use generated demo data")
    ap.add_argument("--min-seconds", type=int, default=30, help="ignore plays shorter than this (default 30)")
    ap.add_argument("--choices-only", action="store_true",
                    help="keep only plays you started yourself (Spotify extended history only)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="most recent share of sessions held out")
    ap.add_argument("--max-eval", type=int, default=20_000, help="cap on test predictions scored")
    ap.add_argument("--out", default="model.pkl", help="where to save the final model")
    args = ap.parse_args()

    t0 = time.time()
    raw = make_history() if args.synthetic else load_history(args.data)
    r = pipeline.run(raw, args.min_seconds, args.choices_only, args.test_frac, args.max_eval)
    plays = r.plays

    print(f"{len(plays):,} plays | {plays['track'].nunique():,} tracks | "
          f"{plays['session'].nunique():,} sessions | {plays['ts'].min():%Y-%m-%d} -> {plays['ts'].max():%Y-%m-%d}")
    print(f"train: {len(r.train):,} plays up to {r.train['ts'].max():%Y-%m-%d} | "
          f"test: {len(r.test):,} plays after that\n")
    if args.synthetic:
        print("NOTE: synthetic data - these scores show the pipeline works, not how well it knows *you*.\n")

    a = r.scores.attrs
    print(f"Scored {a['n']:,} next-song predictions in the test period.")
    print(f"  {a['repeat_rate']:.0%} of them were the same song again; "
          f"{a['coverage']:.0%} were songs seen during training (the ceiling for every model).\n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(r.scores.to_string())

    print("\nWhat the ranker relies on (drop in hit@10 when the feature is shuffled):")
    for f, v in r.importance.items():
        print(f"  {f:<16} {v:+.3f}")

    with open(args.out, "wb") as fh:
        pickle.dump({"model": r.final, "plays": plays}, fh)
    print(f"\nSaved model trained on all {len(plays):,} plays to {args.out}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
