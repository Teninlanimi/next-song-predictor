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

from nextsong.data import add_sessions, clean, load_history, time_split
from nextsong.evaluate import evaluate
from nextsong.models import Markov, Popularity, Ranker, RecentPopularity, RepeatLast, Stats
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
    plays = make_history() if args.synthetic else load_history(args.data)
    plays = add_sessions(clean(plays, min_ms=args.min_seconds * 1000, choices_only=args.choices_only))
    train, test = time_split(plays, args.test_frac)
    print(f"{len(plays):,} plays | {plays['track'].nunique():,} tracks | "
          f"{plays['session'].nunique():,} sessions | {plays['ts'].min():%Y-%m-%d} -> {plays['ts'].max():%Y-%m-%d}")
    print(f"train: {len(train):,} plays up to {train['ts'].max():%Y-%m-%d} | "
          f"test: {len(test):,} plays after that\n")
    if args.synthetic:
        print("NOTE: synthetic data - these scores show the pipeline works, not how well it knows *you*.\n")

    stats = Stats(train)
    ranker = Ranker()
    models = [m.fit(stats, train) for m in (Popularity(), RecentPopularity(), RepeatLast(), Markov(), ranker)]

    test_mask = pd.Series(False, index=plays.index)
    test_mask[test.index] = True
    table = evaluate(models, plays, test_mask, known=set(train["track"]), max_contexts=args.max_eval)

    a = table.attrs
    print(f"Scored {a['n']:,} next-song predictions in the test period.")
    print(f"  {a['repeat_rate']:.0%} of them were the same song again; "
          f"{a['coverage']:.0%} were songs seen during training (the ceiling for every model).\n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(table.to_string())

    print("\nWhat the ranker relies on (drop in hit@10 when the feature is shuffled):")
    imp = ranker.feature_importance(stats, test)
    for f, v in imp.items():
        print(f"  {f:<16} {v:+.3f}")

    # Final model: refit on everything so predictions use your latest listening.
    full_stats = Stats(plays)
    final = Ranker().fit(full_stats, plays)
    with open(args.out, "wb") as fh:
        pickle.dump({"model": final, "plays": plays}, fh)
    print(f"\nSaved model trained on all {len(plays):,} plays to {args.out}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
