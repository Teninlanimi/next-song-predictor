"""Show the songs the model thinks you'll play next.

    python predict.py                      # after the last play in your history
    python predict.py --after "Artist - Song"   # pretend you just played this
"""

from __future__ import annotations

import argparse
import pickle

import pandas as pd

from nextsong.models import context_now


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model.pkl")
    ap.add_argument("--after", help='track you just played, as "Artist - Song name"')
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    with open(args.model, "rb") as fh:
        saved = pickle.load(fh)
    model, plays = saved["model"], saved["plays"]

    if args.after:
        known = model.stats.artist_of
        match = next((t for t in known if t.lower() == args.after.lower()), None)
        if match is None:
            hits = [t for t in known if args.after.lower() in t.lower()][:5]
            raise SystemExit(f'"{args.after}" is not in your history.' +
                             (f" Did you mean: {', '.join(hits)}?" if hits else ""))
        last = plays.iloc[-1]
        extra = pd.DataFrame([{**last.to_dict(), "ts": last["ts"] + pd.Timedelta(minutes=3),
                               "track": match, "artist": known[match]}])
        plays = pd.concat([plays, extra], ignore_index=True)

    ctx, in_session = context_now(plays)
    print(f"Last played: {ctx.prev}")
    if not in_session:
        print("(more than 30 min ago, so this is a guess for the start of a new session)")
    print(f"\nTop {args.k} guesses for your next song:")
    for i, t in enumerate(model.predict(ctx, args.k), 1):
        print(f"  {i:>2}. {t}")


if __name__ == "__main__":
    main()
