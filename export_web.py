"""Bake the dashboard's numbers into web/data.json for the static site (Vercel).

    python export_web.py                 # demo data
    python export_web.py --data my_spotify_data   # your own history (the JSON then holds it!)

The static page can't train models, so everything it shows is computed here:
listening stats, model scores, feature importance, artist flows, and the top-10
next-song guesses after every song in the library.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from nextsong import pipeline
from nextsong.data import load_history
from nextsong.models import Context, context_now
from nextsong.synth import make_history
from nextsong.wrapped import rewind

FEATURE_LABELS = {
    "p_trans": "How often it followed the last song", "log_trans": "Times it followed (count)",
    "log_skip": "Followed the song before last", "p_artist_trans": "Artist-to-artist flow",
    "same_artist": "Same artist as last song", "is_prev": "Is the same song again",
    "in_session": "Already played this session", "log_pop": "All-time plays",
    "log_recent": "Plays in your last 200", "log_hours_since": "Time since you last played it",
    "hour_affinity": "Usually played at this hour",
}


def predictions_after_each_song(res: pipeline.Result, k: int = 10) -> dict:
    """Top-k guesses as if each song had just been played after the last play in the history."""
    model, plays = res.final, res.plays
    base, _ = context_now(plays)  # state right after the last real play
    last = plays["track"].iloc[-1]
    tr, ss = plays["track"].tolist(), plays["session"].tolist()
    followed: dict[str, Counter] = {}
    for i in range(1, len(tr)):
        if ss[i] == ss[i - 1]:
            followed.setdefault(tr[i - 1], Counter())[tr[i]] += 1

    out = {}
    for song in model.stats.ranked:
        if song == last:
            ctx = base
        else:
            recent = Counter(base.recent)
            recent[song] += 1
            ctx = Context(prev=song, prev2=base.prev, hour=base.hour, ts=base.ts,
                          session_tracks=base.session_tracks | {song}, recent=recent,
                          last_played={**base.last_played, song: base.ts})
        out[song] = {
            "guesses": [[t, round(s * 100, 2)] for t, s in model.scored(ctx, k)],
            "before": followed.get(song, Counter()).most_common(10),
        }
    return out


def artist_flows(plays: pd.DataFrame, n: int = 12) -> dict:
    top = plays["artist"].value_counts().head(n).index.tolist()
    ar, ss = plays["artist"].tolist(), plays["session"].tolist()
    flows = Counter()
    for i in range(1, len(ar)):
        if ss[i] == ss[i - 1] and ar[i - 1] in top and ar[i] in top:
            flows[(ar[i - 1], ar[i])] += 1
    return {"artists": top, "links": [[a, b, v] for (a, b), v in flows.items()]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="your own history; omit for demo data")
    ap.add_argument("--out", default="web/data.json")
    args = ap.parse_args()

    raw = load_history(args.data) if args.data else make_history()
    res = pipeline.run(raw)
    plays = res.plays

    weekly = plays.set_index("ts").resample("W")["track"].count()
    if len(weekly) > 3:
        weekly = weekly.iloc[1:-1]
    grid = (plays.assign(day=plays["ts"].dt.day_of_week, hour=plays["ts"].dt.hour)
            .pivot_table(index="day", columns="hour", values="track", aggfunc="count")
            .reindex(index=range(7), columns=range(24)).fillna(0))
    s = res.scores

    data = {
        "demo": not args.data,
        "range": [f"{plays['ts'].min():%d %b %Y}", f"{plays['ts'].max():%d %b %Y}"],
        "kpis": {
            "plays": len(plays), "songs": int(plays["track"].nunique()),
            "artists": int(plays["artist"].nunique()),
            "hours": round(plays["ms_played"].fillna(180_000).sum() / 3.6e6),
            "sessions": int(plays["session"].nunique()),
        },
        "weekly": {"x": [f"{d:%Y-%m-%d}" for d in weekly.index], "y": weekly.astype(int).tolist()},
        "top_artists": plays["artist"].value_counts().head(10).to_dict(),
        "heatmap": grid.astype(int).values.tolist(),
        "scores": {
            "models": s.index.tolist(),
            "columns": s.columns.tolist(),
            "values": (s * 100).round(1).values.tolist(),
            "n": s.attrs["n"], "repeat_rate": round(s.attrs["repeat_rate"] * 100),
            "coverage": round(s.attrs["coverage"] * 100),
        },
        "importance": [[FEATURE_LABELS.get(f, f), round(v * 100, 1)] for f, v in res.importance.items()],
        "flows": artist_flows(plays),
        "last_played": plays["track"].iloc[-1],
        "rewind": rewind(plays),
        "predictions": predictions_after_each_song(res),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {args.out} ({Path(args.out).stat().st_size / 1024:.0f} KB, "
          f"{len(data['predictions'])} songs with predictions)")


if __name__ == "__main__":
    main()
