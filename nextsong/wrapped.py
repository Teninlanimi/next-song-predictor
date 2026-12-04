"""Year-in-review ("Rewind") stats: the fun summary cards for a listening history."""

from __future__ import annotations

from collections import Counter

import pandas as pd

DEFAULT_MS = 180_000  # assume a 3-minute play when the source doesn't record duration


def _personality(hours: pd.Series) -> tuple[str, str]:
    share = lambda hs: hours.isin(hs).mean()
    night, morning = share([21, 22, 23, 0, 1, 2, 3, 4]), share([5, 6, 7, 8, 9, 10])
    if night >= 0.35:
        return "Night Owl", "Most of your music happens after 9pm. The quiet hours are yours."
    if morning >= 0.30:
        return "Early Bird", "You start the day with a soundtrack: lots of plays before 11am."
    if share([17, 18, 19, 20]) >= 0.35:
        return "Evening Unwinder", "Music is how you wind down: your plays peak between 5pm and 9pm."
    return "All-Day Listener", "There's no off switch. Your listening is spread right across the day."


def rewind(plays: pd.DataFrame, top_n: int = 5) -> dict:
    """Summary stats for the last 12 months of `plays` (needs ts, artist, track_name, track, session)."""
    end = plays["ts"].max()
    df = plays[plays["ts"] > end - pd.DateOffset(months=12)].copy()
    df["ms"] = df["ms_played"].fillna(DEFAULT_MS)
    minutes = int(df["ms"].sum() / 60_000)

    by_artist = df.groupby("artist").agg(plays=("track", "size"), ms=("ms", "sum")).sort_values("plays", ascending=False)
    by_song = (df.groupby(["track", "track_name", "artist"]).size().sort_values(ascending=False)
               .reset_index(name="plays"))

    df["day"] = df["ts"].dt.date
    per_day = df.groupby(["day", "track"]).size().sort_values(ascending=False)
    (rep_day, rep_track), rep_count = per_day.index[0], int(per_day.iloc[0])

    sess = df.groupby("session").agg(start=("ts", "min"), end=("ts", "max"), songs=("track", "size"),
                                     ms=("ms", "sum"))
    sess["minutes"] = ((sess["end"] - sess["start"]).dt.total_seconds() + sess["ms"] / 1000 / sess["songs"]) / 60
    longest = sess.sort_values("minutes", ascending=False).iloc[0]

    months = df.groupby(df["ts"].dt.to_period("M")).size()
    top_month = months.idxmax()

    tr, ss = df["track"].tolist(), df["session"].tolist()
    pairs = Counter((tr[i - 1], tr[i]) for i in range(1, len(tr)) if ss[i] == ss[i - 1] and tr[i] != tr[i - 1])
    (pa, pb), pcount = pairs.most_common(1)[0] if pairs else ((None, None), 0)

    name_of = dict(zip(by_song["track"], by_song["track_name"]))
    artist_of = dict(zip(by_song["track"], by_song["artist"]))
    persona, persona_text = _personality(df["ts"].dt.hour)
    top10_share = by_song["plays"].head(10).sum() / len(df)

    return {
        "range": [f"{df['ts'].min():%b %Y}", f"{end:%b %Y}"],
        "minutes": minutes,
        "days": round(minutes / 1440, 1),
        "plays": len(df),
        "songs": int(df["track"].nunique()),
        "artists": int(df["artist"].nunique()),
        "top_artists": [{"name": a, "plays": int(r.plays), "minutes": int(r.ms / 60_000)}
                        for a, r in by_artist.head(top_n).iterrows()],
        "top_artist_share": round(100 * by_artist["plays"].iloc[0] / len(df), 1),
        "top_songs": [{"name": r.track_name, "artist": r.artist, "plays": int(r.plays)}
                      for r in by_song.head(top_n).itertuples()],
        "top_month": {"name": top_month.strftime("%B"), "plays": int(months.max())},
        "busiest_day": df["ts"].dt.day_name().value_counts().idxmax(),
        "peak_hour": int(df["ts"].dt.hour.value_counts().idxmax()),
        "on_repeat": {"name": name_of[rep_track], "artist": artist_of[rep_track], "count": rep_count,
                      "date": f"{pd.Timestamp(rep_day):%d %B}"},
        "longest_session": {"minutes": int(longest["minutes"]), "songs": int(longest["songs"]),
                            "date": f"{longest['start']:%d %B}"},
        "favourite_move": {"from": name_of.get(pa), "from_artist": artist_of.get(pa),
                           "to": name_of.get(pb), "to_artist": artist_of.get(pb), "count": pcount},
        "persona": persona,
        "persona_text": persona_text,
        "loyalty": round(100 * top10_share),
    }
