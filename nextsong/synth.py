"""Generate a fake but realistic-looking listening history so the pipeline runs end to end
before you have your own export. The numbers it produces say nothing about real listeners.

Behaviours built in (the things a next-song model should be able to pick up):
  * a small library with a long tail: a few favourite tracks get most plays
  * moods: each session has a mood (e.g. afrobeats / gospel / chill) that picks the genre
  * artist runs: after a song you often stay on the same artist
  * album order: sometimes the next track is the next one on the album
  * repeats: sometimes the same song again
  * time of day: some moods are likelier in the morning, others at night
  * drift: favourites change slowly over the months
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GENRES = {
    "afrobeats": (7, 18),   # (preferred hour start, preferred hour end)
    "gospel": (5, 10),
    "alte": (18, 24),
    "rnb": (20, 24),
    "hiphop": (12, 20),
    "amapiano": (16, 23),
}


def make_history(n_days: int = 365, seed: int = 0, start: str = "2025-12-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- library: genres -> artists -> albums -> tracks
    tracks = []  # (artist, track_name, genre, album_id, pos_on_album)
    album_id = 0
    for genre in GENRES:
        for a in range(rng.integers(5, 9)):
            artist = f"{genre.title()} Artist {a + 1}"
            for _ in range(rng.integers(1, 4)):
                n = int(rng.integers(4, 12))
                for p in range(n):
                    tracks.append((artist, f"Song {album_id}-{p + 1}", genre, album_id, p))
                album_id += 1
    lib = pd.DataFrame(tracks, columns=["artist", "track_name", "genre", "album", "pos"])
    n_tracks = len(lib)
    genres = list(GENRES)

    # long-tail base preference per track; refreshed slowly to simulate taste drift
    def fresh_pref():
        return rng.pareto(1.2, n_tracks) + 0.05

    pref = fresh_pref()
    genre_idx = {g: np.flatnonzero(lib["genre"].values == g) for g in genres}
    artist_idx = {a: np.flatnonzero(lib["artist"].values == a) for a in lib["artist"].unique()}
    next_on_album = {}
    for i, (alb, pos) in enumerate(zip(lib["album"], lib["pos"])):
        nxt = np.flatnonzero((lib["album"].values == alb) & (lib["pos"].values == pos + 1))
        if len(nxt):
            next_on_album[i] = int(nxt[0])

    rows = []
    t0 = pd.Timestamp(start)
    for day in range(n_days):
        if day % 30 == 0 and day:
            pref = 0.85 * pref + 0.15 * fresh_pref()  # drift
        for _ in range(rng.poisson(2.2)):
            hour = int(rng.choice(24, p=_hour_weights()))
            minute = int(rng.integers(0, 60))
            t = t0 + pd.Timedelta(days=day, hours=hour, minutes=minute)

            # session mood depends on hour of day
            w = np.array([1.0 + 3.0 * (lo <= hour < hi) for lo, hi in GENRES.values()])
            mood = genres[rng.choice(len(genres), p=w / w.sum())]
            pool = genre_idx[mood]

            cur = int(rng.choice(pool, p=pref[pool] / pref[pool].sum()))
            for _ in range(max(1, int(rng.geometric(1 / 9)))):
                rows.append((t, lib.at[cur, "artist"], lib.at[cur, "track_name"]))
                t += pd.Timedelta(seconds=int(rng.normal(200, 35)))
                r = rng.random()
                if r < 0.08:
                    nxt = cur                                    # repeat
                elif r < 0.25 and cur in next_on_album:
                    nxt = next_on_album[cur]                     # album order
                elif r < 0.55:
                    cand = artist_idx[lib.at[cur, "artist"]]     # same artist
                    nxt = int(rng.choice(cand, p=pref[cand] / pref[cand].sum()))
                elif r < 0.93:
                    nxt = int(rng.choice(pool, p=pref[pool] / pref[pool].sum()))  # same mood
                else:
                    nxt = int(rng.choice(n_tracks, p=pref / pref.sum()))          # anything
                cur = nxt

    df = pd.DataFrame(rows, columns=["ts", "artist", "track_name"])
    df["ms_played"] = 180_000.0
    df["track"] = df["artist"] + " - " + df["track_name"]
    df["skipped"] = np.nan
    df["reason_start"] = np.nan
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def _hour_weights() -> np.ndarray:
    w = np.ones(24) * 0.3
    w[6:9] = 1.5     # morning commute
    w[12:14] = 1.0   # lunch
    w[17:23] = 2.0   # evening
    return w / w.sum()
