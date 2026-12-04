"""Load listening history into one tidy table, clean it, and split it into sessions.

Every loader returns a DataFrame with these columns, one row per play:

    ts            pandas Timestamp (UTC, tz-naive), when the play happened
    artist        str
    track_name    str
    track         str, unique key: "artist - track_name"
    ms_played     float, NaN if the source doesn't record it
    skipped       float (1.0 / 0.0), NaN if unknown
    reason_start  str, why the track started (Spotify extended history only)

Supported sources:
  * Spotify "Account data"   -> StreamingHistory_music_*.json  (endTime, artistName, trackName, msPlayed)
  * Spotify "Extended history" -> Streaming_History_Audio_*.json (ts, master_metadata_*, ms_played, ...)
  * Any CSV with columns timestamp, artist, track (e.g. a Last.fm / Apple Music / Boomplay export
    renamed to those three columns)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["ts", "artist", "track_name", "track", "ms_played", "skipped", "reason_start"]

# Spotify's extended history marks plays the listener picked themselves. Everything else
# (trackdone = autoplay continued, fwdbtn = skipped into it, ...) was not really a "choice".
CHOICE_REASONS = {"clickrow", "playbtn", "remote", "appload"}


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for col in COLUMNS:
        if col not in df:
            df[col] = np.nan
    df["artist"] = df["artist"].astype(str).str.strip()
    df["track_name"] = df["track_name"].astype(str).str.strip()
    df["track"] = df["artist"] + " - " + df["track_name"]
    # exports mix formats ("2026-01-01 10:00" vs "2026-01-01T10:00:00Z"), so parse each value
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="mixed").dt.tz_localize(None)
    df["ms_played"] = pd.to_numeric(df["ms_played"], errors="coerce")
    df["skipped"] = pd.to_numeric(df["skipped"].map(
        lambda v: np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(bool(v))
    ), errors="coerce")
    return df[COLUMNS].sort_values("ts", kind="stable").reset_index(drop=True)


def _load_spotify_json(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=COLUMNS)
    sample = records[0]
    if "master_metadata_track_name" in sample or "ts" in sample:  # extended history
        df = pd.DataFrame.from_records(records)
        df = df[df["master_metadata_track_name"].notna()]  # drops podcasts/audiobooks
        df = df.rename(columns={
            "master_metadata_album_artist_name": "artist",
            "master_metadata_track_name": "track_name",
        })
        return df
    if "trackName" in sample:  # account-data history
        df = pd.DataFrame.from_records(records)
        return df.rename(columns={
            "endTime": "ts", "artistName": "artist", "trackName": "track_name", "msPlayed": "ms_played",
        })
    raise ValueError("Unrecognised Spotify JSON format (no 'ts' or 'trackName' field).")


def load_history(path: str | Path) -> pd.DataFrame:
    """Load a file or a folder of files (JSON and/or CSV) into the standard play table."""
    path = Path(path)
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    frames = []
    for f in files:
        suffix = f.suffix.lower()
        if suffix == ".json":
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                try:
                    frames.append(_load_spotify_json(data))
                except ValueError:
                    continue  # some other JSON in the export folder (e.g. Playlists.json)
        elif suffix == ".csv":
            df = pd.read_csv(f)
            df.columns = [c.strip().lower() for c in df.columns]
            rename = {"timestamp": "ts", "date": "ts", "time": "ts", "track": "track_name",
                      "title": "track_name", "song": "track_name"}
            df = df.rename(columns=rename)
            missing = {"ts", "artist", "track_name"} - set(df.columns)
            if missing:
                raise ValueError(f"{f.name}: CSV needs columns timestamp, artist, track (missing {missing})")
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No listening history found in {path}")
    return _finish(pd.concat(frames, ignore_index=True))


def clean(plays: pd.DataFrame, min_ms: int = 30_000, choices_only: bool = False) -> pd.DataFrame:
    """Drop plays too short to count as a listen; optionally keep only listener-initiated plays.

    choices_only needs Spotify extended history (reason_start); it is ignored otherwise.
    """
    df = plays
    known = df["ms_played"].notna()
    df = df[~known | (df["ms_played"] >= min_ms)]
    if choices_only and df["reason_start"].notna().any():
        df = df[df["reason_start"].isin(CHOICE_REASONS)]
    # collapse exact duplicate rows (same track at the same second) that exports sometimes contain
    df = df.drop_duplicates(subset=["ts", "track"])
    return df.reset_index(drop=True)


def add_sessions(plays: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    """Number listening sessions: a new session starts after `gap_minutes` of silence."""
    df = plays.sort_values("ts", kind="stable").reset_index(drop=True)
    new = df["ts"].diff() > pd.Timedelta(minutes=gap_minutes)
    df["session"] = new.cumsum().astype(int)
    df["pos_in_session"] = df.groupby("session").cumcount()
    return df


def time_split(plays: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split on session boundaries: train on the past, test on the future.

    Splitting by time (not at random) is what stops the model from peeking at plays that
    happen after the one it is predicting.
    """
    sessions = plays["session"].unique()
    cut = sessions[int(len(sessions) * (1 - test_frac))]
    return plays[plays["session"] < cut].copy(), plays[plays["session"] >= cut].copy()
