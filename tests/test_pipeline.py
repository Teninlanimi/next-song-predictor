import json

import pandas as pd

from nextsong.data import add_sessions, clean, load_history, time_split
from nextsong.models import Markov, Stats, context_now, iter_contexts
from nextsong.synth import make_history


def test_loads_both_spotify_formats_and_csv(tmp_path):
    (tmp_path / "StreamingHistory_music_0.json").write_text(json.dumps([
        {"endTime": "2026-01-01 10:00", "artistName": "Asake", "trackName": "Lonely At The Top", "msPlayed": 190000},
        {"endTime": "2026-01-01 10:03", "artistName": "Asake", "trackName": "Skip Me", "msPlayed": 4000},
    ]))
    (tmp_path / "Streaming_History_Audio_2026.json").write_text(json.dumps([
        {"ts": "2026-01-02T08:00:00Z", "master_metadata_album_artist_name": "Tems",
         "master_metadata_track_name": "Free Mind", "ms_played": 200000, "skipped": None,
         "reason_start": "clickrow"},
        {"ts": "2026-01-02T08:05:00Z", "master_metadata_album_artist_name": None,
         "master_metadata_track_name": None, "ms_played": 900000},  # podcast episode
    ]))
    pd.DataFrame({"timestamp": ["2026-01-03 09:00"], "artist": ["Wizkid"], "track": ["Essence"]}) \
        .to_csv(tmp_path / "lastfm.csv", index=False)

    plays = clean(load_history(tmp_path))
    assert plays["track"].tolist() == ["Asake - Lonely At The Top", "Tems - Free Mind", "Wizkid - Essence"]


def test_split_is_chronological_and_on_session_boundaries():
    plays = add_sessions(clean(make_history(n_days=60, seed=1)))
    train, test = time_split(plays)
    assert train["ts"].max() <= test["ts"].min()
    assert not set(train["session"]) & set(test["session"])


def test_contexts_never_see_the_future():
    plays = add_sessions(clean(make_history(n_days=20, seed=2)))
    for idx, ctx, nxt in iter_contexts(plays):
        assert ctx.prev == plays.at[idx - 1, "track"]
        assert all(ts < plays.at[idx, "ts"] or ts == plays.at[idx - 1, "ts"] for ts in ctx.last_played.values())
        assert sum(ctx.recent.values()) <= idx


def test_rewind_counts_top_artist_and_repeats():
    from nextsong.wrapped import rewind
    plays = add_sessions(pd.DataFrame({
        "ts": pd.date_range("2026-03-01 21:00", periods=6, freq="3min"),
        "artist": ["Tems", "Tems", "Tems", "Asake", "Tems", "Asake"],
        "track_name": ["Free Mind", "Free Mind", "Free Mind", "Lonely", "Me & U", "Lonely"],
        "ms_played": 120_000.0,
    }).assign(track=lambda d: d.artist + " - " + d.track_name))
    r = rewind(plays)
    assert r["minutes"] == 12
    assert r["top_artists"][0] == {"name": "Tems", "plays": 4, "minutes": 8}
    assert r["on_repeat"]["name"] == "Free Mind" and r["on_repeat"]["count"] == 3
    assert r["persona"] == "Night Owl"


def test_markov_predicts_seen_transition_first():
    plays = add_sessions(pd.DataFrame({
        "ts": pd.date_range("2026-01-01", periods=6, freq="3min"),
        "artist": ["A"] * 6, "track_name": list("xyxyxz"),
    }).assign(track=lambda d: d.artist + " - " + d.track_name))
    m = Markov().fit(Stats(plays))
    ctx, _ = context_now(plays.iloc[:3])  # last play is "x"
    assert m.predict(ctx, 3)[0] == "A - y"
