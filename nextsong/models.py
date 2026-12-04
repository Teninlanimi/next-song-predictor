"""Next-song models, from dumb baselines to a learned ranker.

All models answer the same question: given everything played up to now, what are the
k most likely next tracks? They share two building blocks:

  Stats    counts learned from a block of past plays (popularity, transitions, ...)
  Context  what is known at prediction time (previous tracks, this session, recent plays)
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RECENT_WINDOW = 200  # "recently played" = the last 200 plays


# ---------------------------------------------------------------------------
# Statistics learned from past plays
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self, plays: pd.DataFrame):
        tracks = plays["track"].tolist()
        sessions = plays["session"].tolist()
        artists = plays["artist"].tolist()
        hours = plays["ts"].dt.hour.tolist()

        self.pop = Counter(tracks)
        self.ranked = [t for t, _ in self.pop.most_common()]
        self.artist_of = dict(zip(tracks, artists))
        self.by_artist: dict[str, list[str]] = defaultdict(list)
        for t in self.ranked:
            self.by_artist[self.artist_of[t]].append(t)

        self.trans: dict[str, Counter] = defaultdict(Counter)       # prev  -> next
        self.skip: dict[str, Counter] = defaultdict(Counter)        # prev2 -> next
        self.art_trans: dict[str, Counter] = defaultdict(Counter)   # prev artist -> next artist
        self.hour_hist: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(24))
        for i, t in enumerate(tracks):
            self.hour_hist[t][hours[i]] += 1
            if i >= 1 and sessions[i - 1] == sessions[i]:
                self.trans[tracks[i - 1]][t] += 1
                self.art_trans[artists[i - 1]][artists[i]] += 1
            if i >= 2 and sessions[i - 2] == sessions[i]:
                self.skip[tracks[i - 2]][t] += 1
        self.hour_hist = dict(self.hour_hist)  # plain dict so the model can be pickled
        self.n_plays = len(tracks)


# ---------------------------------------------------------------------------
# What we know at the moment of predicting
# ---------------------------------------------------------------------------
@dataclass
class Context:
    prev: str | None
    prev2: str | None
    hour: int
    ts: pd.Timestamp
    session_tracks: set = field(default_factory=set)
    recent: Counter = field(default_factory=Counter)
    last_played: dict = field(default_factory=dict)


def iter_contexts(plays: pd.DataFrame):
    """Walk the timeline in order, yielding (row_index, Context, actual_next_track).

    The Context only contains plays strictly before the row, so nothing from the
    future leaks in. Only plays that continue a session (pos_in_session >= 1) are
    yielded, because "the next song" is about what you play after something.

    `recent` and `last_played` are shared, live structures: use a Context before
    advancing the iterator, don't store it.
    """
    window: deque = deque()
    recent: Counter = Counter()
    last_played: dict = {}
    session_tracks: set = set()
    prev = prev2 = None
    cur_session = None
    for idx, row in zip(plays.index, plays.itertuples(index=False)):
        if row.session != cur_session:
            cur_session, session_tracks, prev, prev2 = row.session, set(), None, None
        if prev is not None:
            yield idx, Context(prev, prev2, row.ts.hour, row.ts, set(session_tracks),
                               recent, last_played), row.track
        # now "play" the track: update the running history
        prev2, prev = prev, row.track
        session_tracks.add(row.track)
        last_played[row.track] = row.ts
        window.append(row.track)
        recent[row.track] += 1
        if len(window) > RECENT_WINDOW:
            old = window.popleft()
            recent[old] -= 1
            if recent[old] <= 0:
                del recent[old]


def context_now(plays: pd.DataFrame, now: pd.Timestamp | None = None):
    """The Context for "what comes after the last play in `plays`?".

    Returns (Context, still_in_session). If more than 30 minutes have passed since the
    last play, it is really the start of a new session and predictions are weaker.
    """
    last = plays.iloc[-1]
    now = now or last["ts"] + pd.Timedelta(minutes=3)
    probe = pd.DataFrame([{**last.to_dict(), "ts": now, "track": "__next__"}])
    ctx = None
    for _, c, nxt in iter_contexts(pd.concat([plays, probe], ignore_index=True)):
        if nxt == "__next__":
            ctx = Context(c.prev, c.prev2, c.hour, c.ts, c.session_tracks,
                          Counter(c.recent), dict(c.last_played))
    return ctx, (now - last["ts"]) <= pd.Timedelta(minutes=30)


def _fill(ranked: list, extra, k: int) -> list:
    seen = set(ranked)
    for t in extra:
        if len(ranked) >= k:
            break
        if t not in seen:
            ranked.append(t)
            seen.add(t)
    return ranked


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class Popularity:
    """Always recommend your all-time most played tracks."""
    name = "Most played (all time)"

    def fit(self, stats: Stats, train=None):
        self.stats = stats
        return self

    def predict(self, ctx: Context, k: int = 10) -> list:
        return self.stats.ranked[:k]


class RecentPopularity(Popularity):
    """Recommend what you've been playing most lately (last 200 plays)."""
    name = "Most played (recently)"

    def predict(self, ctx, k=10):
        return _fill([t for t, _ in ctx.recent.most_common(k)], self.stats.ranked, k)


class RepeatLast(Popularity):
    """Guess you'll play the same song again, then fall back to recent favourites."""
    name = "Repeat last song"

    def predict(self, ctx, k=10):
        return _fill([ctx.prev], (t for t, _ in ctx.recent.most_common(k)), k)


class Markov(Popularity):
    """First-order Markov chain: what usually follows the previous track?
    Backs off to the same artist's popular songs, then to recent favourites."""
    name = "Markov chain (prev song)"

    def predict(self, ctx, k=10):
        s = self.stats
        ranked = [t for t, _ in s.trans.get(ctx.prev, Counter()).most_common(k)]
        ranked = _fill(ranked, s.by_artist.get(s.artist_of.get(ctx.prev), []), k)
        ranked = _fill(ranked, (t for t, _ in ctx.recent.most_common(k)), k)
        return _fill(ranked, s.ranked, k)


# ---------------------------------------------------------------------------
# Learned ranker: generate candidates, score them with gradient boosting
# ---------------------------------------------------------------------------
FEATURES = [
    "p_trans", "log_trans", "log_skip", "p_artist_trans", "same_artist", "is_prev",
    "in_session", "log_pop", "log_recent", "log_hours_since", "hour_affinity",
]


def candidates(stats: Stats, ctx: Context, n: int = 30) -> list:
    """A short list of plausible next tracks, so the ranker only scores ~100 songs."""
    c = [t for t, _ in stats.trans.get(ctx.prev, Counter()).most_common(n)]
    if ctx.prev2:
        c += [t for t, _ in stats.skip.get(ctx.prev2, Counter()).most_common(n // 2)]
    c += stats.by_artist.get(stats.artist_of.get(ctx.prev), [])[:n]
    c += [t for t, _ in ctx.recent.most_common(n)]
    c += stats.ranked[:n]
    c += list(ctx.session_tracks) + [ctx.prev]
    return list(dict.fromkeys(c))  # de-duplicate, keep order


def featurize(stats: Stats, ctx: Context, cands: list) -> np.ndarray:
    trans = stats.trans.get(ctx.prev, Counter())
    trans_total = sum(trans.values()) or 1
    skip = stats.skip.get(ctx.prev2, Counter()) if ctx.prev2 else Counter()
    prev_artist = stats.artist_of.get(ctx.prev)
    art = stats.art_trans.get(prev_artist, Counter())
    art_total = sum(art.values()) or 1
    hours_near = [(ctx.hour + d) % 24 for d in (-2, -1, 0, 1, 2)]

    X = np.zeros((len(cands), len(FEATURES)), dtype=np.float32)
    for i, t in enumerate(cands):
        a = stats.artist_of.get(t)
        hist = stats.hour_hist.get(t)
        last = ctx.last_played.get(t)
        hours_since = (ctx.ts - last).total_seconds() / 3600 if last is not None else 24 * 365
        X[i] = (
            trans[t] / trans_total,
            np.log1p(trans[t]),
            np.log1p(skip[t]),
            art[a] / art_total if a else 0.0,
            float(a is not None and a == prev_artist),
            float(t == ctx.prev),
            float(t in ctx.session_tracks),
            np.log1p(stats.pop.get(t, 0)),
            np.log1p(ctx.recent.get(t, 0)),
            np.log1p(max(hours_since, 0.0)),
            hist[hours_near].sum() / hist.sum() if hist is not None and hist.sum() else 0.0,
        )
    return X


class Ranker:
    """Gradient-boosted ranker over hand-built features.

    Leakage guard: if the transition counts were computed on the same plays the ranker
    learns from, "p_trans" would already contain the answer. So the training period is
    split in two: counts come from the first 75%, ranker examples from the last 25%.
    At prediction time the counts are rebuilt from the whole training period.
    """
    name = "Learned ranker (GBM)"

    def __init__(self, max_train_contexts: int = 20_000, seed: int = 0):
        self.max_train_contexts = max_train_contexts
        self.seed = seed

    def fit(self, stats: Stats, train: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingClassifier

        sessions = train["session"].unique()
        cut = sessions[int(len(sessions) * 0.75)]
        early_stats = Stats(train[train["session"] < cut])
        late_mask = train["session"] >= cut

        rng = np.random.default_rng(self.seed)
        keep_prob = min(1.0, self.max_train_contexts / max(int(late_mask.sum()), 1))

        Xs, ys = [], []
        # featurize inside the loop: a Context's running history is only valid until the next step
        for idx, ctx, nxt in iter_contexts(train):
            if not late_mask[idx] or rng.random() > keep_prob:
                continue
            cands = candidates(early_stats, ctx)
            if nxt not in cands:
                continue  # no positive to learn from
            Xs.append(featurize(early_stats, ctx, cands))
            ys.append(np.array([t == nxt for t in cands], dtype=np.int8))
        if not Xs:
            raise ValueError("Not enough training history to fit the ranker.")
        X, y = np.vstack(Xs), np.concatenate(ys)
        self.model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.15, random_state=self.seed,
        ).fit(X, y)
        self.n_train_rows = len(y)
        self.stats = stats  # full-period counts for prediction
        self.fallback = Markov().fit(stats)
        return self

    def predict(self, ctx: Context, k: int = 10) -> list:
        top = [t for t, _ in self.scored(ctx, k)]
        return _fill(top, self.fallback.predict(ctx, k), k)

    def scored(self, ctx: Context, k: int = 10) -> list[tuple[str, float]]:
        """Top-k candidates with the model's score, normalised to sum to 1 over all candidates."""
        cands = candidates(self.stats, ctx)
        scores = self.model.predict_proba(featurize(self.stats, ctx, cands))[:, 1]
        scores = scores / scores.sum() if scores.sum() > 0 else scores
        order = np.argsort(-scores, kind="stable")[:k]
        return [(cands[i], float(scores[i])) for i in order]

    def feature_importance(self, stats: Stats, plays: pd.DataFrame, n_contexts: int = 300) -> pd.Series:
        """Permutation importance on held-out contexts: how much worse does the ranking
        get (in hit@10) when one feature is shuffled?"""
        rng = np.random.default_rng(self.seed)
        data = []
        for _, ctx, nxt in iter_contexts(plays):
            cands = candidates(self.stats, ctx)
            if nxt in cands:
                data.append((featurize(self.stats, ctx, cands), cands.index(nxt)))
            if len(data) >= n_contexts:
                break

        def hit10(col=None):
            hits = 0
            for X, pos in data:
                if col is not None:
                    X = X.copy()
                    X[:, col] = rng.permutation(X[:, col])
                s = self.model.predict_proba(X)[:, 1]
                hits += pos in np.argsort(-s, kind="stable")[:10]
            return hits / max(len(data), 1)

        base = hit10()
        return pd.Series({f: base - hit10(i) for i, f in enumerate(FEATURES)}).sort_values(ascending=False)
