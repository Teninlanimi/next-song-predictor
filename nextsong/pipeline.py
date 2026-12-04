"""One function that runs the whole train -> evaluate -> refit flow, shared by train.py and the app."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import add_sessions, clean, time_split
from .evaluate import evaluate
from .models import Markov, Popularity, Ranker, RecentPopularity, RepeatLast, Stats


@dataclass
class Result:
    plays: pd.DataFrame        # cleaned, sessionized history
    train: pd.DataFrame
    test: pd.DataFrame
    scores: pd.DataFrame       # one row per model, hit@k / mrr columns; attrs: n, repeat_rate, coverage
    importance: pd.Series      # ranker permutation importance (drop in hit@10)
    final: Ranker              # ranker refit on all plays, for predictions


def run(raw: pd.DataFrame, min_seconds: int = 30, choices_only: bool = False,
        test_frac: float = 0.2, max_eval: int | None = 20_000) -> Result:
    plays = add_sessions(clean(raw, min_ms=min_seconds * 1000, choices_only=choices_only))
    if plays["session"].nunique() < 20:
        raise ValueError("Need at least 20 listening sessions to train and test.")
    train, test = time_split(plays, test_frac)

    stats = Stats(train)
    ranker = Ranker()
    models = [m.fit(stats, train) for m in (Popularity(), RecentPopularity(), RepeatLast(), Markov(), ranker)]

    test_mask = pd.Series(False, index=plays.index)
    test_mask[test.index] = True
    scores = evaluate(models, plays, test_mask, known=set(train["track"]), max_contexts=max_eval)
    importance = ranker.feature_importance(stats, test)

    final = Ranker().fit(Stats(plays), plays)  # use everything for the model you actually query
    return Result(plays, train, test, scores, importance, final)
