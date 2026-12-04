"""Score models on the held-out (future) period."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import iter_contexts


def evaluate(models: list, full: pd.DataFrame, test_mask: pd.Series, known: set,
             k: int = 10, max_contexts: int | None = None) -> pd.DataFrame:
    """Hit@1/5/10 and MRR@10 for each model.

    `full` is the whole timeline (train + test) so each prediction can see all past
    plays; only rows in the test period are scored. Models stay frozen at what they
    learned from the training period.

    Besides the overall numbers it reports two harder slices, because the overall
    score can flatter a model:
      * "new song": the next track differs from the previous one (repeats are easy)
      * coverage: share of test plays whose track was ever played in training — no
        model here can predict a song it has never seen, so this caps every score.
    """
    rows = {m.name: [] for m in models}
    repeat_flags, known_flags = [], []
    for idx, ctx, nxt in iter_contexts(full):
        if not test_mask[idx]:
            continue
        repeat_flags.append(nxt == ctx.prev)
        known_flags.append(nxt in known)
        for m in models:
            preds = m.predict(ctx, k)
            rank = preds.index(nxt) + 1 if nxt in preds else 0
            rows[m.name].append(rank)
        if max_contexts and len(repeat_flags) >= max_contexts:
            break

    repeat = np.array(repeat_flags)
    out = []
    for m in models:
        r = np.array(rows[m.name])
        recip = np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
        out.append({
            "model": m.name,
            "hit@1": np.mean((r == 1)),
            "hit@5": np.mean((r > 0) & (r <= 5)),
            "hit@10": np.mean(r > 0),
            "mrr@10": recip.mean(),
            "hit@10 (new song)": np.mean(r[~repeat] > 0) if (~repeat).any() else np.nan,
        })
    table = pd.DataFrame(out).set_index("model")
    table.attrs.update(n=len(repeat), repeat_rate=float(repeat.mean()),
                       coverage=float(np.mean(known_flags)))
    return table
