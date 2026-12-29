"""Tune pipeline parameters against a reference by exhaustive search."""

from __future__ import annotations

import itertools
import logging

import pandas as pd

from .evaluation import map_speakers
from .features import preprocess_audio
from .io import as_segments
from .pipeline import diarize_audio

logger = logging.getLogger(__name__)


def score_against_reference(predicted, reference):
    """Composite score of the project's grid search. Higher is better.

    ``S = Match - 0.5 Mismatch - 0.7 NoTimeMatch - 0.1 |n_pred - n_ref| / n_ref``

    The ratios are over *predicted* segments. One counts as a match when at least half of its
    overlap with the reference belongs to the mapped speaker.
    """
    mapping = map_speakers(reference, predicted)
    counts = {"match": 0, "mismatch": 0, "no_time": 0}
    for p in predicted.itertuples():
        overlap = (reference["end"].clip(upper=p.end)
                   - reference["start"].clip(lower=p.start)).clip(lower=0)
        total = overlap.sum()
        if total <= 0:
            counts["no_time"] += 1
        elif overlap[reference["speaker"] == mapping.get(p.speaker)].sum() / total >= 0.5:
            counts["match"] += 1
        else:
            counts["mismatch"] += 1
    n, n_ref = max(len(predicted), 1), len(reference)
    ratios = {f"{k}_ratio": v / n for k, v in counts.items()}
    score = (ratios["match_ratio"] - 0.5 * ratios["mismatch_ratio"]
             - 0.7 * ratios["no_time_ratio"]
             - 0.1 * abs(len(predicted) - n_ref) / max(n_ref, 1))
    return {"score": score, **ratios, "n_pred": len(predicted), "n_ref": n_ref}


def grid_search(audio_file, reference, param_grid, base_params=None):
    """Try every combination in ``param_grid`` (name -> list of values).

    Returns ``(results, best_params)``: a DataFrame sorted by score, and the winning
    combination merged into ``base_params``. Tune on one recording and report results on
    others; a score on the tuning recording itself is too optimistic.
    """
    audio, sr = preprocess_audio(audio_file)
    keys = list(param_grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*param_grid.values())]
    logger.info("[GridSearch] %d combinations", len(combos))

    rows = []
    for index, combo in enumerate(combos):
        turns = diarize_audio(audio, sr, **{**(base_params or {}), **combo})
        if not turns:
            continue
        rows.append({"combo": index, **score_against_reference(as_segments(turns), reference),
                     **combo})
    if not rows:
        raise RuntimeError("No parameter combination produced any speech segments")
    results = pd.DataFrame(rows).sort_values(
        ["score", "combo"], ascending=[False, True]).reset_index(drop=True)
    # Look the winner up in `combos`: a DataFrame row would turn integers into floats.
    best = combos[int(results.loc[0, "combo"])]
    return results.drop(columns="combo"), {**(base_params or {}), **best}
