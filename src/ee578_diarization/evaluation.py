"""Compare diarization outputs with a reference (report section 6).

Every reference segment gets one status:

``correct``           the matching predicted speaker covers most of the detected part
``speaker_mismatch``  another predicted speaker does
``no_time_match``     no prediction overlaps the segment
``overlap_region``    annotated as overlapping speech, excluded from the metrics
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OVERLAP_LABELS = {"overlap", "overlapped", "overlapping", "both", "ovl"}
STATUSES = ["correct", "speaker_mismatch", "no_time_match", "overlap_region"]


def is_overlap(labels):
    return labels.str.lower().isin(OVERLAP_LABELS)


def _union_length(intervals):
    total, reach = 0.0, -np.inf
    for start, end in sorted(intervals):
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


def map_speakers(reference, predicted):
    """One-to-one map from predicted to reference speakers with the largest total overlap.

    Predicted speakers without a counterpart are left out of the returned dict.
    """
    reference = reference[~is_overlap(reference["speaker"])]
    ref_names = sorted(reference["speaker"].unique())
    pred_names = sorted(predicted["speaker"].unique())
    if not ref_names or not pred_names:
        return {}
    overlap = np.zeros((len(pred_names), len(ref_names)))
    for j, name in enumerate(ref_names):
        ref = reference[reference["speaker"] == name]
        for i, other in enumerate(pred_names):
            pred = predicted[predicted["speaker"] == other]
            overlap[i, j] = np.sum(np.clip(
                np.minimum.outer(ref["end"].values, pred["end"].values)
                - np.maximum.outer(ref["start"].values, pred["start"].values), 0, None))
    rows, cols = linear_sum_assignment(-overlap)
    return {pred_names[i]: ref_names[j] for i, j in zip(rows, cols) if overlap[i, j] > 0}


def match_segments(reference, predicted, mapping=None):
    """One row per reference segment with its status and how many seconds are covered."""
    mapping = map_speakers(reference, predicted) if mapping is None else mapping
    pred = [(p.start, p.end, p.speaker, mapping.get(p.speaker)) for p in predicted.itertuples()]
    rows = []
    for ref, overlapped in zip(reference.itertuples(), is_overlap(reference["speaker"])):
        duration = ref.end - ref.start
        hits = [(max(ref.start, s), min(ref.end, e), name, mapped, e - s)
                for s, e, name, mapped in pred if min(ref.end, e) > max(ref.start, s)]
        covered = _union_length([(a, b) for a, b, *_ in hits])
        correct = _union_length([(a, b) for a, b, _, mapped, _ in hits if mapped == ref.speaker])
        by_name = {}
        for a, b, name, _, _ in hits:
            by_name.setdefault(name, []).append((a, b))
        best = max(by_name, key=lambda n: _union_length(by_name[n])) if by_name else None
        # Overlap ratio O / min(D_ref, D_pred) of the best overlapping segment (eq. 14)
        ratio = 0.0
        if hits:
            a, b, _, _, pred_duration = max(hits, key=lambda h: h[1] - h[0])
            ratio = (b - a) / min(duration, pred_duration)

        if overlapped:
            status = "overlap_region"
        elif best is None:
            status = "no_time_match"
        else:
            status = "correct" if mapping.get(best) == ref.speaker else "speaker_mismatch"
        rows.append({
            "start": ref.start, "end": ref.end, "duration": duration, "reference": ref.speaker,
            "predicted": best or "", "predicted_mapped": mapping.get(best) or "",
            "status": status, "correct_sec": correct, "mismatch_sec": covered - correct,
            "missed_sec": duration - covered, "overlap_ratio": ratio})
    return pd.DataFrame(rows, columns=[
        "start", "end", "duration", "reference", "predicted", "predicted_mapped", "status",
        "correct_sec", "mismatch_sec", "missed_sec", "overlap_ratio"])


def diarization_error_rate(reference, predicted, collar=0.0, skip_overlap=False):
    """Diarization error rate, computed exactly from segment boundaries.

    ``collar`` seconds on *each side* of every reference boundary are not scored.
    Regions with an overlap label are not scored either, because the annotation does not say
    who speaks. ``skip_overlap`` also ignores regions with several reference speakers.
    Returns a dict with ``der`` and its three parts, as fractions of the scored speech.
    """
    overlapped = is_overlap(reference["speaker"])
    speech = reference[~overlapped]
    excluded = [(r.start, r.end) for r in reference[overlapped].itertuples()]
    if collar > 0:
        edges = np.unique(speech[["start", "end"]].values)
        excluded += [(t - collar, t + collar) for t in edges]

    times = np.unique(np.concatenate([
        speech[["start", "end"]].values.ravel(), predicted[["start", "end"]].values.ravel(),
        np.array(excluded, dtype=float).ravel()]))
    if len(times) < 2:
        return {"der": np.nan, "missed": np.nan, "false_alarm": np.nan, "confusion": np.nan,
                "scored_speech_sec": 0.0}
    mid, width = (times[:-1] + times[1:]) / 2, np.diff(times)

    def activity(df, speakers):
        active = np.zeros((len(speakers), len(mid)), dtype=bool)
        for k, name in enumerate(speakers):
            for s, e in df.loc[df["speaker"] == name, ["start", "end"]].values:
                active[k] |= (mid > s) & (mid < e)
        return active

    ref = activity(speech, sorted(speech["speaker"].unique()))
    hyp = activity(predicted, sorted(predicted["speaker"].unique()))
    scored = np.ones(len(mid), dtype=bool)
    for s, e in excluded:
        scored &= ~((mid > s) & (mid < e))
    if skip_overlap:
        scored &= ref.sum(axis=0) < 2
    weight = width * scored

    n_ref, n_hyp = ref.sum(axis=0), hyp.sum(axis=0)
    together = (hyp * weight) @ ref.T.astype(float)
    rows, cols = linear_sum_assignment(-together)
    n_correct = np.zeros(len(mid))
    for i, j in zip(rows, cols):
        n_correct += hyp[i] & ref[j]

    total = float(np.sum(n_ref * weight))
    parts = {
        "missed": np.sum(np.maximum(n_ref - n_hyp, 0) * weight),
        "false_alarm": np.sum(np.maximum(n_hyp - n_ref, 0) * weight),
        "confusion": np.sum((np.minimum(n_ref, n_hyp) - n_correct) * weight),
    }
    if total == 0:
        return {"der": np.nan, **dict.fromkeys(parts, np.nan), "scored_speech_sec": 0.0}
    result = {k: float(v) / total for k, v in parts.items()}
    return {"der": sum(result.values()), **result, "scored_speech_sec": total}


def summarise_segments(systems):
    """Segment statistics per system (report table 3). ``systems`` maps name to segments."""
    rows = []
    for name, df in systems.items():
        d = df["end"] - df["start"]
        rows.append({"system": name, "segments": len(df), "total_dur_sec": d.sum(),
                     "mean_dur_sec": d.mean(), "median_dur_sec": d.median(),
                     "unique_speakers": df["speaker"].nunique()})
    return pd.DataFrame(rows).set_index("system")


def compute_metrics(reference, predicted, collar=0.0):
    """All reference-based metrics for one system (report table 4) plus the DER.

    Returns ``(metrics, matches)``. The three duration-weighted ratios correct, mismatch and
    missed add up to 1. ``dw_time_error`` is the part of missed speech that comes from
    segments without any overlapping prediction.
    """
    matches = match_segments(reference, predicted)
    used = matches[matches["status"] != "overlap_region"]
    n, seconds = len(used), used["duration"].sum()
    ref_total = (reference["end"] - reference["start"]).sum()
    pred_total = (predicted["end"] - predicted["start"]).sum()

    def ratio(value, total):
        return float(value / total) if total else np.nan

    no_match = used["status"] == "no_time_match"
    n_correct = (used["status"] == "correct").sum()
    der = diarization_error_rate(reference, predicted, collar=collar)
    return {
        "predicted_speech_sec": pred_total,
        "speech_time_difference_sec": pred_total - ref_total,
        "predicted_segments": len(predicted),
        "segment_count_difference": len(predicted) - len(reference),
        "segment_accuracy": ratio(n_correct, n),
        "time_match_ratio": ratio((~no_match).sum(), n),
        "dw_correct": ratio(used["correct_sec"].sum(), seconds),
        "dw_speaker_mismatch": ratio(used["mismatch_sec"].sum(), seconds),
        "dw_missed": ratio(used["missed_sec"].sum(), seconds),
        "dw_time_error": ratio(used.loc[no_match, "duration"].sum(), seconds),
        "average_overlap_ratio": used["overlap_ratio"].mean(),
        "median_overlap_ratio": used["overlap_ratio"].median(),
        "der": der["der"], "der_missed": der["missed"],
        "der_false_alarm": der["false_alarm"], "der_confusion": der["confusion"],
    }, matches


PAIRWISE_METRICS = ["time_match_ratio", "segment_accuracy", "dw_correct", "average_overlap_ratio"]


def pairwise_agreement(systems):
    """Agreement between every pair of systems, without ground truth (report table 5)."""
    names = list(systems)
    rows = []
    for i, ref in enumerate(names):
        for pred in names[i + 1:]:
            metrics, _ = compute_metrics(systems[ref], systems[pred])
            rows.append({"reference": ref, "predicted": pred,
                         **{k: metrics[k] for k in PAIRWISE_METRICS}})
    return pd.DataFrame(rows, columns=["reference", "predicted", *PAIRWISE_METRICS])


def evaluate_systems(reference, predictions, output_dir=None, collar=0.0, plots=True):
    """Evaluate several systems against one reference and optionally write tables and figures.

    Returns a dict of DataFrames: ``summary``, ``metrics``, ``pairwise``.
    """
    if not (~is_overlap(reference["speaker"])).any():
        raise ValueError("The reference has no scorable (non-overlap) segments")
    summary = summarise_segments({"reference": reference, **predictions})
    metrics, matches = {}, {}
    for name, predicted in predictions.items():
        metrics[name], matches[name] = compute_metrics(reference, predicted, collar)
    metrics = pd.DataFrame(metrics)
    pairwise = pairwise_agreement(predictions)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary.round(3).to_csv(out / "segment_summary.csv")
        metrics.round(4).to_csv(out / "metrics.csv", index_label="metric")
        if len(pairwise):
            pairwise.round(4).to_csv(out / "pairwise_agreement.csv", index=False)
        for name, table in matches.items():
            table.round(3).to_csv(out / f"segments_{name}.csv", index=False)
        if plots:
            from .plotting import plot_error_timelines, plot_match_types, plot_timelines

            mapped = {}
            for name, predicted in predictions.items():
                mapping = map_speakers(reference, predicted)
                mapped[name] = predicted.assign(
                    speaker=[mapping.get(s, f"{s} (unmatched)") for s in predicted["speaker"]])
            plot_timelines({"reference": reference, **mapped}, out / "timelines.png")
            plot_error_timelines(matches, out / "error_timelines.png")
            plot_match_types(matches, out / "match_types.png")
    return {"summary": summary, "metrics": metrics, "pairwise": pairwise}
