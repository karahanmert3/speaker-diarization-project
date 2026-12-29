"""Step A3: speaker change detection with cosine distance and the BIC."""

from __future__ import annotations

import logging

import numpy as np
from scipy.signal import find_peaks, medfilt

logger = logging.getLogger(__name__)

METHODS = ("cosine", "bic", "both")
MEDIAN_WIDTH = 5  # frames, smooths single-frame spikes in the distance curve


def cosine_distance(x, y):
    """Cosine distance that returns 0 instead of NaN when a vector is all zeros."""
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(1.0 - np.dot(x, y) / denom) if denom > 0 else 0.0


def cosine_distance_curve(features, window_size):
    """Distance between the mean vectors left and right of every frame.

    Cumulative sums give each window mean in constant time, so long recordings stay fast.
    Frames without a full window on both sides are set to zero.
    """
    n = len(features)
    curve = np.zeros(n)
    if window_size < 1 or n < 2 * window_size + 1:
        return curve
    csum = np.vstack([np.zeros(features.shape[1]), np.cumsum(features, axis=0, dtype=np.float64)])
    i = np.arange(window_size, n - window_size)
    left = csum[i] - csum[i - window_size]
    right = csum[i + window_size] - csum[i]
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    similarity = np.divide(np.sum(left * right, axis=1), denom,
                           out=np.ones(len(i)), where=denom > 0)
    curve[i] = 1.0 - similarity
    return curve


def cosine_change_detection(features, window_size=30, threshold=0.30,
                            min_peak_distance=40, prominence=0.05):
    """Peaks of the median-filtered cosine-distance curve. Returns ``(peaks, curve)``."""
    curve = cosine_distance_curve(features, window_size)
    if len(curve) < MEDIAN_WIDTH or not curve.any():
        return np.array([], dtype=int), curve
    peaks, _ = find_peaks(medfilt(curve, kernel_size=MEDIAN_WIDTH), height=threshold,
                          distance=max(1, min_peak_distance), prominence=prominence)
    logger.info("[A3-cosine] max=%.3f | %d peaks (win=%d, thr=%.2f)",
                curve.max(), len(peaks), window_size, threshold)
    return peaks, curve


def _gaussian_log_likelihood(x):
    """Log-likelihood of ``x`` under one full-covariance Gaussian fitted to it.

    Terms that cancel between the one-model and two-model hypotheses are left out.
    """
    n, d = x.shape
    cov = np.cov(x, rowvar=False) + 1e-6 * np.eye(d)
    sign, logdet = np.linalg.slogdet(np.atleast_2d(cov))
    return -np.inf if sign <= 0 else -0.5 * n * logdet


def delta_bic(left, right, penalty_coef=1.0):
    """Delta-BIC for "one Gaussian" versus "two Gaussians". Negative means a speaker change.

    ``-2 [L(X1) + L(X2) - L(X)] + lambda * P * log(N)``, with ``P`` the number of parameters
    of one full-covariance Gaussian.
    """
    both = np.vstack([left, right])
    n, d = both.shape
    n_params = d + d * (d + 1) / 2
    gain = (_gaussian_log_likelihood(left) + _gaussian_log_likelihood(right)
            - _gaussian_log_likelihood(both))
    return -2.0 * gain + penalty_coef * n_params * np.log(n)


def bic_change_detection(features, min_seg_frames=40, penalty_coef=1.0):
    """Test candidate boundaries at a fixed stride with a local delta-BIC.

    Each candidate ``i`` is compared using up to ``2 * min_seg_frames`` frames on either side,
    and the window is always split exactly at ``i``. Candidates with too few frames for a
    full-rank covariance are skipped, because a singular fit always looks like a change.
    """
    n_frames, n_feat = features.shape
    context = 2 * min_seg_frames
    stride = max(1, min_seg_frames // 2)
    change_points = []

    i = min_seg_frames
    while i < n_frames - min_seg_frames:
        left = features[max(0, i - context):i]
        right = features[i:i + context]
        if (min(len(left), len(right)) > n_feat
                and delta_bic(left, right, penalty_coef) < 0):
            change_points.append(i)
            i += min_seg_frames
        else:
            i += stride

    logger.info("[A3-BIC] %d change points (penalty=%.2f)", len(change_points), penalty_coef)
    return np.array(change_points, dtype=int)


def detect_speaker_changes(features, method="both",
                           cosine_window_size=30, cosine_threshold=0.30,
                           peak_min_distance_frames=40, prominence=0.05,
                           bic_min_seg_frames=40, bic_penalty=1.0,
                           two_pass=True, long_seg_frames=1500,
                           second_pass_window=20, second_pass_threshold=0.25,
                           second_pass_gap=20, second_pass_prominence=0.04):
    """Union of the cosine and BIC change points, as sorted speech-frame indices.

    With ``two_pass``, segments longer than ``long_seg_frames`` are searched again using a
    more sensitive cosine detector, to find turns that the first pass missed.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown change detection method {method!r}; use one of {METHODS}")

    found = set()
    if method in ("cosine", "both"):
        peaks, _ = cosine_change_detection(features, cosine_window_size, cosine_threshold,
                                           peak_min_distance_frames, prominence)
        found.update(peaks.tolist())
    if method in ("bic", "both"):
        found.update(bic_change_detection(features, bic_min_seg_frames, bic_penalty).tolist())

    if two_pass:
        boundaries = [0, *sorted(found), len(features)]
        for start, end in zip(boundaries, boundaries[1:]):
            if end - start < long_seg_frames:
                continue
            peaks, _ = cosine_change_detection(
                features[start:end], second_pass_window, second_pass_threshold,
                second_pass_gap, second_pass_prominence)
            found.update((peaks + start).tolist())

    logger.info("[A3] %d change points in total", len(found))
    return np.array(sorted(found), dtype=int)
