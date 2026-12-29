"""Steps A4 to A6: segmentation, segment descriptors and clustering."""

from __future__ import annotations

import logging
from typing import NamedTuple

import librosa
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

from .change_detection import cosine_distance

logger = logging.getLogger(__name__)

CLUSTERING_METHODS = ("kmeans", "agglomerative")


class Segment(NamedTuple):
    """A segment in seconds plus its half-open range of speech-frame indices."""

    start: float
    end: float
    first: int
    last: int


def l2_normalise(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def create_segments(change_points, speech_features, speech_mask, hop_length, sr,
                    min_duration_sec=0.7, merge_similarity_threshold=0.15):
    """Cut the speech frames at the change points and merge short segments (step A4).

    A segment shorter than ``min_duration_sec`` is merged into
      1. the acoustically closest neighbour, if that distance is below the threshold;
      2. otherwise the neighbour with the smallest time gap (the previous one on a tie).
    """
    n_speech = len(speech_features)
    if n_speech == 0:
        return []
    original = np.flatnonzero(speech_mask)

    def make(first, last):
        # A segment ends right after its own last speech frame. Using the first frame of the
        # next segment would hand the silence in between to this speaker.
        start, end = librosa.frames_to_time(
            np.array([original[first], original[last - 1] + 1]), sr=sr, hop_length=hop_length)
        return Segment(float(start), float(end), first, last)

    def mean_of(seg):
        return speech_features[seg.first:seg.last].mean(axis=0)

    cuts = np.unique(np.concatenate([[0], change_points, [n_speech]])).astype(int)
    segments = [make(int(a), int(b)) for a, b in zip(cuts, cuts[1:])]
    min_frames = int(min_duration_sec * sr / hop_length)

    changed = True
    while changed:
        changed = False
        merged = []
        k = 0
        while k < len(segments):
            seg = segments[k]
            if seg.last - seg.first >= min_frames or len(segments) == 1:
                merged.append(seg)
                k += 1
                continue

            prev = merged[-1] if merged else None
            nxt = segments[k + 1] if k + 1 < len(segments) else None
            dist_prev = cosine_distance(mean_of(seg), mean_of(prev)) if prev else np.inf
            dist_next = cosine_distance(mean_of(seg), mean_of(nxt)) if nxt else np.inf
            if min(dist_prev, dist_next) <= merge_similarity_threshold:
                into_prev = dist_prev <= dist_next
            else:
                gap_prev = seg.start - prev.end if prev else np.inf
                gap_next = nxt.start - seg.end if nxt else np.inf
                into_prev = gap_prev <= gap_next

            if into_prev:
                merged[-1] = make(prev.first, seg.last)
                k += 1
            else:
                merged.append(make(seg.first, nxt.last))
                k += 2
            changed = True
        segments = merged

    logger.info("[A4] %d segments (min_dur=%.2f s)", len(segments), min_duration_sec)
    return segments


def compute_segment_representations(speech_features, segments, use_covariance=False):
    """Describe each segment as ``[mean/|mean| , std/|std|]`` (step A5, report eq. 11).

    ``use_covariance`` appends the upper triangle of the covariance matrix. It is normalised
    like the other two parts; unnormalised it is far larger and hides the mean and std.
    """
    rows = []
    for seg in segments:
        frames = speech_features[seg.first:seg.last]
        parts = [l2_normalise(frames.mean(axis=0)), l2_normalise(frames.std(axis=0))]
        if use_covariance:
            d = frames.shape[1]
            cov = np.cov(frames, rowvar=False) if len(frames) > 1 else np.zeros((d, d))
            parts.append(l2_normalise(cov[np.triu_indices(d)]))
        rows.append(np.concatenate(parts))
    representations = np.array(rows)
    logger.info("[A5] representations shape=%s", representations.shape)
    return representations


def _relabel_by_first_appearance(labels):
    order = {}
    return np.array([order.setdefault(int(label), len(order)) for label in labels], dtype=int)


def cluster_segments(representations, n_speakers=None, method="agglomerative",
                     distance_threshold=0.5):
    """Assign a speaker index to every segment (step A6).

    ``kmeans`` needs ``n_speakers``. ``agglomerative`` uses it when given, and otherwise cuts
    the dendrogram at ``distance_threshold``. Labels are numbered by first appearance.
    """
    if method not in CLUSTERING_METHODS:
        raise ValueError(f"Unknown clustering method {method!r}; use one of {CLUSTERING_METHODS}")
    if n_speakers is not None and n_speakers < 1:
        raise ValueError("n_speakers must be at least 1")
    if method == "kmeans" and n_speakers is None:
        raise ValueError("K-means needs n_speakers; use 'agglomerative' if it is unknown")

    n_segments = len(representations)
    if n_segments <= 1:
        return np.zeros(n_segments, dtype=int)
    if n_speakers is not None and n_speakers > n_segments:
        logger.warning("[A6] n_speakers=%d > n_segments=%d, reducing", n_speakers, n_segments)
        n_speakers = n_segments

    # On unit vectors, Euclidean distance orders pairs like cosine distance does.
    norms = np.linalg.norm(representations, axis=1, keepdims=True)
    unit = representations / np.where(norms == 0, 1, norms)

    if method == "kmeans":
        model = KMeans(n_clusters=n_speakers, random_state=42, n_init=10)
    else:
        model = AgglomerativeClustering(
            n_clusters=n_speakers, metric="cosine", linkage="average",
            distance_threshold=distance_threshold if n_speakers is None else None)
    labels = _relabel_by_first_appearance(model.fit_predict(unit))
    logger.info("[A6-%s] %d speaker(s)", method, len(set(labels.tolist())))
    return labels
