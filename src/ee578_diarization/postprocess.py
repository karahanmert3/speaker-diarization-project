"""Post-processing: speaker-flip smoothing and silence refinement."""

from __future__ import annotations

import logging

import librosa
import numpy as np

from .change_detection import cosine_distance
from .features import mask_to_regions

logger = logging.getLogger(__name__)


def smooth_speaker_flips(turns, segments, speech_features,
                         flip_threshold_sec=0.8, flip_divergence_min_cosine=0.20):
    """Correct short isolated A -> B -> A label flips.

    ``turns`` and ``segments`` are parallel lists. The middle label becomes A when B lasts at
    most ``flip_threshold_sec``, unless B is further than ``flip_divergence_min_cosine`` from
    both neighbours, which means it is probably a real short turn.
    """
    turns = [dict(t) for t in turns]
    means = [speech_features[s.first:s.last].mean(axis=0) for s in segments]
    n_corrected = 0
    changed = True
    while changed:
        changed = False
        for i in range(1, len(turns) - 1):
            left, mid, right = turns[i - 1], turns[i], turns[i + 1]
            if left["speaker"] != right["speaker"] or mid["speaker"] == left["speaker"]:
                continue
            if mid["end"] - mid["start"] > flip_threshold_sec:
                continue
            nearest = min(cosine_distance(means[i], means[i - 1]),
                          cosine_distance(means[i], means[i + 1]))
            if nearest > flip_divergence_min_cosine:
                continue
            mid["speaker"] = left["speaker"]
            n_corrected += 1
            changed = True
    logger.info("[Flip] %d speaker flip(s) corrected", n_corrected)
    return turns


def _rms_db(audio, sr, start, end):
    x = audio[max(0, int(start * sr)):int(end * sr)]
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) if len(x) else -np.inf


def refine_diarization_to_speech_regions(audio, sr, turns, speech_mask, hop_length,
                                         min_part_duration=0.20, energy_floor_db=-50.0,
                                         max_internal_silence_sec=1.5):
    """Clip turns to speech regions, drop near-silent parts and rejoin split turns.

    Pauses up to ``max_internal_silence_sec`` inside one speaker's turn are kept. Silence
    between two different speakers is not assigned to anyone.
    """
    speech = []
    for a, b in mask_to_regions(speech_mask):
        start, end = librosa.frames_to_time(np.array([a, b]), sr=sr, hop_length=hop_length)
        if speech and start - speech[-1][1] <= max_internal_silence_sec:
            speech[-1][1] = float(end)
        else:
            speech.append([float(start), float(end)])

    parts = []
    for turn in turns:
        for speech_start, speech_end in speech:
            start = max(turn["start"], speech_start)
            end = min(turn["end"], speech_end)
            if end - start < min_part_duration:
                continue
            if _rms_db(audio, sr, start, end) < energy_floor_db:
                continue
            parts.append({"start": start, "end": end, "speaker": turn["speaker"]})
    parts.sort(key=lambda t: (t["start"], t["end"]))

    merged = merge_same_speaker_turns(parts, max_internal_silence_sec)
    logger.info("[Post] refined %d -> %d turns", len(turns), len(merged))
    return merged


def merge_same_speaker_turns(turns, max_gap_sec):
    """Join consecutive turns of one speaker that are at most ``max_gap_sec`` apart."""
    merged = []
    for turn in turns:
        if (merged and merged[-1]["speaker"] == turn["speaker"]
                and turn["start"] - merged[-1]["end"] <= max_gap_sec):
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append(dict(turn))
    return merged
