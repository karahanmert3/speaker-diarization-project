"""Steps A1, VAD and A2: audio loading, voice activity detection, MFCC features."""

from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FRAME_LENGTH_MS = 25
HOP_LENGTH_MS = 10
DELTA_WIDTH = 9  # librosa's default delta window, in frames


def frame_params(sr, frame_length_ms=FRAME_LENGTH_MS, hop_length_ms=HOP_LENGTH_MS):
    """Convert the short-time analysis window from milliseconds to samples."""
    return int(sr * frame_length_ms / 1000), int(sr * hop_length_ms / 1000)


def preprocess_audio(file_path, target_sr=16000):
    """Load an audio file as 16 kHz mono (step A1). Returns ``(audio, sr)``."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
    if len(audio) == 0:
        raise ValueError(f"Audio file is empty: {file_path}")
    logger.info("[A1] '%s' | sr=%d Hz | duration=%.2f s", file_path.name, sr, len(audio) / sr)
    return audio, int(sr)


def normalize_level(audio, sr, target_db=-20.0, max_gain_db=40.0):
    """Scale the signal so that its loud frames sit at ``target_db`` dBFS.

    The VAD compares frame energy with a fixed dBFS threshold, so without this step a quiet
    recording loses most of its speech. "Loud frames" are the 95th percentile of the frame
    RMS, which ignores clicks. The gain is limited so that silence is not turned into noise.
    The MFCCs are not affected, because a gain only shifts c0 and the features are z-scored.
    """
    frame_length, hop_length = frame_params(sr)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    level_db = 20 * np.log10(np.percentile(rms, 95) + 1e-9)
    gain_db = min(target_db - level_db, max_gain_db)
    logger.info("[A1] level %.1f dBFS, gain %+.1f dB", level_db, gain_db)
    return audio * np.float32(10 ** (gain_db / 20))


def mask_to_regions(mask):
    """Return ``[(first, last_exclusive), ...]`` for every True run in a boolean mask."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def compute_vad_mask(audio, sr, frame_length, hop_length,
                     energy_threshold_db=-45.0, zcr_threshold=0.12,
                     smoothing_frames=11, min_speech_sec=0.3):
    """Per-frame speech mask from RMS energy, zero-crossing rate and spectral flatness.

    A frame is speech if it is loud enough AND (has a low ZCR OR is tonal). The OR keeps
    voiced fricatives, which have a high ZCR. The mask is smoothed, and bursts shorter than
    ``min_speech_sec`` are dropped.
    """
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(
        y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(
        y=audio, n_fft=frame_length, hop_length=hop_length)[0]

    n = min(len(rms), len(zcr), len(flatness))
    rms_db = 20 * np.log10(rms[:n] + 1e-9)
    energetic = rms_db > energy_threshold_db
    low_zcr = zcr[:n] < zcr_threshold
    tonal = flatness[:n] < np.median(flatness[:n])

    mask = energetic & (low_zcr | tonal)
    mask = uniform_filter1d(mask.astype(float), size=smoothing_frames) > 0.5

    min_frames = int(min_speech_sec * sr / hop_length)
    for start, end in mask_to_regions(mask):
        if end - start < min_frames:
            mask[start:end] = False

    logger.info("[VAD] %d/%d frames = speech (%.1f%%), %d interval(s)",
                mask.sum(), n, 100 * mask.mean(), len(mask_to_regions(mask)))
    return mask


def absorb_internal_pauses(speech_mask, hop_length, sr, internal_pause_merge_sec=0.5):
    """Mark short silent gaps *between* two speech regions as speech.

    Breathing pauses inside a turn would otherwise create false change points. Silence at
    the very start or end of the recording is never absorbed.
    """
    max_gap = int(internal_pause_merge_sec * sr / hop_length)
    mask = np.asarray(speech_mask, dtype=bool).copy()
    regions = mask_to_regions(mask)
    for (_, prev_end), (next_start, _) in zip(regions, regions[1:]):
        if next_start - prev_end <= max_gap:
            mask[prev_end:next_start] = True
    logger.info("[A4-pause] absorbed %d non-speech frames (gaps <= %.2f s)",
                mask.sum() - np.sum(speech_mask), internal_pause_merge_sec)
    return mask


def extract_mfcc_features(audio, sr, frame_length, hop_length, speech_mask,
                          n_mfcc=13, use_delta=True):
    """MFCC + delta + delta-delta features for speech frames, z-score normalised (step A2).

    Returns ``(features, mask)`` where ``features`` has shape (n_speech_frames, n_features)
    and ``mask`` is ``speech_mask`` trimmed to the number of analysis frames. ``features``
    has zero rows when the mask contains no speech.
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=frame_length,
                                hop_length=hop_length, window="hamming")
    blocks = [mfcc]
    if use_delta:
        # The default 'interp' mode needs at least DELTA_WIDTH frames.
        mode = "interp" if mfcc.shape[1] >= DELTA_WIDTH else "nearest"
        blocks += [librosa.feature.delta(mfcc, width=DELTA_WIDTH, order=k, mode=mode)
                   for k in (1, 2)]
    features = np.vstack(blocks).T

    n = min(len(features), len(speech_mask))
    mask = np.asarray(speech_mask[:n], dtype=bool)
    speech_features = features[:n][mask]
    if len(speech_features):
        speech_features = StandardScaler().fit_transform(speech_features)

    logger.info("[A2] total=%d frames | speech=%d | features=%d",
                n, len(speech_features), features.shape[1])
    return speech_features, mask
