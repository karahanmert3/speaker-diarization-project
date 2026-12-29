"""A synthetic two-speaker conversation, so the pipeline can be tried without recordings.

The "voices" are pulse trains filtered by vowel formants. They are easy to tell apart, so
scores on this signal only show that the code works; they say nothing about real speech.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480),
          (570, 840, 2410)]
VOICES = {"A": {"pitch": 110.0, "formant_scale": 0.92}, "B": {"pitch": 215.0, "formant_scale": 1.2}}


def _syllable(rng, sr, seconds, pitch, formant_scale):
    n = int(seconds * sr)
    f0 = pitch * rng.uniform(0.92, 1.1) * np.linspace(1.04, 0.95, n)
    phase = np.cumsum(f0 / sr)
    x = np.diff(np.floor(phase), prepend=0.0) + 0.01 * rng.standard_normal(n)
    for formant, bandwidth in zip(VOWELS[rng.integers(len(VOWELS))], (80, 100, 140)):
        r = np.exp(-np.pi * bandwidth / sr)
        theta = 2 * np.pi * formant * formant_scale / sr
        x = lfilter([1 - r], [1, -2 * r * np.cos(theta), r * r], x)
    ramp = int(0.02 * sr)
    envelope = np.ones(n)
    envelope[:ramp], envelope[-ramp:] = np.linspace(0, 1, ramp), np.linspace(1, 0, ramp)
    return x / (np.max(np.abs(x)) + 1e-9) * envelope


def make_conversation(sr=16000, n_turns=8, pause_sec=0.8, noise_db=-60.0, seed=0):
    """Return ``(audio, reference)`` with alternating speakers A and B."""
    rng = np.random.default_rng(seed)
    parts, reference, t = [np.zeros(int(pause_sec * sr))], [], pause_sec
    for turn in range(n_turns):
        name = "AB"[turn % 2]
        speech = np.concatenate([
            np.concatenate([_syllable(rng, sr, rng.uniform(0.08, 0.16), **VOICES[name]),
                            np.zeros(int(0.01 * sr))])
            for _ in range(rng.integers(18, 32))])
        reference.append({"start": t, "end": t + len(speech) / sr, "speaker": name})
        parts += [0.5 * speech, np.zeros(int(pause_sec * sr))]
        t = reference[-1]["end"] + int(pause_sec * sr) / sr
    audio = np.concatenate(parts)
    audio = audio + 10 ** (noise_db / 20) * rng.standard_normal(len(audio))
    return audio.astype(np.float32), reference
