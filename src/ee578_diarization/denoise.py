"""Noise cancellation by spectral gating (report section 4.2), using ``noisereduce``."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

MODES = ("stationary", "non-stationary")
QUIET_WINDOW_SEC = 0.5


def quietest_region(audio, sr, window_sec=QUIET_WINDOW_SEC):
    """Start and end (seconds) of the lowest-energy window, ignoring digital silence.

    Digital silence (all samples zero, for example padding) says nothing about the noise
    floor. Returns None when no usable window exists.
    """
    size = int(window_sec * sr)
    if size < 1 or len(audio) < 2 * size:
        return None
    hop = size // 2
    starts = np.arange(0, len(audio) - size + 1, hop)
    energy = np.array([np.mean(audio[s:s + size] ** 2) for s in starts])
    silent = np.array([np.mean(audio[s:s + size] == 0) > 0.1 for s in starts])
    energy[silent] = np.inf
    best = int(np.argmin(energy))
    if not np.isfinite(energy[best]):
        return None
    return float(starts[best] / sr), float((starts[best] + size) / sr)


def denoise_audio(audio, sr, mode="stationary", strength=0.8, threshold=1.5,
                  noise_region=None):
    """Attenuate background noise with a spectral gate.

    Parameters
    ----------
    mode : ``stationary`` for a constant noise floor, ``non-stationary`` for one that varies.
    strength : 0 to 1, how much of the detected noise is removed.
    threshold : gate sensitivity (theta in the report). In stationary mode it is the number of
        standard deviations above the noise mean; in non-stationary mode it is a multiple of
        the running noise estimate. A high value also removes quiet speech.
    noise_region : ``(start, end)`` in seconds of a noise-only part, stationary mode only.
        By default the quietest half second of the recording is used.
    """
    import noisereduce as nr

    if mode not in MODES:
        raise ValueError(f"Unknown denoising mode {mode!r}; use one of {MODES}")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    kwargs = {"y": audio, "sr": sr, "prop_decrease": strength, "n_fft": 1024}
    if mode == "stationary":
        region = noise_region or quietest_region(audio, sr)
        noise = None
        if region is not None:
            noise = audio[int(region[0] * sr):int(region[1] * sr)]
            if len(noise) < 1024:
                raise ValueError("noise_region is outside the audio or too short")
            logger.info("[Denoise] noise floor from %.2f-%.2f s", *region)
        kwargs.update(stationary=True, y_noise=noise, n_std_thresh_stationary=threshold)
    else:
        kwargs.update(stationary=False, thresh_n_mult_nonstationary=threshold)

    cleaned = np.nan_to_num(nr.reduce_noise(**kwargs)).astype(np.float32)
    logger.info("[Denoise] %s, strength=%.2f, threshold=%.2f", mode, strength, threshold)
    return cleaned
