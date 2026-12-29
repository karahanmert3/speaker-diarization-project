import numpy as np
import pytest

from ee578_diarization.denoise import denoise_audio, quietest_region
from ee578_diarization.features import (
    absorb_internal_pauses,
    compute_vad_mask,
    extract_mfcc_features,
    frame_params,
    mask_to_regions,
    normalize_level,
    preprocess_audio,
)

SR = 16000
FRAME, HOP = frame_params(SR)


def test_frame_params_match_the_report():
    assert (FRAME, HOP) == (400, 160)  # 25 ms and 10 ms at 16 kHz


def test_mask_to_regions():
    assert mask_to_regions([1, 1, 0, 0, 1]) == [(0, 2), (4, 5)]
    assert mask_to_regions([0, 0]) == []


def test_only_pauses_between_speech_are_absorbed():
    mask = np.r_[np.zeros(20), np.ones(50), np.zeros(20), np.ones(50), np.zeros(20)].astype(bool)
    out = absorb_internal_pauses(mask, HOP, SR, 0.5)
    assert mask_to_regions(out) == [(20, 140)]


def test_long_pauses_and_silent_recordings_stay_silent():
    long_pause = np.r_[np.ones(50), np.zeros(60), np.ones(50)].astype(bool)
    absorbed = absorb_internal_pauses(long_pause, HOP, SR, 0.5)
    assert mask_to_regions(absorbed) == [(0, 50), (110, 160)]
    assert not absorb_internal_pauses(np.zeros(40, dtype=bool), HOP, SR, 0.5).any()


def test_vad_result_does_not_depend_on_recording_level(conversation):
    audio, _ = conversation
    masks = [compute_vad_mask(normalize_level(audio * gain, SR), SR, FRAME, HOP)
             for gain in (1.0, 0.02)]
    assert masks[0].mean() > 0.5
    assert np.mean(masks[0] == masks[1]) > 0.99


def test_normalize_level_does_not_amplify_silence_without_limit():
    assert np.abs(normalize_level(np.full(SR, 1e-6, dtype=np.float32), SR)).max() < 1e-3
    assert not normalize_level(np.zeros(SR, dtype=np.float32), SR).any()


def test_mfcc_shape_and_normalisation(conversation):
    audio, _ = conversation
    mask = np.ones(len(audio) // HOP + 1, dtype=bool)
    features, mask = extract_mfcc_features(audio, SR, FRAME, HOP, mask)
    assert features.shape == (mask.sum(), 39)
    np.testing.assert_allclose(features.mean(axis=0), 0, atol=1e-3)


@pytest.mark.parametrize("n_samples", [800, SR])
def test_mfcc_without_speech_returns_no_rows(n_samples):
    audio = np.zeros(n_samples, dtype=np.float32)
    mask = np.zeros(n_samples // HOP + 1, dtype=bool)
    features, _ = extract_mfcc_features(audio, SR, FRAME, HOP, mask)
    assert features.shape == (0, 39)


def test_missing_audio_file():
    with pytest.raises(FileNotFoundError):
        preprocess_audio("does-not-exist.wav")


def test_quietest_region_ignores_digital_silence():
    rng = np.random.default_rng(0)
    audio = np.concatenate([np.zeros(SR), 0.3 * rng.standard_normal(SR),
                            0.01 * rng.standard_normal(SR)])
    start, end = quietest_region(audio, SR)
    assert 2.0 <= start < end <= 3.0


@pytest.mark.parametrize("mode", ["stationary", "non-stationary"])
def test_denoising_lowers_pauses_more_than_speech(conversation, mode):
    clean, reference = conversation
    noisy = clean + 0.02 * np.random.default_rng(0).standard_normal(len(clean)).astype(np.float32)
    cleaned = denoise_audio(noisy, SR, mode=mode)
    assert cleaned.shape == noisy.shape
    speech = np.zeros(len(clean), dtype=bool)
    for turn in reference.itertuples():
        speech[int(turn.start * SR):int(turn.end * SR)] = True

    def contrast_db(x):
        return 10 * np.log10(np.mean(x[speech] ** 2) / np.mean(x[~speech] ** 2))

    assert contrast_db(cleaned) > contrast_db(noisy) + 3


def test_denoise_rejects_bad_settings(conversation):
    with pytest.raises(ValueError, match="mode"):
        denoise_audio(conversation[0], SR, mode="magic")
    with pytest.raises(ValueError, match="noise_region"):
        denoise_audio(conversation[0], SR, noise_region=(9999, 10000))
