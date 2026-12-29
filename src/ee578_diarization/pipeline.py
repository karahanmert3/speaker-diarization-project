"""The classical diarization pipeline, from audio file to speaker turns."""

from __future__ import annotations

import logging
from pathlib import Path

from .change_detection import detect_speaker_changes
from .denoise import denoise_audio
from .features import (
    absorb_internal_pauses,
    compute_vad_mask,
    extract_mfcc_features,
    frame_params,
    normalize_level,
    preprocess_audio,
)
from .io import write_csv
from .postprocess import (
    merge_same_speaker_turns,
    refine_diarization_to_speech_regions,
    smooth_speaker_flips,
)
from .segmentation import cluster_segments, compute_segment_representations, create_segments

logger = logging.getLogger(__name__)


def diarize_audio(
        audio, sr, *,
        # Noise cancellation
        denoise=False, denoise_mode="stationary", denoise_strength=0.8,
        denoise_threshold=1.5, denoise_noise_region=None,
        # Loudness normalisation (None switches it off)
        level_target_db=-20.0,
        # Voice activity detection
        vad_energy_threshold_db=-45.0, vad_zcr_threshold=0.12,
        # Feature extraction
        n_mfcc=13, use_delta=True,
        # Change detection, first pass
        change_detection_method="both", cosine_window_size=30, cosine_threshold=0.33,
        peak_min_distance_sec=0.6, prominence=0.07, bic_penalty=1.0,
        # Change detection, second pass on long segments
        two_pass=True, long_seg_sec=15.0, second_pass_window=20,
        second_pass_threshold=0.25, second_pass_gap_sec=0.2,
        # Segmentation
        internal_pause_merge_sec=0.5, min_segment_duration=0.8,
        merge_similarity_threshold=0.15,
        # Clustering
        n_speakers=2, clustering_method="kmeans", distance_threshold=0.5,
        use_covariance=False,
        # Post-processing
        flip_threshold_sec=0.8, flip_divergence_min_cosine=0.20,
        postprocess_silence=True, post_energy_floor_db=-55.0,
        post_min_part_duration=0.20, post_max_internal_silence_sec=1.5):
    """Diarize a mono signal. Returns a list of ``{"start", "end", "speaker"}`` dicts.

    The list is empty when no speech is found. Defaults match ``configs/default.yaml``.
    """
    if denoise:
        audio = denoise_audio(audio, sr, mode=denoise_mode, strength=denoise_strength,
                              threshold=denoise_threshold, noise_region=denoise_noise_region)

    if level_target_db is not None:
        audio = normalize_level(audio, sr, level_target_db)

    frame_length, hop_length = frame_params(sr)

    def frames(seconds):
        return max(1, int(seconds * sr / hop_length))

    mask = compute_vad_mask(audio, sr, frame_length, hop_length,
                            energy_threshold_db=vad_energy_threshold_db,
                            zcr_threshold=vad_zcr_threshold)
    mask = absorb_internal_pauses(mask, hop_length, sr, internal_pause_merge_sec)
    features, mask = extract_mfcc_features(audio, sr, frame_length, hop_length, mask,
                                           n_mfcc=n_mfcc, use_delta=use_delta)
    if len(features) == 0:
        logger.warning("No speech found. Try a lower vad_energy_threshold_db.")
        return []

    change_points = detect_speaker_changes(
        features, method=change_detection_method,
        cosine_window_size=max(1, min(cosine_window_size, len(features) // 4)),
        cosine_threshold=cosine_threshold,
        peak_min_distance_frames=frames(peak_min_distance_sec),
        prominence=prominence,
        bic_min_seg_frames=frames(peak_min_distance_sec),
        bic_penalty=bic_penalty,
        two_pass=two_pass, long_seg_frames=frames(long_seg_sec),
        second_pass_window=second_pass_window,
        second_pass_threshold=second_pass_threshold,
        second_pass_gap=frames(second_pass_gap_sec),
        second_pass_prominence=prominence * 0.8)

    segments = create_segments(change_points, features, mask, hop_length, sr,
                               min_duration_sec=min_segment_duration,
                               merge_similarity_threshold=merge_similarity_threshold)
    representations = compute_segment_representations(features, segments, use_covariance)
    labels = cluster_segments(representations, n_speakers=n_speakers,
                              method=clustering_method, distance_threshold=distance_threshold)

    turns = [{"start": s.start, "end": s.end, "speaker": f"SPEAKER_{label:02d}"}
             for s, label in zip(segments, labels)]
    turns = smooth_speaker_flips(turns, segments, features,
                                 flip_threshold_sec, flip_divergence_min_cosine)
    if postprocess_silence:
        turns = refine_diarization_to_speech_regions(
            audio, sr, turns, mask, hop_length,
            min_part_duration=post_min_part_duration,
            energy_floor_db=post_energy_floor_db,
            max_internal_silence_sec=post_max_internal_silence_sec)
    else:
        turns = merge_same_speaker_turns(turns, post_max_internal_silence_sec)

    duration = len(audio) / sr
    return [{"start": round(t["start"], 3), "end": round(min(t["end"], duration), 3),
             "speaker": t["speaker"]} for t in turns]


def run_pipeline(audio_file, output_dir=None, save_plot=True, **params):
    """Diarize a file. With ``output_dir``, also write ``<name>_classical.csv`` and a plot."""
    audio, sr = preprocess_audio(audio_file)
    turns = diarize_audio(audio, sr, **params)
    if output_dir is not None:
        stem = Path(audio_file).stem
        output_dir = Path(output_dir)
        write_csv(turns, output_dir / f"{stem}_classical.csv")
        if save_plot:
            from .plotting import plot_waveform

            plot_waveform(audio, sr, turns, output_dir / f"{stem}_waveform.png", title=stem)
    return turns
