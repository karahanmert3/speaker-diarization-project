import numpy as np
import pytest
from scipy.spatial.distance import cosine

from ee578_diarization.change_detection import (
    bic_change_detection,
    cosine_change_detection,
    cosine_distance,
    cosine_distance_curve,
    delta_bic,
    detect_speaker_changes,
)
from ee578_diarization.postprocess import (
    merge_same_speaker_turns,
    refine_diarization_to_speech_regions,
    smooth_speaker_flips,
)
from ee578_diarization.segmentation import (
    Segment,
    cluster_segments,
    compute_segment_representations,
    create_segments,
)

SR, HOP = 16000, 160


@pytest.fixture
def two_speakers():
    """600 frames whose distribution changes at frame 300."""
    rng = np.random.default_rng(0)
    offset = np.where(np.arange(10) % 2, 1.5, -1.5)
    return np.vstack([rng.standard_normal((300, 10)) + offset,
                      rng.standard_normal((300, 10)) - offset])


def test_cosine_curve_equals_the_direct_formula(two_speakers):
    x, w = two_speakers, 30
    expected = [cosine(x[i - w:i].mean(axis=0), x[i:i + w].mean(axis=0)) for i in range(w, 600 - w)]
    np.testing.assert_allclose(cosine_distance_curve(x, w)[w:600 - w], expected, atol=1e-9)


def test_cosine_distance_of_a_zero_vector_is_not_nan():
    assert cosine_distance(np.zeros(3), np.ones(3)) == 0


def test_both_detectors_find_the_change(two_speakers):
    peaks, _ = cosine_change_detection(two_speakers)
    assert len(peaks) == 1 and abs(peaks[0] - 300) <= 5
    points = bic_change_detection(two_speakers, min_seg_frames=40)
    assert len(points) >= 1 and np.abs(points - 300).max() <= 40


def test_delta_bic_sign(two_speakers):
    assert delta_bic(two_speakers[200:300], two_speakers[300:400]) < 0  # different speakers
    assert delta_bic(two_speakers[:100], two_speakers[100:200]) > 0  # same speaker


def test_bic_skips_windows_too_short_for_the_covariance():
    # 39 features and 40-frame windows used to give a change at nearly every candidate.
    x = np.random.default_rng(0).standard_normal((400, 39))
    assert len(bic_change_detection(x, min_seg_frames=15)) == 0


def test_very_short_input_has_no_changes():
    assert len(detect_speaker_changes(np.ones((3, 5)), cosine_window_size=1)) == 0


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="change detection"):
        detect_speaker_changes(np.ones((10, 2)), method="bci")


def test_silence_before_a_change_is_not_given_to_the_previous_segment():
    mask = np.r_[np.ones(100), np.zeros(300), np.ones(100)].astype(bool)
    features = np.random.default_rng(0).standard_normal((200, 5))
    first, second = create_segments([100], features, mask, HOP, SR)
    assert (first.start, first.end) == pytest.approx((0.0, 1.0))
    assert (second.start, second.end) == pytest.approx((4.0, 5.0))


def test_short_segment_joins_the_neighbour_with_the_smaller_gap():
    # 1 s speech, 1 s pause, 0.2 s speech, 0.1 s pause, 1 s speech; no acoustic similarity
    mask = np.r_[np.ones(100), np.zeros(100), np.ones(20), np.zeros(10), np.ones(100)].astype(bool)
    x = np.vstack([np.tile([1.0, 0, 0], (100, 1)), np.tile([0, 1.0, 0], (20, 1)),
                   np.tile([0, 0, 1.0], (100, 1))])
    segments = create_segments([100, 120], x, mask, HOP, SR)
    assert [(s.first, s.last) for s in segments] == [(0, 100), (100, 220)]


def test_segments_cover_all_speech_frames(two_speakers):
    mask = np.ones(600, dtype=bool)
    segments = create_segments([5, 50, 60, 300, 590], two_speakers, mask, HOP, SR, 0.7)
    assert segments[0].first == 0 and segments[-1].last == 600
    assert all(a.last == b.first for a, b in zip(segments, segments[1:]))
    assert all(s.last - s.first >= 70 for s in segments)


@pytest.mark.parametrize("use_covariance, dim", [(False, 20), (True, 75)])
def test_descriptor_parts_have_unit_norm(two_speakers, use_covariance, dim):
    segments = [Segment(0, 3, 0, 300), Segment(3, 6, 300, 600), Segment(6, 6.01, 599, 600)]
    r = compute_segment_representations(two_speakers, segments, use_covariance)
    assert r.shape == (3, dim)
    np.testing.assert_allclose(np.linalg.norm(r[0, :10]), 1)
    np.testing.assert_allclose(np.linalg.norm(r[0, 10:20]), 1)
    if use_covariance:
        np.testing.assert_allclose(np.linalg.norm(r[0, 20:]), 1)


@pytest.mark.parametrize("method", ["kmeans", "agglomerative"])
def test_clustering_labels_follow_first_appearance(method):
    r = np.array([[0, 1], [1, 0], [0.1, 1], [1, 0.1]])
    assert cluster_segments(r, n_speakers=2, method=method).tolist() == [0, 1, 0, 1]


def test_agglomerative_estimates_the_number_of_speakers():
    r = np.array([[0, 1], [1, 0], [0.1, 1], [1, 0.1]])
    assert len(set(cluster_segments(r, method="agglomerative", distance_threshold=0.5))) == 2


def test_clustering_edge_cases():
    assert cluster_segments(np.ones((1, 4)), 2, "kmeans").tolist() == [0]
    assert len(cluster_segments(np.eye(2), 5, "kmeans")) == 2
    with pytest.raises(ValueError, match="n_speakers"):
        cluster_segments(np.eye(3), None, "kmeans")
    with pytest.raises(ValueError, match="clustering method"):
        cluster_segments(np.eye(3), 2, "spectral")


def _turns(*spans):
    return [{"start": a, "end": b, "speaker": s} for a, b, s in spans]


@pytest.mark.parametrize("middle, expected", [([1.0, 0.1], "A"), ([0.0, 1.0], "B")])
def test_flip_is_corrected_only_when_the_middle_sounds_similar(middle, expected):
    x = np.vstack([np.tile([1.0, 0.0], (100, 1)), np.tile(middle, (50, 1)),
                   np.tile([1.0, 0.0], (100, 1))])
    segments = [Segment(0, 1, 0, 100), Segment(1, 1.5, 100, 150), Segment(1.5, 2.5, 150, 250)]
    turns = _turns((0, 1, "A"), (1, 1.5, "B"), (1.5, 2.5, "A"))
    assert smooth_speaker_flips(turns, segments, x)[1]["speaker"] == expected
    assert turns[1]["speaker"] == "B"  # the input is not modified


def test_refinement_keeps_short_pauses_and_removes_long_ones():
    runs = [(1, 100), (0, 100), (1, 100), (0, 300), (1, 101)]
    mask = np.concatenate([np.full(n, bool(value)) for value, n in runs])
    audio = np.full(len(mask) * HOP, 0.1)
    out = refine_diarization_to_speech_regions(audio, SR, _turns((0, 7, "A")), mask, HOP)
    assert [(t["start"], t["end"]) for t in out] == [(0, 3), (6, pytest.approx(7))]


def test_merge_same_speaker_turns():
    merged = merge_same_speaker_turns(
        _turns((0, 1, "A"), (1.2, 2, "A"), (2.1, 3, "B"), (9, 10, "B")), 0.5)
    assert merged == _turns((0, 2, "A"), (2.1, 3, "B"), (9, 10, "B"))
