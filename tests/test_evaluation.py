import pytest

from ee578_diarization.evaluation import (
    compute_metrics,
    diarization_error_rate,
    evaluate_systems,
    map_speakers,
    match_segments,
)
from ee578_diarization.grid_search import score_against_reference
from ee578_diarization.io import as_segments


def seg(*rows):
    return as_segments([{"start": a, "end": b, "speaker": s} for a, b, s in rows])


REFERENCE = seg((0, 4, "A"), (4, 8, "B"), (8, 9, "OVERLAP"), (9, 10, "A"), (12, 13, "B"))


def test_perfect_prediction_with_other_names():
    reference = seg((0, 4, "A"), (4, 8, "B"))
    metrics, _ = compute_metrics(reference, seg((0, 4, "x"), (4, 8, "y")))
    assert metrics["segment_accuracy"] == metrics["dw_correct"] == 1
    assert metrics["der"] == pytest.approx(0)


def test_each_status():
    predicted = seg((0, 4, "x"), (4, 8, "y"), (8.5, 10, "y"))
    matches = match_segments(REFERENCE, predicted)
    assert matches["status"].tolist() == [
        "correct", "correct", "overlap_region", "speaker_mismatch", "no_time_match"]
    metrics, _ = compute_metrics(REFERENCE, predicted)
    assert metrics["segment_accuracy"] == 0.5  # 2 of 4, the overlap region is not counted
    assert metrics["time_match_ratio"] == 0.75
    assert metrics["dw_correct"] == pytest.approx(0.8)
    assert metrics["dw_speaker_mismatch"] == pytest.approx(0.1)
    assert metrics["dw_missed"] == metrics["dw_time_error"] == pytest.approx(0.1)


def test_duration_weighted_ratios_add_up_to_one():
    metrics, _ = compute_metrics(REFERENCE, seg((1, 5, "x"), (4.5, 7, "y"), (9.5, 12.2, "x")))
    total = metrics["dw_correct"] + metrics["dw_speaker_mismatch"] + metrics["dw_missed"]
    assert total == pytest.approx(1)


def test_mapping_maximises_the_total_overlap():
    # Greedy matching would pair x with A (5 s) and leave y without a partner.
    reference = seg((0, 5, "A"), (5, 9, "B"), (10, 14, "A"))
    predicted = seg((0, 9, "x"), (10, 14, "y"))
    assert map_speakers(reference, predicted) == {"x": "B", "y": "A"}


def test_extra_predicted_speaker_is_never_correct():
    # The unmapped speaker has the same name as a reference speaker.
    reference = seg((0, 5, "S0"), (5, 10, "S1"))
    predicted = seg((0, 4, "S2"), (4, 5, "S0"), (5, 10, "S1"))
    assert map_speakers(reference, predicted) == {"S2": "S0", "S1": "S1"}
    metrics, _ = compute_metrics(reference, predicted)
    assert metrics["dw_correct"] == pytest.approx(0.9)
    score = score_against_reference(predicted, reference)
    assert (score["match_ratio"], score["mismatch_ratio"]) == pytest.approx((2 / 3, 1 / 3))


def test_der_components():
    reference = seg((0, 10, "A"), (10, 20, "B"))
    predicted = seg((1, 10, "x"), (10, 12, "x"), (12, 20, "y"), (20, 23, "y"))
    der = diarization_error_rate(reference, predicted)
    assert der["missed"] == pytest.approx(0.05)
    assert der["confusion"] == pytest.approx(0.10)
    assert der["false_alarm"] == pytest.approx(0.15)
    assert der["der"] == pytest.approx(0.30)


def test_der_with_simultaneous_speakers_and_collar():
    reference = seg((0, 10, "A"), (8, 12, "B"))
    predicted = seg((0, 10, "x"), (10, 12, "y"))
    assert diarization_error_rate(reference, predicted)["der"] == pytest.approx(2 / 14)
    assert diarization_error_rate(reference, predicted, skip_overlap=True)["der"] == 0
    shifted = seg((0.2, 10, "x"), (10, 12, "y"))
    with_collar = diarization_error_rate(seg((0, 10, "A"), (10, 12, "B")), shifted, collar=0.25)
    assert with_collar["der"] == 0


def test_empty_prediction():
    metrics, _ = compute_metrics(REFERENCE, as_segments([]))
    assert metrics["segment_accuracy"] == 0
    assert metrics["der"] == metrics["dw_missed"] == 1


def test_evaluate_systems_writes_tables_and_figures(tmp_path):
    systems = {"classical": seg((0, 4, "x"), (4, 8, "y")), "nemo": seg((0, 9, "s"), (12, 13, "t"))}
    result = evaluate_systems(REFERENCE, systems, tmp_path)
    assert list(result["metrics"].columns) == ["classical", "nemo"]
    assert len(result["pairwise"]) == 1
    assert {p.name for p in tmp_path.iterdir()} == {
        "segment_summary.csv", "metrics.csv", "pairwise_agreement.csv", "segments_classical.csv",
        "segments_nemo.csv", "timelines.png", "error_timelines.png", "match_types.png"}


def test_reference_must_be_scorable():
    with pytest.raises(ValueError, match="no scorable"):
        evaluate_systems(seg((0, 1, "overlap")), {"a": seg((0, 1, "x"))})
