from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from ee578_diarization.cli import main
from ee578_diarization.config import PIPELINE_PARAMETERS, load_config, load_param_grid
from ee578_diarization.evaluation import compute_metrics
from ee578_diarization.grid_search import grid_search
from ee578_diarization.io import as_segments, read_segments, write_csv
from ee578_diarization.pipeline import diarize_audio

SR = 16000
CONFIGS = Path(__file__).parents[1] / "configs"


def test_easy_conversation_is_diarized(conversation):
    audio, reference = conversation
    turns = as_segments(diarize_audio(audio, SR))
    metrics, _ = compute_metrics(reference, turns)
    assert metrics["segment_accuracy"] >= 0.85
    assert metrics["dw_correct"] >= 0.75
    assert (turns["end"] <= len(audio) / SR + 1e-3).all()


def test_result_does_not_depend_on_recording_level(conversation):
    audio, _ = conversation
    assert len(diarize_audio(audio * 0.02, SR)) == len(diarize_audio(audio, SR))


def test_noise_cancellation_helps_on_a_noisy_recording(conversation):
    audio, reference = conversation
    noise = 0.03 * np.random.default_rng(0).standard_normal(len(audio)).astype(np.float32)

    def der(denoise):
        turns = as_segments(diarize_audio(audio + noise, SR, denoise=denoise))
        return compute_metrics(reference, turns)[0]["der"]

    assert der(denoise=True) < der(denoise=False)


@pytest.mark.parametrize("seconds", [0.05, 0.3, 5])
def test_silence_gives_no_turns(seconds):
    assert diarize_audio(np.zeros(int(seconds * SR), dtype=np.float32), SR) == []


@pytest.mark.parametrize("seconds", [0.3, 0.6, 1.2])
def test_very_short_audio_does_not_crash(conversation, seconds):
    audio = conversation[0][SR:SR + int(seconds * SR)]
    assert len(diarize_audio(audio, SR)) <= 2


def test_default_config_equals_the_code_defaults():
    assert load_config(CONFIGS / "default.yaml") == PIPELINE_PARAMETERS


@pytest.mark.parametrize("name", ["noisy.yaml", "original.yaml"])
def test_shipped_configs_run(conversation, name):
    assert diarize_audio(conversation[0], SR, **load_config(CONFIGS / name))


def test_config_errors(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("vad:\n  vad_treshold: 3\n")
    with pytest.raises(ValueError, match="unknown parameter 'vad_treshold'"):
        load_config(path)
    path.write_text("n_speakers: 3\n")
    with pytest.raises(ValueError, match="section"):
        load_config(path)
    path.write_text("clustering:\n  n_speakers: 3\n")
    with pytest.raises(ValueError, match="list"):
        load_param_grid(path)


def test_grid_search_keeps_integer_parameters(conversation_file, conversation):
    # All-numeric grids used to turn 2 into 2.0, which K-means and slicing reject.
    grid = {"n_speakers": [2, 3], "cosine_window_size": [20, 30]}
    results, best = grid_search(conversation_file, conversation[1], grid)
    assert len(results) == 4 and results["score"].is_monotonic_decreasing
    assert best["n_speakers"] == 2
    assert all(type(v) is int for v in best.values())


def test_shipped_grid_is_valid():
    assert load_param_grid(CONFIGS / "grid_search.yaml")


def test_cli_workflow(tmp_path, conversation_file, conversation, capsys):
    reference = write_csv(conversation[1], tmp_path / "ref.csv")
    out = tmp_path / "out"
    assert main(["run", str(conversation_file), "-o", str(out), "-k", "2"]) == 0
    predicted = out / "conversation_classical.csv"
    assert predicted.is_file() and (out / "conversation_waveform.png").is_file()

    assert main(["evaluate", str(reference), f"classical={predicted}", "-o", str(out / "ev")]) == 0
    assert "segment_accuracy" in capsys.readouterr().out

    grid = tmp_path / "grid.yaml"
    grid.write_text(yaml.safe_dump({"g": {"cosine_threshold": [0.3, 0.35]}}))
    assert main(["grid-search", str(conversation_file), str(reference), "-g", str(grid),
                 "-o", str(out)]) == 0
    assert load_config(out / "conversation_best.yaml")["cosine_threshold"] in (0.3, 0.35)

    denoised = tmp_path / "clean.wav"
    assert main(["denoise", str(conversation_file), "-o", str(denoised)]) == 0
    assert sf.info(denoised).samplerate == SR

    assert main(["convert", str(reference), str(tmp_path / "ref.rttm"), "--end", "10"]) == 0
    assert read_segments(tmp_path / "ref.rttm")["end"].max() <= 10


def test_cli_reports_errors_without_a_traceback(capsys):
    assert main(["run", "missing.wav"]) == 1
    assert "Audio file not found" in capsys.readouterr().err
