"""pyannote.audio baseline (report section 5)."""

from __future__ import annotations

import logging

from ..features import preprocess_audio
from ..io import as_segments

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "pyannote/speaker-diarization-3.1"


def _load_pipeline(model, token):
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained(model, token=token)  # pyannote.audio 4
    except TypeError:
        pipeline = Pipeline.from_pretrained(model, use_auth_token=token)  # pyannote.audio 3
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {model}. Accept its conditions on huggingface.co (and those of "
            "the models it uses), then pass a valid token in HF_TOKEN.")
    return pipeline


def run_pyannote(audio_file, token=None, num_speakers=None, model=DEFAULT_MODEL, device=None):
    """Diarize a file with a pretrained pyannote pipeline. Returns a segment table."""
    try:
        import torch

        pipeline = _load_pipeline(model, token)
    except ImportError as exc:
        raise ImportError("pyannote.audio is not installed. "
                          "Run: pip install -r requirements-pyannote.txt") from exc

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(torch.device(device))
    logger.info("[pyannote] %s on %s", model, device)

    # Same 16 kHz mono signal as the other systems
    audio, sr = preprocess_audio(audio_file)
    options = {} if num_speakers is None else {"num_speakers": num_speakers}
    output = pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": sr}, **options)
    annotation = getattr(output, "speaker_diarization", output)  # wrapped since version 4
    return as_segments([{"start": turn.start, "end": turn.end, "speaker": speaker}
                        for turn, _, speaker in annotation.itertracks(yield_label=True)])
