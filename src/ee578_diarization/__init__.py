"""Classical MFCC-based speaker diarization, neural baselines and evaluation (EE 578)."""

from .pipeline import diarize_audio, run_pipeline

__version__ = "1.0.0"
__all__ = ["diarize_audio", "run_pipeline", "__version__"]
