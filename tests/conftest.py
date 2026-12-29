import pytest
import soundfile as sf

from ee578_diarization.io import as_segments
from ee578_diarization.synthetic import make_conversation

SR = 16000


@pytest.fixture(scope="session")
def conversation():
    """``(audio, reference table)`` of a generated two-speaker conversation."""
    audio, reference = make_conversation(sr=SR)
    return audio, as_segments(reference)


@pytest.fixture(scope="session")
def conversation_file(conversation, tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "conversation.wav"
    sf.write(path, conversation[0], SR)
    return path
