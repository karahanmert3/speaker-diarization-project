"""The neural systems are replaced by small fakes: only our own glue code is tested."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from ee578_diarization.baselines import nemo, pyannote


class FakeAnnotation:
    def itertracks(self, yield_label):
        assert yield_label
        yield SimpleNamespace(start=0.0, end=1.0), "t0", "SPEAKER_00"
        yield SimpleNamespace(start=1.5, end=2.0), "t1", "SPEAKER_01"


def install_fake_pyannote(monkeypatch, version):
    calls = {}

    class Pipeline:
        def to(self, device):
            pass

        def __call__(self, audio, **options):
            calls["options"] = options
            result = FakeAnnotation()
            return SimpleNamespace(speaker_diarization=result) if version == 4 else result

    def from_pretrained_v4(model, token=None):
        calls["token"] = token
        return Pipeline() if token else None

    def from_pretrained_v3(model, use_auth_token=None):
        return from_pretrained_v4(model, use_auth_token)

    Pipeline.from_pretrained = staticmethod(
        from_pretrained_v4 if version == 4 else from_pretrained_v3)
    audio = ModuleType("pyannote.audio")
    audio.Pipeline = Pipeline

    class FakeTensor:
        def __getitem__(self, key):
            return self

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.device = str
    torch.from_numpy = lambda x: FakeTensor()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "pyannote", ModuleType("pyannote"))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    return calls


@pytest.mark.parametrize("version", [3, 4])
def test_pyannote_versions(monkeypatch, conversation_file, version):
    calls = install_fake_pyannote(monkeypatch, version)
    segments = pyannote.run_pyannote(conversation_file, token="hf_x", num_speakers=2)
    assert segments["speaker"].tolist() == ["SPEAKER_00", "SPEAKER_01"]
    assert calls == {"token": "hf_x", "options": {"num_speakers": 2}}


def test_pyannote_without_access(monkeypatch, conversation_file):
    install_fake_pyannote(monkeypatch, 3)
    with pytest.raises(RuntimeError, match="Accept its conditions"):
        pyannote.run_pyannote(conversation_file, token=None)


def test_missing_packages_are_explained(monkeypatch, conversation_file, tmp_path):
    for name in ("torch", "nemo", "pyannote.audio"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match="requirements-pyannote"):
        pyannote.run_pyannote(conversation_file)
    with pytest.raises(ImportError, match="requirements-nemo"):
        nemo.run_nemo(conversation_file, tmp_path)


def test_nemo_manifest_is_one_json_line(tmp_path):
    path = tmp_path / "manifest.json"
    nemo.write_manifest(tmp_path / "a.wav", path, num_speakers=2)
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["num_speakers"] == 2 and entry["label"] == "infer" and entry["duration"] is None


def test_nemo_config_domain_is_checked(tmp_path):
    with pytest.raises(ValueError, match="domain"):
        nemo.fetch_config("podcast", "2.5.0", tmp_path)
