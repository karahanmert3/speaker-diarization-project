"""NVIDIA NeMo ``ClusteringDiarizer`` baseline (report section 5)."""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from pathlib import Path

from ..features import preprocess_audio
from ..io import read_rttm

logger = logging.getLogger(__name__)

CONFIG_URL = ("https://raw.githubusercontent.com/NVIDIA-NeMo/NeMo/{ref}/examples/speaker_tasks/"
              "diarization/conf/inference/diar_infer_{domain}.yaml")
DOMAINS = ("telephonic", "meeting", "general")


def write_manifest(audio_path, manifest_path, num_speakers=None):
    """Write NeMo's one-line JSON manifest for a single recording."""
    entry = {"audio_filepath": str(Path(audio_path).resolve()), "offset": 0, "duration": None,
             "label": "infer", "text": "-", "num_speakers": num_speakers,
             "rttm_filepath": None, "uem_filepath": None}
    Path(manifest_path).write_text(json.dumps(entry) + "\n", encoding="utf-8")
    return entry


def fetch_config(domain, nemo_version, folder):
    """Download the inference config that belongs to the installed NeMo version."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; use one of {DOMAINS}")
    target = Path(folder) / f"diar_infer_{domain}_{nemo_version}.yaml"
    if not target.exists():
        url = CONFIG_URL.format(ref=f"v{nemo_version}", domain=domain)
        logger.info("[NeMo] downloading %s", url)
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())
    return target


def run_nemo(audio_file, work_dir, num_speakers=None, domain="telephonic", config_path=None):
    """Diarize a file with NeMo. Returns a segment table; raw outputs stay in ``work_dir``.

    With ``num_speakers`` the clustering uses that known count, as in the report. Without it
    NeMo estimates the number of speakers.
    """
    try:
        import nemo
        import soundfile as sf
        import torch
        from nemo.collections.asr.models import ClusteringDiarizer
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ImportError("NeMo is not installed. "
                          "Run: pip install -r requirements-nemo.txt") from exc

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # NeMo derives the output name from the file name, so dots and spaces are removed.
    stem = re.sub(r"\W+", "_", Path(audio_file).stem)
    wav = work_dir / f"{stem}.wav"
    audio, sr = preprocess_audio(audio_file)
    sf.write(wav, audio, sr, subtype="PCM_16")
    manifest = work_dir / "manifest.json"
    write_manifest(wav, manifest, num_speakers)

    cfg = OmegaConf.load(config_path or fetch_config(domain, nemo.__version__, work_dir))
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.num_workers = 0
    cfg.diarizer.manifest_filepath = str(manifest)
    cfg.diarizer.out_dir = str(work_dir)
    cfg.diarizer.oracle_vad = False
    cfg.diarizer.clustering.parameters.oracle_num_speakers = num_speakers is not None

    ClusteringDiarizer(cfg=cfg).diarize()
    rttm = work_dir / "pred_rttms" / f"{stem}.rttm"
    if not rttm.is_file():
        raise RuntimeError(f"NeMo finished without writing {rttm}")
    return read_rttm(rttm)
