# Speaker diarization: classical signal processing vs. neural systems

Speaker diarization answers "who spoke when" in a recording. This project implements a classical
MFCC-based pipeline from scratch and compares it with two pretrained neural systems,
[pyannote.audio](https://github.com/pyannote/pyannote-audio) and
[NVIDIA NeMo](https://github.com/NVIDIA-NeMo/NeMo).

Final project for **EE 578 Speech Processing**, Boğaziçi University, by Mert Karahan and
Yusuf Ali Gündoğdu. The full write-up is in [docs/report.pdf](docs/report.pdf).

## Results

Results from the report (section 7), measured against a manual Praat annotation of one recording of about
200 s with two speakers (81 segments, 3 of them overlapping speech that is not scored):

| Metric | Classical | pyannote | NeMo |
|---|---:|---:|---:|
| Segment accuracy | 78.2% | 87.2% | **91.0%** |
| Time match ratio | 96.2% | 98.7% | **100.0%** |
| Duration-weighted correct | 73.1% | 88.1% | **93.7%** |
| Duration-weighted speaker mismatch | 15.7% | 9.2% | **2.5%** |
| Predicted segments (reference: 81) | 28 | 45 | **68** |

![Speaker timelines of the reference and the three systems](docs/figures/report_timeline.png)

NeMo was given the true number of speakers. These numbers come from the original project scripts.
The classical pipeline has been repaired since, so running it again gives different numbers.
Section 9 of the report and [docs/CHANGES.md](docs/CHANGES.md) describe what changed and its effect.

## How the classical pipeline works

```mermaid
flowchart LR
    A[16 kHz mono audio] --> B[Noise cancellation<br>optional]
    B --> C[Loudness<br>normalisation]
    C --> D[Voice activity<br>detection]
    D --> E[MFCC + deltas]
    E --> F[Change detection<br>cosine + BIC]
    F --> G[Segments<br>mean + std]
    G --> H[K-means or<br>agglomerative]
    H --> I[Flip smoothing and<br>silence refinement]
    I --> J[start, end, speaker]
```

| Stage | Code |
|---|---|
| Spectral-gating noise cancellation | [`denoise.py`](src/ee578_diarization/denoise.py) |
| Loading, voice activity detection, MFCCs | [`features.py`](src/ee578_diarization/features.py) |
| Cosine-distance and BIC change detection | [`change_detection.py`](src/ee578_diarization/change_detection.py) |
| Segmentation, descriptors, clustering | [`segmentation.py`](src/ee578_diarization/segmentation.py) |
| Flip smoothing, silence refinement | [`postprocess.py`](src/ee578_diarization/postprocess.py) |
| Metrics and speaker mapping | [`evaluation.py`](src/ee578_diarization/evaluation.py) |
| pyannote and NeMo | [`baselines/`](src/ee578_diarization/baselines) |

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/karahanmert3/speaker-diarization-project.git
cd speaker-diarization-project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
diarize demo
```

`diarize demo` generates an artificial two-speaker conversation and processes it. It shows that
the installation works. The score says nothing about real speech.

## Usage

Put recordings in `data/raw/`. Results go to `outputs/` unless you set `-o`.

**1. Run the classical pipeline** on a recording with two speakers:

```bash
diarize run data/raw/meeting.wav --speakers 2
diarize run data/raw/market.wav --speakers 2 --config configs/noisy.yaml
```

This writes `outputs/meeting_classical.csv` and a waveform figure. All parameters are explained
in [configs/default.yaml](configs/default.yaml). Add `-v` before the command
(`diarize -v run ...`) to see every step.

**2. Run the neural baselines.** They need large packages that conflict with each other, so use
one environment for each, or the Colab notebooks in [notebooks/](notebooks).

```bash
pip install -r requirements-pyannote.txt
export HF_TOKEN=...              # Windows PowerShell: $env:HF_TOKEN = "..."
diarize pyannote data/raw/meeting.wav --speakers 2

pip install -r requirements-nemo.txt
diarize nemo data/raw/meeting.wav --speakers 2
```

For pyannote, first accept the conditions of
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and
[segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) on Hugging Face. Never commit
your token.

**3. Prepare the reference** from a Praat TextGrid, an RTTM file or the AMI annotations:

```bash
diarize convert data/annotations/meeting.TextGrid data/annotations/meeting.csv
diarize convert data/ami/segments data/annotations/ES2003b.csv --ami ES2003b --end 540
```

`--end 540` keeps the first 540 s, for a recording cropped to 9 minutes. Label overlapping speech
`OVERLAP` to exclude it from the scores.

**4. Evaluate** any number of systems against the reference:

```bash
diarize evaluate data/annotations/meeting.csv \
    classical=outputs/meeting_classical.csv \
    pyannote=outputs/meeting_pyannote.csv \
    nemo=outputs/meeting_nemo.csv
```

This writes the segment summary, the metrics including the diarization error rate, the agreement
between systems, a status for every reference segment, and the figures.

**5. Tune the classical pipeline** (optional):

```bash
diarize grid-search data/raw/dev.wav data/annotations/dev.csv --grid configs/grid_search.yaml
diarize run data/raw/meeting.wav --config outputs/dev_best.yaml
```

Tune on one recording and report results on others.

## File format

Every system writes the same CSV, with times in seconds:

```csv
start,end,speaker
0.51,3.27,SPEAKER_00
3.40,5.12,SPEAKER_01
```

## Limitations

- Overlapping speech is assigned to a single speaker.
- K-means needs the number of speakers. Agglomerative clustering can estimate it, but the result
  depends on `distance_threshold`.
- Runs of very short turns are often merged into one segment, which hides quick exchanges.
- MFCC statistics separate similar voices poorly, especially in meetings with several speakers.

## Data and privacy

Recordings are not included because they contain people's voices, and `.gitignore` keeps audio and
annotations out of the repository. See [data/README.md](data/README.md).

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests use generated audio, so they need no recordings. GitHub Actions runs them on every push.

## License

[MIT](LICENSE)
