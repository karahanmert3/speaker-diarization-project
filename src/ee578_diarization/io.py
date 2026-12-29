"""Reading and writing speaker segments.

Everything is converted to one table with the columns ``start, end, speaker`` (seconds).
Supported inputs: that CSV, RTTM, Praat TextGrid, whitespace-separated text and the AMI
manual segment annotations.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

COLUMNS = ["start", "end", "speaker"]
SILENCE_LABELS = {"", "sil", "silence", "silent", "<sil>", "sp", "#", "pause", "noise"}


def as_segments(rows, source="segments"):
    """Validate and sort segments. Accepts a DataFrame or a list of dicts."""
    df = pd.DataFrame(rows, columns=COLUMNS) if isinstance(rows, list) else rows[COLUMNS].copy()
    df["start"] = pd.to_numeric(df["start"], errors="raise").astype(float)
    df["end"] = pd.to_numeric(df["end"], errors="raise").astype(float)
    if df[COLUMNS].isna().any().any():
        raise ValueError(f"{source}: empty start, end or speaker value")
    if (df["end"] < df["start"]).any():
        bad = df[df["end"] < df["start"]].iloc[0]
        raise ValueError(f"{source}: segment ends before it starts ({bad.start} > {bad.end})")
    df["speaker"] = df["speaker"].astype(str).str.strip()
    df = df[df["end"] > df["start"]]
    return df.sort_values(["start", "end"]).reset_index(drop=True)


def crop_segments(df, start=0.0, end=None, shift=True):
    """Keep the part of each segment inside [start, end]; optionally move ``start`` to 0."""
    out = df.copy()
    out["start"] = out["start"].clip(lower=start)
    out["end"] = out["end"].clip(lower=start, upper=end)
    out = out[out["end"] > out["start"]].reset_index(drop=True)
    if shift:
        out[["start", "end"]] -= start
    return out


# --------------------------------------------------------------------------- CSV and text

def _read_csv(path):
    df = pd.read_csv(path, skipinitialspace=True, dtype={"speaker": str})
    rename = {}
    for col in df.columns:
        name = str(col).strip().lower()
        for target, keys in (("start", ("start",)), ("end", ("end",)),
                             ("speaker", ("speaker", "label"))):
            if target not in rename.values() and any(
                    re.search(rf"(^|[^a-z]){k}([^a-z]|$)", name) for k in keys):
                rename[col] = target
                break
    df = df.rename(columns=rename)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; expected start,end,speaker")
    return df


def _read_text(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
    if df.shape[1] == 4:  # index start end speaker
        df = df.iloc[:, 1:]
    if df.shape[1] != 3:
        raise ValueError(f"{path}: expected 'start end speaker' or 'index start end speaker'")
    df.columns = COLUMNS
    return df


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    as_segments(rows, str(path)).round(3).to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- RTTM

def read_rttm(path):
    rows, recordings = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 8:
            raise ValueError(f"{path}:{number}: malformed RTTM line")
        recordings.add(fields[1])
        start = float(fields[3])
        rows.append({"start": start, "end": start + float(fields[4]), "speaker": fields[7]})
    if len(recordings) > 1:
        raise ValueError(f"{path} contains several recordings: {sorted(recordings)}")
    return as_segments(rows, str(path))


def write_rttm(rows, path, recording_id):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = as_segments(rows)
    df["speaker"] = df["speaker"].str.replace(r"\s+", "_", regex=True)
    recording_id = re.sub(r"\s+", "_", recording_id)
    lines = [f"SPEAKER {recording_id} 1 {r.start:.3f} {r.end - r.start:.3f} "
             f"<NA> <NA> {r.speaker} <NA> <NA>" for r in df.itertuples()]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- Praat TextGrid

# Praat itself reads only free-standing strings, numbers and flags, and ignores everything
# else. Doing the same handles the "long" and the "short" text format with one parser.
_TOKEN = re.compile(
    r'"((?:[^"]|"")*)"|(?<!\S)([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?!\S)|(<exists>|<absent>)')


def _decode_praat(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_textgrid(path):
    """Return ``{tier name: [(start, end, label), ...]}`` for all interval tiers."""
    tokens = []
    for text, number, flag in _TOKEN.findall(_decode_praat(Path(path).read_bytes())):
        tokens.append(float(number) if number else flag if flag else text.replace('""', '"'))
    if len(tokens) < 2 or tokens[1] != "TextGrid":
        raise ValueError(f"{path}: not a Praat TextGrid text file")
    stream = iter(tokens[2:])
    try:
        next(stream), next(stream)  # global xmin, xmax
        if next(stream) != "<exists>":
            return {}
        tiers = {}
        for _ in range(int(next(stream))):
            tier_class, name = next(stream), next(stream)
            next(stream), next(stream)  # tier xmin, xmax
            count = int(next(stream))
            if tier_class == "IntervalTier":
                items = [(next(stream), next(stream), next(stream)) for _ in range(count)]
                key, k = name, 2
                while key in tiers:
                    key, k = f"{name}_{k}", k + 1
                tiers[key] = items
            else:  # TextTier: points, not intervals
                for _ in range(count):
                    next(stream), next(stream)
    except (StopIteration, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{path}: damaged TextGrid file") from exc
    return tiers


def read_textgrid(path, tier=None, tier_per_speaker=False):
    """Read speaker intervals from a TextGrid.

    By default one tier holds the speaker names as labels (``tier`` selects it when there are
    several). With ``tier_per_speaker``, each tier belongs to one speaker, the tier name is
    the speaker, and every non-silent interval counts as that person's speech.
    """
    tiers = parse_textgrid(path)
    if not tiers:
        raise ValueError(f"{path}: no interval tiers")
    if tier_per_speaker:
        chosen = {n: v for n, v in tiers.items() if tier is None or n == tier}
    elif tier is not None:
        chosen = {n: v for n, v in tiers.items() if n == tier}
    elif len(tiers) == 1:
        chosen = tiers
    else:
        raise ValueError(f"{path} has several tiers {list(tiers)}. Choose one with --tier, "
                         "or use --tier-per-speaker")
    if not chosen:
        raise ValueError(f"{path}: no tier named {tier!r}; found {list(tiers)}")
    rows = [{"start": a, "end": b, "speaker": name if tier_per_speaker else label.strip()}
            for name, items in chosen.items() for a, b, label in items
            if label.strip().lower() not in SILENCE_LABELS]
    return as_segments(rows, str(path))


# --------------------------------------------------------------------------- AMI corpus

def read_ami_segments(meeting_id, segments_dir):
    """Read AMI manual annotations (``ami_public_manual_*/segments``) for one meeting.

    ``meeting_id`` must include the session letter (``ES2002a``). Sessions a to d are separate
    recordings that all start at 0 s, so they can't share one timeline.
    """
    segments_dir = Path(segments_dir)
    if not segments_dir.is_dir():
        raise FileNotFoundError(f"AMI segments folder not found: {segments_dir}")
    pattern = re.compile(rf"^{re.escape(meeting_id)}\.([A-Z])\.segments\.xml$")
    files = {m.group(1): f for f in sorted(segments_dir.iterdir())
             if (m := pattern.match(f.name))}
    if not files:
        sessions = sorted({f.name.split(".")[0] for f in
                           segments_dir.glob(f"{meeting_id}*.segments.xml")})
        hint = f" Did you mean one of {sessions}?" if sessions else ""
        raise FileNotFoundError(f"No AMI annotations for {meeting_id!r} in {segments_dir}.{hint}")
    rows = [{"start": float(seg.attrib["transcriber_start"]),
             "end": float(seg.attrib["transcriber_end"]), "speaker": speaker}
            for speaker, file in files.items()
            for seg in ET.parse(file).getroot().iter("segment")]
    return as_segments(rows, meeting_id)


# --------------------------------------------------------------------------- Dispatch

def read_segments(path, **textgrid_options):
    """Read a segment file in any supported format, chosen by its extension."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Segment file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".textgrid":
        return read_textgrid(path, **textgrid_options)
    if suffix == ".rttm":
        return read_rttm(path)
    return as_segments(_read_csv(path) if suffix == ".csv" else _read_text(path), str(path))
