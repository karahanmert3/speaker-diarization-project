"""Command line interface: ``diarize <command>``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

DEFAULT_OUTPUT = Path("outputs")


def _named_file(text):
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=FILE, got {text!r}")
    if not all(c.isalnum() or c in "-_" for c in name):
        raise argparse.ArgumentTypeError(f"system name {name!r} may only use letters, digits, - _")
    return name, Path(path)


def _load_params(args):
    from .config import load_config

    params = load_config(args.config) if args.config else {}
    if getattr(args, "speakers", None) is not None:
        params["n_speakers"] = args.speakers
    return params


def cmd_run(args):
    from .pipeline import run_pipeline

    params = _load_params(args)
    if args.denoise:
        params["denoise"] = True
    turns = run_pipeline(args.audio, args.output, save_plot=not args.no_plot, **params)
    for t in turns:
        print(f"{t['start']:9.2f} {t['end']:9.2f}  {t['speaker']}")
    print(f"\n{len(turns)} segments written to "
          f"{args.output / (args.audio.stem + '_classical.csv')}")


def cmd_denoise(args):
    import soundfile as sf

    from .denoise import denoise_audio
    from .features import preprocess_audio

    audio, sr = preprocess_audio(args.audio)
    cleaned = denoise_audio(audio, sr, args.mode, args.strength, args.threshold,
                            tuple(args.noise_region) if args.noise_region else None)
    out = args.output or DEFAULT_OUTPUT / f"{args.audio.stem}_denoised.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, cleaned, sr, subtype="PCM_16")
    print(f"Written to {out}")


def cmd_convert(args):
    from .io import crop_segments, read_ami_segments, read_segments, write_csv, write_rttm

    if args.ami:
        segments = read_ami_segments(args.ami, args.input)
        name = args.ami
    else:
        options = {}
        if args.input.suffix.lower() == ".textgrid":
            options = {"tier": args.tier, "tier_per_speaker": args.tier_per_speaker}
        segments = read_segments(args.input, **options)
        name = args.input.stem
    if args.start or args.end is not None:
        segments = crop_segments(segments, args.start, args.end)
    if args.output.suffix.lower() == ".rttm":
        write_rttm(segments, args.output, name)
    else:
        write_csv(segments, args.output)
    print(f"{len(segments)} segments, speakers {sorted(segments['speaker'].unique())} "
          f"written to {args.output}")


def cmd_pyannote(args):
    from .baselines.pyannote import run_pyannote
    from .io import write_csv

    segments = run_pyannote(args.audio, os.environ.get("HF_TOKEN"), args.speakers, args.model)
    out = write_csv(segments, args.output / f"{args.audio.stem}_pyannote.csv")
    print(f"{len(segments)} segments written to {out}")


def cmd_nemo(args):
    from .baselines.nemo import run_nemo
    from .io import write_csv

    segments = run_nemo(args.audio, args.output / "nemo" / args.audio.stem, args.speakers,
                        args.domain, args.nemo_config)
    out = write_csv(segments, args.output / f"{args.audio.stem}_nemo.csv")
    print(f"{len(segments)} segments written to {out}")


def _evaluate(reference, predictions, output, collar):
    from .evaluation import evaluate_systems

    result = evaluate_systems(reference, predictions, output, collar)
    print("\nSegment summary\n" + result["summary"].round(2).to_string())
    print("\nMetrics against the reference\n" + result["metrics"].round(3).to_string())
    if len(result["pairwise"]):
        print("\nAgreement between systems\n"
              + result["pairwise"].round(3).to_string(index=False))
    print(f"\nTables and figures written to {output}")


def cmd_evaluate(args):
    from .io import crop_segments, read_segments

    names = [name for name, _ in args.systems]
    if len(set(names)) != len(names) or "reference" in names:
        raise ValueError("System names must be unique, and 'reference' is reserved")
    reference = read_segments(args.reference)
    predictions = {name: read_segments(path) for name, path in args.systems}
    if args.start or args.end is not None:
        reference = crop_segments(reference, args.start, args.end, shift=False)
        predictions = {k: crop_segments(v, args.start, args.end, shift=False)
                       for k, v in predictions.items()}
    _evaluate(reference, predictions, args.output, args.collar)


def cmd_grid_search(args):
    from .config import load_param_grid, save_config
    from .grid_search import grid_search
    from .io import read_segments

    results, best = grid_search(args.audio, read_segments(args.reference),
                                load_param_grid(args.grid), _load_params(args))
    args.output.mkdir(parents=True, exist_ok=True)
    table = args.output / f"{args.audio.stem}_grid_search.csv"
    results.round(4).to_csv(table, index=False)
    config = save_config(best, args.output / f"{args.audio.stem}_best.yaml")
    print(results.head(args.top).round(3).to_string(index=False))
    print(f"\nAll results: {table}\nBest configuration: {config}")


def cmd_demo(args):
    import soundfile as sf

    from .io import as_segments, write_csv
    from .pipeline import run_pipeline
    from .synthetic import make_conversation

    audio, reference = make_conversation()
    args.output.mkdir(parents=True, exist_ok=True)
    wav = args.output / "demo.wav"
    sf.write(wav, audio, 16000)
    write_csv(reference, args.output / "demo_reference.csv")
    turns = run_pipeline(wav, args.output)
    print("Synthetic conversation: this checks the installation, not the accuracy on speech.")
    _evaluate(as_segments(reference), {"classical": as_segments(turns)}, args.output, 0.0)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="diarize", description="Speaker diarization: classical pipeline, neural baselines "
                                    "and evaluation (EE 578).")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every pipeline step")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, func, help_text, output=DEFAULT_OUTPUT):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(func=func)
        if output is not None:
            p.add_argument("-o", "--output", type=Path, default=output,
                           help=f"output folder (default: {output})")
        return p

    p = add("run", cmd_run, "Run the classical MFCC pipeline on a recording")
    p.add_argument("audio", type=Path)
    p.add_argument("-c", "--config", type=Path, help="YAML file from configs/")
    p.add_argument("-k", "--speakers", type=int, help="number of speakers")
    p.add_argument("--denoise", action="store_true", help="apply noise cancellation first")
    p.add_argument("--no-plot", action="store_true", help="do not save the waveform figure")

    p = add("denoise", cmd_denoise, "Write a denoised copy of a recording", output=None)
    p.add_argument("audio", type=Path)
    p.add_argument("-o", "--output", type=Path, help="output .wav file")
    p.add_argument("--mode", choices=["stationary", "non-stationary"], default="stationary")
    p.add_argument("--strength", type=float, default=0.8, help="0 to 1 (default: 0.8)")
    p.add_argument("--threshold", type=float, default=1.5, help="gate sensitivity (default: 1.5)")
    p.add_argument("--noise-region", type=float, nargs=2, metavar=("START", "END"),
                   help="seconds of a noise-only part (default: quietest half second)")

    p = add("convert", cmd_convert,
            "Convert TextGrid, RTTM, CSV or AMI annotations to CSV or RTTM", output=None)
    p.add_argument("input", type=Path, help="annotation file, or the AMI segments folder")
    p.add_argument("output", type=Path, help=".csv or .rttm file to write")
    p.add_argument("--ami", metavar="MEETING", help="AMI meeting to read, e.g. ES2003b")
    p.add_argument("--tier", help="TextGrid tier to read")
    p.add_argument("--tier-per-speaker", action="store_true",
                   help="each TextGrid tier belongs to one speaker")
    p.add_argument("--start", type=float, default=0.0, help="crop: this second becomes 0")
    p.add_argument("--end", type=float, help="crop: ignore everything after this second")

    p = add("pyannote", cmd_pyannote, "Run the pyannote.audio baseline (token in HF_TOKEN)")
    p.add_argument("audio", type=Path)
    p.add_argument("-k", "--speakers", type=int, help="known number of speakers")
    p.add_argument("--model", default="pyannote/speaker-diarization-3.1")

    p = add("nemo", cmd_nemo, "Run the NVIDIA NeMo baseline")
    p.add_argument("audio", type=Path)
    p.add_argument("-k", "--speakers", type=int, help="known number of speakers")
    p.add_argument("--domain", choices=["telephonic", "meeting", "general"], default="telephonic")
    p.add_argument("--nemo-config", type=Path, help="use this NeMo YAML instead")

    p = add("evaluate", cmd_evaluate, "Compare one or more systems with a reference",
            output=DEFAULT_OUTPUT / "evaluation")
    p.add_argument("reference", type=Path, help="CSV, RTTM or TextGrid")
    p.add_argument("systems", type=_named_file, nargs="+", metavar="NAME=FILE")
    p.add_argument("--collar", type=float, default=0.0,
                   help="DER collar in seconds on each side of a boundary (default: 0)")
    p.add_argument("--start", type=float, default=0.0, help="score only from this second")
    p.add_argument("--end", type=float, help="score only up to this second")

    p = add("grid-search", cmd_grid_search, "Tune the classical pipeline against a reference")
    p.add_argument("audio", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("-g", "--grid", type=Path, required=True, help="e.g. configs/grid_search.yaml")
    p.add_argument("-c", "--config", type=Path, help="base configuration")
    p.add_argument("-k", "--speakers", type=int, help="number of speakers")
    p.add_argument("--top", type=int, default=5, help="results to print (default: 5)")

    add("demo", cmd_demo, "Try the pipeline on a generated conversation",
        output=DEFAULT_OUTPUT / "demo")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        if args.verbose:
            logging.exception("Failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
