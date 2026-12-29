"""Figures: waveform with speaker turns, system timelines and error overviews."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .evaluation import OVERLAP_LABELS, STATUSES

INK, INK_MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SPEAKER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#8c8c8c"
STATUS_COLORS = {"correct": "#0aac23", "speaker_mismatch": "#fbb315",
                 "no_time_match": "#dc3c3d", "overlap_region": "#c2c2c2"}
STATUS_NAMES = {"correct": "Correct", "speaker_mismatch": "Speaker mismatch",
                "no_time_match": "No time match", "overlap_region": "Overlap region (not scored)"}


def _speaker_colors(names):
    regular = [n for n in sorted(set(names))
               if n.lower() not in OVERLAP_LABELS and not n.endswith("(unmatched)")]
    colors = {n: SPEAKER_COLORS[i] if i < len(SPEAKER_COLORS) else OTHER_COLOR
              for i, n in enumerate(regular)}
    return {n: colors.get(n, OTHER_COLOR) for n in [*regular, *sorted(set(names) - set(regular))]}


def _new_axes(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    ax = fig.add_subplot()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def _finish(fig, ax, path, title, handles):
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    if handles:
        fig.legend(handles=handles, loc="outside lower left", ncols=min(len(handles), 6),
                   frameon=False, labelcolor=INK_MUTED, fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    return path


def _lanes(ax, names):
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Time (s)", color=INK_MUTED)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def plot_waveform(audio, sr, turns, path, title="Audio", max_columns=4000):
    """Waveform envelope with one coloured band per speaker turn."""
    fig, ax = _new_axes(14, 3.6)
    # Drawing the min/max of each block looks the same as millions of raw samples.
    step = max(1, len(audio) // max_columns)
    blocks = audio[:len(audio) // step * step].reshape(-1, step)
    t = (np.arange(len(blocks)) + 0.5) * step / sr
    ax.fill_between(t, blocks.min(axis=1), blocks.max(axis=1), color=INK_MUTED,
                    linewidth=0.3, zorder=2)
    colors = _speaker_colors([x["speaker"] for x in turns])
    for turn in turns:
        ax.axvspan(turn["start"], turn["end"], color=colors[turn["speaker"]],
                   alpha=0.35, linewidth=0, zorder=1)
    ax.set_xlim(0, len(audio) / sr)
    ax.set_xlabel("Time (s)", color=INK_MUTED)
    ax.set_ylabel("Amplitude", color=INK_MUTED)
    return _finish(fig, ax, path, f"Predicted speaker turns: {title}",
                   [Patch(color=c, alpha=0.6, label=n) for n, c in colors.items()])


def plot_timelines(systems, path):
    """Who speaks when, one lane per system (report figure 2)."""
    fig, ax = _new_axes(14, 1.3 + 0.55 * len(systems))
    colors = _speaker_colors([s for df in systems.values() for s in df["speaker"]])
    for lane, df in enumerate(systems.values()):
        for name, group in df.groupby("speaker"):
            ax.broken_barh(list(zip(group["start"], group["end"] - group["start"])),
                           (lane - 0.28, 0.56), color=colors[name], linewidth=0)
    _lanes(ax, list(systems))
    return _finish(fig, ax, path, "Speaker timeline, colours matched to the reference",
                   [Patch(color=c, label=n) for n, c in colors.items()])


def plot_error_timelines(matches, path):
    """Status of every reference segment, one lane per system (report figure 3)."""
    fig, ax = _new_axes(14, 1.3 + 0.55 * len(matches))
    for lane, table in enumerate(matches.values()):
        for status, group in table.groupby("status"):
            ax.broken_barh(list(zip(group["start"], group["duration"])),
                           (lane - 0.28, 0.56), color=STATUS_COLORS[status], linewidth=0)
    _lanes(ax, list(matches))
    present = {s for table in matches.values() for s in table["status"]}
    return _finish(fig, ax, path, "Result for each reference segment",
                   [Patch(color=STATUS_COLORS[s], label=STATUS_NAMES[s])
                    for s in STATUSES if s in present])


def plot_match_types(matches, path):
    """Share of reference segments per status (report figure 4, as stacked bars)."""
    fig, ax = _new_axes(10, 1.3 + 0.6 * len(matches))
    present = {s for table in matches.values() for s in table["status"]}
    for lane, table in enumerate(matches.values()):
        left = 0.0
        for status in STATUSES:
            share = 100 * float((table["status"] == status).mean()) if len(table) else 0.0
            if share == 0:
                continue
            ax.barh(lane, share, left=left, height=0.56, color=STATUS_COLORS[status],
                    edgecolor="white", linewidth=1.5)
            if share >= 4:
                ax.text(left + share / 2, lane, f"{share:.1f}%", ha="center", va="center",
                        fontsize=9, color=INK)
            left += share
    ax.set_yticks(range(len(matches)), list(matches), color=INK)
    ax.set_ylim(len(matches) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of reference segments (%)", color=INK_MUTED)
    return _finish(fig, ax, path, "How the reference segments were matched",
                   [Patch(color=STATUS_COLORS[s], label=STATUS_NAMES[s])
                    for s in STATUSES if s in present])
