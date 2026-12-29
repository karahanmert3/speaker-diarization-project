"""YAML configuration files. Section names are only for readability."""

from __future__ import annotations

import inspect
from pathlib import Path

import yaml

from .pipeline import diarize_audio

PIPELINE_PARAMETERS = {
    name: p.default for name, p in inspect.signature(diarize_audio).parameters.items()
    if p.kind is inspect.Parameter.KEYWORD_ONLY}


def _read_sections(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    flat = {}
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"{path}: '{section}' must be a section containing parameters")
        for name, value in values.items():
            if name not in PIPELINE_PARAMETERS:
                raise ValueError(f"{path}: unknown parameter '{name}' in section '{section}'")
            if name in flat:
                raise ValueError(f"{path}: parameter '{name}' is set twice")
            flat[name] = value
    return flat


def load_config(path):
    """Read pipeline parameters. Anything not set keeps its default."""
    return _read_sections(path)


def load_param_grid(path):
    """Read a grid-search file, where each parameter is a list of values to try."""
    grid = _read_sections(path)
    if not grid:
        raise ValueError(f"{path}: the grid is empty")
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{path}: '{name}' must be a non-empty list of values")
    return grid


def save_config(params, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"parameters": params}, sort_keys=False), encoding="utf-8")
    return path
