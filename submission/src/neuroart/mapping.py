"""Per-record monotone affine mapping of band power to art parameters.

Why per-record min/max affine normalisation?
  * Pearson r is invariant to a positive affine transform, so the full
    within-record dynamics (including outliers) are preserved and the
    correlation with the reference band power stays 1.0;
  * it adapts automatically to the very different absolute band powers
    of different recordings without ever using the test split for tuning;
  * every parameter stays inside a safe rendering/audio range, therefore
    no clipping/winsorising is needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ParameterRanges:
    # visual
    width_px: tuple[float, float] = (55.0, 330.0)
    contrast: tuple[float, float] = (70.0, 235.0)
    # audio, linear peak amplitudes (softer mix)
    chord: tuple[float, float] = (0.045, 0.21)
    brightness: tuple[float, float] = (0.006, 0.065)


RANGES = ParameterRanges()


def affine_unit(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Normalise values to [0,1] by min/max; guard against degenerate input."""
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    if span <= 0.0 or not np.isfinite(span):
        return np.full_like(values, 0.5, dtype=np.float64), vmin, 1.0
    return (values - vmin) / span, vmin, span


def fit_record_params(alpha: np.ndarray, beta: np.ndarray,
                      ranges: ParameterRanges = RANGES) -> dict:
    """Fit record-specific affine maps (no labels, no test leakage)."""
    a01, a_min, a_span = affine_unit(alpha)
    b01, b_min, b_span = affine_unit(beta)

    def scale(u: np.ndarray, pair: tuple[float, float]) -> np.ndarray:
        lo, hi = pair
        return lo + (hi - lo) * u

    width = scale(a01, ranges.width_px)
    contrast = scale(b01, ranges.contrast)
    chord = scale(a01, ranges.chord)
    brightness = scale(b01, ranges.brightness)

    return {
        "record": {
            "alpha_min": a_min,
            "alpha_span": a_span,
            "beta_min": b_min,
            "beta_span": b_span,
        },
        "ranges": asdict(ranges),
        "columns": {
            "width": width,
            "contrast": contrast,
            "chord": chord,
            "brightness": brightness,
        },
    }


def save_model(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {
        "description": "Per-record affine min/max mapping from band power to art parameters",
        "ranges": model["ranges"],
        "fit_record": model["record"],
        "note": (
            "Mapping coefficients for each record are the min/span of the "
            "reference band-power series; they are stored per record in "
            "models/record_params.json during the final build."
        ),
    }
    path.write_text(json.dumps(serialisable, ensure_ascii=False, indent=2), encoding="utf-8")
