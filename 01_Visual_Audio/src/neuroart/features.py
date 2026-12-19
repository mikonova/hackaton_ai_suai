"""Reference-style EEG band-power features used by both art tasks.

The implementation follows README.md:
  * Hann window, 250 samples (2 s at 125 Hz);
  * hop 5 samples (0.04 s);
  * one-sided PSD summed over the band and multiplied by 0.5;
  * mean over the 10 channels;
  * interpolation from window centres to 0, 0.04, ..., 29.96 s with
    constant continuation at the edges (numpy.interp semantics).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import get_window

FS = 125
NPERSEG = 250
HOP = 5
GRID_DT = 0.04
N_GRID = 750
ALPHA_BAND = (8.0, 13.0)   # [8, 13)
BETA_BAND = (13.0, 30.0)   # [13, 30]


def reference_grid() -> np.ndarray:
    """Time grid 0 ... 29.96 s (750 points, 25 Hz)."""
    return np.arange(N_GRID, dtype=np.float64) * GRID_DT


def _mask(freqs: np.ndarray, low: float, high: float, high_inclusive: bool) -> np.ndarray:
    if high_inclusive:
        return (freqs >= low) & (freqs <= high)
    return (freqs >= low) & (freqs < high)


def band_series(x: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha, beta) power series on the 750-point reference grid.

    Parameters
    ----------
    x : ndarray, shape (channels, samples)
        µV signal as stored in data/*.npz (10 channels, 3750 samples).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be channels x samples")
    n = x.shape[1]
    starts = np.arange(0, n - NPERSEG + 1, HOP)
    win = get_window("hann", NPERSEG, fftbins=True)

    # sliding windows: channels x windows x NPERSEG
    frames = np.lib.stride_tricks.sliding_window_view(x, NPERSEG, axis=1)[:, ::HOP, :]
    spec = np.fft.rfft(frames * win, axis=-1)
    power = np.abs(spec) ** 2

    freqs = np.fft.rfftfreq(NPERSEG, d=1.0 / fs)
    ia = _mask(freqs, *ALPHA_BAND, high_inclusive=False)
    ib = _mask(freqs, *BETA_BAND, high_inclusive=True)

    # Constant scale factors cancel in Pearson r, but keep the README's
    # "PSD * 0.5 summed over band, averaged over channels" literally.
    psd_scale = 2.0 / (fs * np.sum(win ** 2))  # one-sided PSD
    alpha_w = 0.5 * psd_scale * power[:, :, ia].sum(axis=-1).mean(axis=0)
    beta_w = 0.5 * psd_scale * power[:, :, ib].sum(axis=-1).mean(axis=0)

    # Window centres in seconds (true centre of samples 0..249 is 124.5).
    centres = (starts + (NPERSEG - 1) / 2.0) / fs
    t = reference_grid()
    alpha = np.interp(t, centres, alpha_w)  # constant edge continuation
    beta = np.interp(t, centres, beta_w)
    return alpha, beta


def robust_outlier_info(values: np.ndarray) -> dict[str, float]:
    """Small descriptive summary used in the report."""
    med = float(np.median(values))
    return {
        "min": float(np.min(values)),
        "median": med,
        "max": float(np.max(values)),
        "max_over_median": float(np.max(values) / med) if med else float("nan"),
    }
