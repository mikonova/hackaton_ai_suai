"""Pixel-, audio- and synchronisation-level verification utilities."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import audio as audio_mod
from . import media


def measure_frame_rgb(rgb: np.ndarray) -> tuple[float, float]:
    """Measure wave width (px) and peak core brightness from one RGB frame.

    The wave region is y >= 70, which excludes the header text and the white
    synchronisation square (y = 20..44).  Background is dark navy; the 99.95th
    percentile of max(R,G,B) gives the line brightness, and pixels above 45%
    of the range between background and peak define the wave extent.
    """
    region = rgb[70:, :, :].astype(np.float32)
    mx = region.max(axis=2)
    bg = float(np.percentile(mx, 10.0))
    peak = float(np.percentile(mx, 99.95))
    thr = bg + 0.45 * (peak - bg)
    rows = np.where((mx > thr).any(axis=1))[0]
    if len(rows) == 0:
        return float("nan"), peak
    span = float(rows.max() - rows.min() + 1)
    return span, peak


def measure_video(path: Path, indices: list[int] | None = None):
    """Decode MP4 and measure requested (or all) frames."""
    widths, contrasts = [], []
    if indices is None:
        for frame in media.decode_frames(path):
            w, c = measure_frame_rgb(frame)
            widths.append(w)
            contrasts.append(c)
    else:
        wanted = set(indices)
        for i, frame in enumerate(media.decode_frames(path)):
            if i in wanted:
                w, c = measure_frame_rgb(frame)
                widths.append(w)
                contrasts.append(c)
            if len(widths) == len(wanted):
                break
    return np.asarray(widths), np.asarray(contrasts)


def detect_marker_frames(path: Path) -> list[int]:
    """Return frame indices whose marker box is white."""
    x1, y1, x2, y2 = 718, 20, 742, 44
    found = []
    for i, frame in enumerate(media.decode_frames(path)):
        box = frame[y1:y2 + 1, x1:x2 + 1, :].astype(np.float32)
        if float(box.mean()) > 200.0:
            found.append(i)
    return found


def _marker_template() -> np.ndarray:
    n_mark = int(round(audio_mod.MARKER_DURATION * audio_mod.SR))
    n = np.arange(n_mark, dtype=np.float64)
    win = np.sin(np.pi * n / (n_mark - 1)) ** 2
    local_t = n / audio_mod.SR
    return audio_mod.MARKER_AMPLITUDE * win * np.sin(
        2.0 * math.pi * audio_mod.MARKER_TONE * local_t
    )


def detect_marker_onsets(signal: np.ndarray, sr: int = audio_mod.SR,
                         search_s: float = 0.15) -> dict[float, float]:
    """Matched-filter detection of the 80 ms 1800 Hz marker onset.

    Returns {nominal_time: measured_onset_seconds}.  The template is the exact
    sin^2-windowed tone; the correlation peak is searched in +/-search_s.
    """
    template = _marker_template()
    n_mark = len(template)
    tpl_norm = float(np.sqrt(np.sum(template ** 2)))
    result = {}
    for t0 in audio_mod.MARKER_TIMES:
        c = int(round(t0 * sr))
        lo = max(0, c - int(search_s * sr))
        hi = min(len(signal) - n_mark, c + int(search_s * sr))
        seg = signal[lo:hi + n_mark]
        # normalized matched filter over valid positions
        corr = np.correlate(seg, template, mode="valid")
        # local energy normalization to suppress unrelated low-frequency sound
        cs = np.concatenate([[0.0], np.cumsum(seg ** 2)])
        energy = np.sqrt(np.maximum(cs[n_mark:] - cs[:-n_mark], 1e-18))
        score = corr / (energy * tpl_norm / np.sqrt(n_mark))
        # correlate amplitude with waveform -> use plain corr; normalization
        # optional.  Pick best of plain correlation (phase-locked) instead:
        k = int(np.argmax(corr))
        result[t0] = (lo + k) / sr
    return result


def audio_diagnostics(path: Path, sr: int = audio_mod.SR) -> dict:
    """Peak/clipping and marker statistics for a WAV or MP4 audio stream."""
    if str(path).lower().endswith(".wav"):
        sig, real_sr = audio_mod.read_wav_pcm16(path)
        assert real_sr == sr
        pcm = np.rint(sig * 32768.0)
        clipped = int(np.sum((pcm >= 32767) | (pcm <= -32768)))
        peak = float(np.max(np.abs(sig)))
    else:
        sig = media.decode_audio_pcm16(path, sr=sr)
        peak = float(np.max(np.abs(sig)))
        clipped = int(np.sum(np.abs(sig) >= 32767.0 / 32768.0))
    onsets = detect_marker_onsets(sig, sr=sr)
    errors = {t0: onsets[t0] - t0 for t0 in onsets}
    return {
        "samples": int(len(sig)),
        "duration_s": len(sig) / sr,
        "peak": peak,
        "peak_dbfs": 20.0 * math.log10(peak) if peak > 0 else float("-inf"),
        "clipped_samples": clipped,
        "marker_onsets_s": onsets,
        "marker_errors_s": errors,
        "max_abs_sync_error_s": max(abs(e) for e in errors.values()),
    }


def spectral_check_audio(wav_path: Path, chord: np.ndarray,
                         brightness: np.ndarray, sr: int = audio_mod.SR) -> dict:
    """Quantify that low-band and high-band content follow CSV parameters.

    The WAV is filtered into the low chord band and the bright-harmonic band;
    a 100 ms moving RMS is sampled at the 750 grid points and converted back
    to linear peak amplitudes using the known waveform factors.
    """
    from scipy.signal import butter, sosfiltfilt

    sig, real_sr = audio_mod.read_wav_pcm16(wav_path)
    assert real_sr == sr

    def moving_rms(lo_hz: float, hi_hz: float) -> np.ndarray:
        sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, sig)
        win = int(0.10 * sr)
        cs = np.concatenate([[0.0], np.cumsum(y * y)])
        idx = np.arange(750) * int(round(0.04 * sr))
        lo_i = np.clip(idx - win // 2, 0, len(y))
        hi_i = np.clip(idx + win // 2, 0, len(y))
        return np.sqrt(np.maximum(cs[hi_i] - cs[lo_i], 0.0) / (hi_i - lo_i))

    # Low chord: the three equal pad fundamentals (196, 247, 294 Hz, each
    # chord/3) plus the bass instrument's 2nd/3rd harmonics at 196/294 Hz.
    # Every low-band source is proportional to chord(t); the fixed conversion
    # factor (RMS -> chord) is calibrated on validation (2.262, includes
    # passband response and the bass harmonic body).  Drums stay below 140 Hz
    # and pad/harp overtones above 380 Hz, outside this band.
    low_est = moving_rms(150.0, 340.0) * 2.262
    # FM glass bell 1568 Hz: the FM carrier amplitude equals brightness(t)
    # (FM is normalized by J0(index)); its inharmonic sidebands start at
    # 784 Hz and 3136 Hz.  Band 1500-1640 Hz isolates the carrier, so
    # RMS = amplitude / sqrt(2) and amplitude = RMS * sqrt(2).
    high_est = moving_rms(1500.0, 1640.0) * math.sqrt(2.0)

    return {
        "r_audio_low_vs_chord": float(np.corrcoef(low_est, chord)[0, 1]),
        "r_audio_high_vs_brightness": float(np.corrcoef(high_est, brightness)[0, 1]),
        "low_amplitude_mae": float(np.mean(np.abs(low_est - chord))),
        "high_amplitude_mae": float(np.mean(np.abs(high_est - brightness))),
        "low_amplitude_bias": float(np.mean(low_est - chord)),
        "high_amplitude_bias": float(np.mean(high_est - brightness)),
    }
