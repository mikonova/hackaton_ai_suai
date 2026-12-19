"""Multi-instrument sound synthesis for task 1.2.

The 30 s track is an ensemble of four timbres, all driven by the two CSV
parameters (linear peak amplitudes):

  * chord      -- linear peak amplitude of the low chord fundamentals:
                  G3 196 Hz + B3 247 Hz + D4 294 Hz, each partial chord/3.
                  The strings pad, plucked harp and soft bass drone all scale
                  with chord(t), so the low component follows the parameter.
  * brightness -- linear peak amplitude of the bright glass-chime carrier
                  at G6 1568 Hz.  The chime adds soft inharmonic upper
                  partials (3136, 4328, 8467 Hz) at fixed ratios, so the
                  timbre is bell/glass-like rather than a bare sine.

Instruments:
  * warm strings pad  -- sustained triad fundamentals plus quiet, slowly
                         detuned overtones (2nd..5th harmonics) with shimmer;
                         the fundamentals alone define chord(t).
  * plucked harp      -- rhythmic arpeggio in the upper chord register
                         (B4 494, D5 588, B5 988, D6 1176 Hz) with additive
                         plucked-string decay, scaled by chord(t).
  * soft bass drone   -- G2 98 Hz under the chord, scaled by chord(t).
  * glass chime       -- brightness-controlled bell: 1568 Hz carrier plus
                         inharmonic, slowly shimmering high partials.

All partial frequencies are integer hertz (integer cycles in 30 s), so the
instrument layers are periodic on the clip boundary and start/end without a
click.  Synchronisation markers are unchanged: an 1800 Hz tone, 80 ms long,
sin^2 window, amplitude 0.23, starting exactly at 4.0, 15.0 and 26.0 s.
"""
from __future__ import annotations

import math
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 24000
DURATION = 30.0
N_SAMPLES = int(round(SR * DURATION))  # 720000
GRID_DT = 0.04

CHORD_NOTES = (196.0, 247.0, 294.0)     # integer number of cycles in 30 s
BRIGHT_TONE = 1568.0                    # 8 * 196, integer cycles in 30 s
CHIME_RATIOS = (3136.0, 4328.0, 8467.0)  # inharmonic bell upper partials
CHIME_AMPS = (0.26, 0.11, 0.05)          # relative to brightness
CHIME_SHIMMER = ((0.4, 0.7), (0.3, 1.9), (0.5, 2.6))  # (rate Hz, phase)

# Warm strings pad: relative amplitudes of harmonics 2..5 of every root.
PAD_OVERTONES = ((2, 0.26), (3, 0.12), (4, 0.065), (5, 0.032))
PAD_SHIMMER_RATE = 0.1

# Soft bass drone.
BASS_FREQ = 98.0                        # G2, integer cycles in 30 s
BASS_GAIN = 0.12

# Plucked harp arpeggio (chord tones, well above the measured low band).
HARP_PATTERN = (588.0, 988.0, 1176.0, 988.0, 494.0, 988.0, 1176.0, 988.0)
HARP_ACCENTS = (1.0, 0.78, 0.90, 0.74, 0.94, 0.78, 0.88, 0.72)
HARP_STEP = 0.32                        # seconds between plucks
HARP_TAIL_GUARD = 1.0                   # keep the final pluck inside the clip
HARP_GAIN = 0.72                        # relative to chord(t)
HARP_PARTIALS = 7
HARP_DECAY = 0.24
HARP_INHARMONICITY = 0.00025

MARKER_TONE = 1800.0
MARKER_TIMES = (4.0, 15.0, 26.0)
MARKER_DURATION = 0.080
MARKER_AMPLITUDE = 0.23

T_SAMPLES = np.arange(N_SAMPLES, dtype=np.float64) / SR


def _linear_envelope(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate 25 Hz parameter series to 24 kHz with edge hold."""
    grid = np.arange(len(values), dtype=np.float64) * GRID_DT
    return np.interp(T_SAMPLES, grid, values, left=values[0], right=values[-1])


def marker_signal() -> np.ndarray:
    """Return the sum of the three 80 ms 1800 Hz sync tones."""
    n_mark = int(round(MARKER_DURATION * SR))  # 1920 samples
    n = np.arange(n_mark, dtype=np.float64)
    window = np.sin(np.pi * n / (n_mark - 1)) ** 2
    local_t = n / SR
    tone = MARKER_AMPLITUDE * window * np.sin(2.0 * math.pi * MARKER_TONE * local_t)
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for t0 in MARKER_TIMES:
        start = int(round(t0 * SR))
        out[start:start + n_mark] += tone
    return out


def _pad_layer(chord_env: np.ndarray) -> np.ndarray:
    """Warm string pad: pure triad fundamentals + soft detuned overtones."""
    pad = np.zeros(N_SAMPLES, dtype=np.float64)
    for f in CHORD_NOTES:
        # The three fundamentals carry the declared chord amplitude.
        pad += np.sin(2.0 * math.pi * f * T_SAMPLES) / 3.0
        for k, amp in PAD_OVERTONES:
            fk = f * k
            shimmer = 1.0 + 0.18 * np.sin(
                2.0 * math.pi * PAD_SHIMMER_RATE * T_SAMPLES + 0.37 * k
            )
            # +-0.2 Hz detune = integer 6 extra cycles over 30 s (seamless).
            tone = (0.70 * np.sin(2.0 * math.pi * fk * T_SAMPLES)
                    + 0.15 * np.sin(2.0 * math.pi * (fk + 0.2) * T_SAMPLES)
                    + 0.15 * np.sin(2.0 * math.pi * (fk - 0.2) * T_SAMPLES))
            pad += amp * shimmer * tone
    return pad * chord_env


@lru_cache(maxsize=None)
def _pluck_waveform(freq: float) -> np.ndarray:
    """One additive plucked-string note, peak-normalised to 1."""
    n = int(round(1.3 * SR))
    tp = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in range(1, HARP_PARTIALS + 1):
        fm = freq * m * math.sqrt(1.0 + HARP_INHARMONICITY * m * m)
        amp = 1.0 / (m ** 1.35)
        tau = HARP_DECAY / (1.0 + 0.55 * (m - 1))
        sig += amp * np.exp(-tp / tau) * np.sin(2.0 * math.pi * fm * tp)
    # 4 ms sin^2 attack removes onset clicks.
    attack = np.sin(0.5 * math.pi * np.clip(tp / 0.004, 0.0, 1.0)) ** 2
    sig *= attack
    sig /= float(np.max(np.abs(sig)))
    return sig


def _harp_layer(chord_env: np.ndarray) -> np.ndarray:
    """Rhythmic arpeggio of plucked notes, scaled by chord(t)."""
    layer = np.zeros(N_SAMPLES, dtype=np.float64)
    n_notes = int((DURATION - HARP_TAIL_GUARD) / HARP_STEP) + 1
    for k in range(n_notes):
        start = int(round(k * HARP_STEP * SR))
        if start >= N_SAMPLES:
            break
        note = HARP_PATTERN[k % len(HARP_PATTERN)]
        pluck = _pluck_waveform(note) * HARP_ACCENTS[k % len(HARP_ACCENTS)]
        n = min(len(pluck), N_SAMPLES - start)
        layer[start:start + n] += pluck[:n]
    # Smoothly close the last pluck tail before the clip boundary.
    n_fade = int(0.06 * SR)
    layer[-n_fade:] *= np.linspace(1.0, 0.0, n_fade)
    return layer * chord_env * HARP_GAIN


def _bass_layer(chord_env: np.ndarray) -> np.ndarray:
    """Soft low G2 drone under the chord."""
    wave_ = (0.85 + 0.15 * np.sin(2.0 * math.pi * 0.1 * T_SAMPLES)
             ) * np.sin(2.0 * math.pi * BASS_FREQ * T_SAMPLES)
    return wave_ * chord_env * BASS_GAIN


def _chime_layer(bright_env: np.ndarray) -> np.ndarray:
    """Glass/bell chime: pure 1568 Hz carrier + shimmering inharmonic partials."""
    chime = np.sin(2.0 * math.pi * BRIGHT_TONE * T_SAMPLES)
    for freq, amp, (rate, phase) in zip(CHIME_RATIOS, CHIME_AMPS, CHIME_SHIMMER):
        shimmer = 1.0 + 0.24 * np.sin(2.0 * math.pi * rate * T_SAMPLES + phase)
        chime += amp * shimmer * np.sin(2.0 * math.pi * freq * T_SAMPLES)
    return chime * bright_env


def synthesize(chord: np.ndarray, brightness: np.ndarray) -> np.ndarray:
    """Return float64 audio in [-1, 1] for the 750-point parameter series."""
    chord = np.asarray(chord, dtype=np.float64)
    brightness = np.asarray(brightness, dtype=np.float64)
    if len(chord) != 750 or len(brightness) != 750:
        raise ValueError("expected 750 parameter points")

    c_env = _linear_envelope(chord)
    b_env = _linear_envelope(brightness)

    signal = (_pad_layer(c_env) + _harp_layer(c_env) + _bass_layer(c_env)
              + _chime_layer(b_env) + marker_signal())
    return signal


def write_wav(signal: np.ndarray, path: Path) -> dict:
    """Write mono 24 kHz PCM16 WAV and return clipping/peak diagnostics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(signal)))
    if peak >= 0.999:
        raise ValueError(f"signal would clip: peak={peak:.4f}")
    pcm = np.rint(signal * 32767.0).astype("<i2")
    clipped = int(np.sum((pcm >= 32767) | (pcm <= -32768)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return {
        "samples": int(len(pcm)),
        "sample_rate": SR,
        "channels": 1,
        "sample_width_bytes": 2,
        "duration_s": len(pcm) / SR,
        "float_peak": peak,
        "float_peak_dbfs": 20.0 * math.log10(peak) if peak > 0 else float("-inf"),
        "pcm_clipped_samples": clipped,
        "pcm_peak_abs": int(np.max(np.abs(pcm.astype(np.int32)))),
    }


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError("expected PCM16")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr
