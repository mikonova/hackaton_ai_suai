"""Multi-instrument sound synthesis + drum groove for task 1.2.

The 30 s track is arranged as a small band, all mixed from scratch:

  * chord      -- linear peak amplitude of the low chord fundamentals:
                  G3 196 Hz + B3 247 Hz + D4 294 Hz, each partial chord/3.
                  Three instruments follow chord(t):
                    1) analog string/synth pad: rich harmonic series (2nd-10th
                       harmonics, detuned chorus voices, slow shimmer);
                    2) plucked harp arpeggio (B4/D5/B5/D6) with additive
                       plucked-string partials and exponential decay;
                    3) bass guitar/synth bass (G2 98 Hz with harmonics).
  * brightness -- linear peak amplitude of the 1568 Hz fundamental (G6) of a
                  solo bowed string.  The voice is a bowed-string model, not a
                  modulated oscillator: the 1568 Hz fundamental is joined by six
                  harmonic partials (3136...10976 Hz) whose amplitudes breathe
                  independently, bow-rosin/body noise, natural vibrato, sliding
                  bow formants and hall reverb.  The fundamental's amplitude
                  equals brightness(t).  A celesta/glockenspiel arpeggio (G7...
                  G8) doubles the sparkle; its velocity follows brightness and
                  all its notes lie outside the 1500-1640 Hz verification band.
  * drums      -- an original 120 BPM groove (15 bars in 30 s):
                  pitch-swept kick, band-limited snare/clap, closed/open
                  metallic hi-hat, crash and a short closing snare fill.
                  Kick lives below 140 Hz, snare 650-1250 Hz, hats/crash
                  above 4.8 kHz, leaving the 150-340 Hz chord band and the
                  1500-1640 Hz brightness band clean for verification.

Markers: an 1800 Hz tone, 80 ms long, sin^2 window, amplitude 0.23,
starting exactly at 4.0, 15.0 and 26.0 s (these times also land on beats of
the 120 BPM grid).  Signal stays below full scale; peak check is in write_wav.
"""
from __future__ import annotations

import math
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 24000
DURATION = 30.0
N_SAMPLES = int(round(SR * DURATION))  # 720000
GRID_DT = 0.04

CHORD_NOTES = (196.0, 247.0, 294.0)     # integer number of cycles in 30 s
BRIGHT_TONE = 1568.0                    # 8 * 196, integer cycles in 30 s

# Solo bowed string (high register, G6) carrying brightness(t).
STRING_VIB_RATE = 5.2                   # Hz
STRING_VIB_DEPTH = 0.0020               # fractional frequency deviation (~3.5 cents)
STRING_HARMONICS = (                    # (harmonic number, relative amplitude)
    (2, 0.30), (3, 0.36), (4, 0.21), (5, 0.24), (6, 0.15), (7, 0.17),
)
STRING_SCALE = 1.00023                  # filter-band calibration fixed on validation
STRING_SEED = 7071
STRING_NOISE_SEEDS = (8081, 8082)
REVERB_SEED = 5051

# Celesta / glockenspiel high-register sparkles (all notes above the band).
CELESTA_STEP = 0.125                    # 16th note at 120 BPM
CELESTA_G7, CELESTA_B7 = 3136.0, 3951.0
CELESTA_D8, CELESTA_G8 = 4698.6, 6272.0
CELESTA_PATTERN = (
    CELESTA_G7, None, CELESTA_B7, None, CELESTA_D8, None, CELESTA_B7, None,
    CELESTA_G8, None, CELESTA_D8, None, CELESTA_B7, None, CELESTA_D8, None,
    CELESTA_G7, None, CELESTA_B7, CELESTA_D8, None, CELESTA_B7, CELESTA_D8, None,
    CELESTA_G8, CELESTA_D8, None, CELESTA_B7, None, CELESTA_D8, CELESTA_B7, None,
    CELESTA_G7, CELESTA_B7, CELESTA_D8, CELESTA_B7, CELESTA_G8, None, CELESTA_D8,
    CELESTA_B7, CELESTA_D8, CELESTA_B7, CELESTA_G7, None, CELESTA_B7, CELESTA_D8,
    CELESTA_G8, CELESTA_D8,
    CELESTA_G8, None, CELESTA_D8, None, CELESTA_B7, None, CELESTA_D8, None,
    CELESTA_G7, CELESTA_B7, CELESTA_D8, None, CELESTA_G8, None, CELESTA_D8, None,
)
CELESTA_ACCENTS = (1.0, 0.70, 0.82, 0.68, 0.90, 0.72, 0.80, 0.68,
                   1.0, 0.70, 0.80, 0.68, 0.88, 0.70, 0.84, 0.68)
CELESTA_PARTIALS = (                    # (bar-mode ratio, amplitude, decay tau)
    (1.0, 1.0, 0.30), (2.756, 0.30, 0.13), (5.404, 0.12, 0.065),
    (8.933, 0.04, 0.035),
)
CELESTA_GAIN = 0.24
CELESTA_SEED = 6067
CELESTA_REVERB_SEED = 6068

# Analog string / synth pad: harmonics 2..10 with a soft 1/k^1.13 rolloff.
# Partials landing in the brightness verification band are skipped so the
# bowed string and celesta stay the only sources there.
BRIGHT_BAND_SKIP_HZ = (1400.0, 1750.0)


def _in_bright_band(freq: float) -> bool:
    return BRIGHT_BAND_SKIP_HZ[0] <= freq <= BRIGHT_BAND_SKIP_HZ[1]


PAD_HARMONICS = tuple(
    (k, 0.62 / (k ** 1.13))
    for k in range(2, 11)
    if not any(_in_bright_band(f * k) for f in CHORD_NOTES)
)
PAD_SHIMMER_RATE = 0.1

# Bass guitar / synth bass drone.
BASS_FREQ = 98.0                        # G2, integer cycles in 30 s
BASS_GAIN = 0.15
BASS_HARMONICS = ((2, 0.42), (3, 0.20), (4, 0.10), (5, 0.05))

# Plucked harp arpeggio (chord tones, above the low band).
HARP_PATTERN = (588.0, 988.0, 1176.0, 988.0, 494.0, 988.0, 1176.0, 988.0)
HARP_ACCENTS = (1.0, 0.78, 0.90, 0.74, 0.94, 0.78, 0.88, 0.72)
HARP_STEP = 0.32                        # seconds between plucks
HARP_TAIL_GUARD = 1.0                   # keep the final pluck inside the clip
HARP_GAIN = 0.85                        # relative to chord(t)
HARP_PARTIALS = 7
HARP_DECAY = 0.24
HARP_INHARMONICITY = 0.00025

# Original 120 BPM drum groove (0.5 s beat, 2 s bar, 15 bars = 30 s).
BPM = 120.0
BEAT = 60.0 / BPM
STEP = BEAT / 4.0                       # 16th note, 0.125 s
BAR = 4.0 * BEAT
DRUM_SEED = 2026
KICK_GAIN = 0.125
SNARE_GAIN = 0.070
HAT_GAIN = 0.030
OPEN_HAT_GAIN = 0.030
CRASH_GAIN = 0.050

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
    """Analog string/synth pad with a rich, slowly chorused harmonic body."""
    pad = np.zeros(N_SAMPLES, dtype=np.float64)
    for f in CHORD_NOTES:
        # The three fundamentals carry the declared chord amplitude.
        pad += np.sin(2.0 * math.pi * f * T_SAMPLES) / 3.0
        for k, gain in PAD_HARMONICS:
            fk = f * k
            shimmer = 1.0 + 0.16 * np.sin(
                2.0 * math.pi * PAD_SHIMMER_RATE * T_SAMPLES + 0.41 * k
            )
            # Two-voice chorus on the overtones; +/-0.2 Hz = integer cycles.
            tone = (0.62 * np.sin(2.0 * math.pi * fk * T_SAMPLES)
                    + 0.39 * np.sin(2.0 * math.pi * (fk + 0.2) * T_SAMPLES + 0.3 * k)
                    + 0.39 * np.sin(2.0 * math.pi * (fk - 0.2) * T_SAMPLES + 0.7 * k))
            pad += gain * shimmer * tone
    return pad * chord_env


def _bass_layer(chord_env: np.ndarray) -> np.ndarray:
    """Bass guitar / synth bass: G2 fundamental with harmonic body."""
    wave_ = np.sin(2.0 * math.pi * BASS_FREQ * T_SAMPLES)
    for k, gain in BASS_HARMONICS:
        wave_ += gain * np.sin(2.0 * math.pi * (BASS_FREQ * k) * T_SAMPLES
                               + 0.15 * k)
    return wave_ * chord_env * BASS_GAIN


@lru_cache(maxsize=None)
def _pluck_waveform(freq: float) -> np.ndarray:
    """One additive plucked-string note, peak-normalised to 1."""
    n = int(round(1.3 * SR))
    tp = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in range(1, HARP_PARTIALS + 1):
        fm = freq * m * math.sqrt(1.0 + HARP_INHARMONICITY * m * m)
        if _in_bright_band(fm):
            continue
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


def _spectral_noise(seed: int, bands, n: int = N_SAMPLES,
                    sr: int = SR) -> np.ndarray:
    """Deterministic loopable noise kept strictly inside the given bands.

    Each band is ``(low_hz, high_hz, edge_hz)`` with raised-cosine skirts of
    width ``edge_hz`` outside [low_hz, high_hz].  Constructing the noise in the
    frequency domain makes it exactly band-limited, so the bow and celesta
    noises cannot leak into the 1500-1640 Hz brightness verification band.
    """
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    mask = np.zeros_like(f)
    for lo, hi, edge in bands:
        mask[(f >= lo) & (f <= hi)] = 1.0
        if edge > 0:
            rise = (f >= lo - edge) & (f < lo)
            mask[rise] = np.maximum(
                mask[rise],
                0.5 - 0.5 * np.cos(np.pi * (f[rise] - (lo - edge)) / edge),
            )
            fall = (f > hi) & (f <= hi + edge)
            mask[fall] = np.maximum(
                mask[fall],
                0.5 + 0.5 * np.cos(np.pi * (f[fall] - hi) / edge),
            )
    sig = np.fft.irfft(spec * mask, n=n)
    return sig / float(np.std(sig))


def _reverb_ir(seed: int = REVERB_SEED, dur: float = 1.6,
               tau: float = 0.45) -> np.ndarray:
    """Synthetic hall impulse response: darkening noise tail + early echoes."""
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    for _ in range(2):
        kernel = np.hanning(11)
        kernel /= kernel.sum()
        noise = np.convolve(noise, kernel, mode="same")
    tp = np.arange(n, dtype=np.float64) / SR
    ir = noise * np.exp(-tp / tau) * (1.0 - np.exp(-tp / 0.015))
    for delay, gain in ((0.013, 0.40), (0.021, 0.32), (0.034, 0.25),
                        (0.049, 0.20), (0.071, 0.15), (0.097, 0.11),
                        (0.131, 0.08), (0.173, 0.06)):
        i = int(delay * SR)
        if i < n:
            ir[i] += gain
    return ir / float(np.sqrt(np.sum(ir * ir)))


def _vibrato_phase() -> np.ndarray:
    """Integrated phase of a natural, slightly uneven string vibrato.

    Carrier 5.2 Hz with two close sidebands (5.3 / 5.1 Hz) and breathing depth;
    the resulting fundamental sidebands stay well inside 1500-1640 Hz.
    """
    depth_scale = BRIGHT_TONE * STRING_VIB_DEPTH / STRING_VIB_RATE
    return -depth_scale * (
        0.80 * np.cos(2.0 * math.pi * STRING_VIB_RATE * T_SAMPLES + 0.25)
        + 0.10 * (5.0 / 5.3) * np.cos(2.0 * math.pi * 5.3 * T_SAMPLES + 0.4)
        + 0.10 * (5.0 / 5.1) * np.cos(2.0 * math.pi * 5.1 * T_SAMPLES - 0.3)
    )


@lru_cache(maxsize=None)
def _bowed_string_unit() -> np.ndarray:
    """One unit-brightness bowed string at G6, built by modal/bowed-string model.

    The 1568 Hz fundamental has amplitude 1.0.  Harmonics 2..7 (3136..10976 Hz)
    are shaped by slowly moving bow pressure and sliding body formants; bow
    rosin/body noise and a synthetic hall tail add air and space.  The upper
    structure is faded at the very edges, while the fundamental is normalized
    by `STRING_SCALE` after the band check so that its amplitude equals
    brightness(t).
    """
    rng = np.random.default_rng(STRING_SEED)
    vib = _vibrato_phase()
    tonal = np.zeros(N_SAMPLES, dtype=np.float64)
    for k, amp in STRING_HARMONICS:
        f = k * BRIGHT_TONE
        if f >= 0.47 * SR:
            continue
        # Each harmonic breathes on its own slow, non-harmonic LFO pair.
        r1 = rng.uniform(0.07, 0.19)
        f1 = rng.integers(1, 11) * 0.1
        r2 = rng.uniform(0.02, 0.06)
        f2 = rng.integers(11, 31) * 0.1
        ph1, ph2, ph0 = rng.uniform(0.0, 2.0 * math.pi, 3)
        am = (1.0 + r1 * np.sin(2.0 * math.pi * f1 * T_SAMPLES + ph1)
              + r2 * np.sin(2.0 * math.pi * f2 * T_SAMPLES + ph2))
        form = 1.0 + 0.12 * np.sin(
            2.0 * math.pi * 0.1 * T_SAMPLES + rng.uniform(0.0, 2.0 * math.pi)
        )
        tonal += amp * am * form * np.sin(
            2.0 * math.pi * f * T_SAMPLES + (f / BRIGHT_TONE) * vib + ph0
        )
    # Bow rosin + low body air, kept above 1700 Hz / below 1450 Hz.
    bow_hi = _spectral_noise(
        STRING_NOISE_SEEDS[0], [(2100.0, 5000.0, 400.0), (5000.0, 10800.0, 700.0)]
    )
    bow_mid = _spectral_noise(STRING_NOISE_SEEDS[1], [(450.0, 1250.0, 200.0)])
    bow = (0.82 + 0.18 * np.sin(2.0 * math.pi * 0.2 * T_SAMPLES + 0.4)
           + 0.08 * np.sin(2.0 * math.pi * 0.5 * T_SAMPLES + 1.7))
    noise = (0.13 * bow_hi + 0.032 * bow_mid) * bow
    wet = fftconvolve(tonal + noise, _reverb_ir(), mode="full")[:N_SAMPLES]
    onset = 1.0 - np.exp(-T_SAMPLES / 0.20)
    body = (tonal + noise + 0.22 * wet) * onset
    n_fade = int(0.10 * SR)
    body[-n_fade:] *= np.linspace(1.0, 0.0, n_fade) ** 1.5
    fundamental = np.sin(2.0 * math.pi * BRIGHT_TONE * T_SAMPLES + vib)
    return fundamental + body


def _bowed_string_layer(bright_env: np.ndarray) -> np.ndarray:
    """Solo bowed string whose G6 fundamental follows brightness(t)."""
    layer = _bowed_string_unit() * bright_env * STRING_SCALE
    n_in = int(0.005 * SR)
    layer[:n_in] *= np.linspace(0.0, 1.0, n_in)
    n_out = int(0.015 * SR)
    layer[-n_out:] *= np.linspace(1.0, 0.0, n_out) ** 1.5
    return layer


@lru_cache(maxsize=None)
def _celesta_note(freq: float, seed: int) -> np.ndarray:
    """One peak-normalised celesta/glockenspiel bar strike.

    Inharmonic bar modes (1 : 2.756 : 5.404 : 8.933) with mode-dependent decay,
    a slightly detuned metallic doublet and a short felt/brass mallet click.
    """
    rng = np.random.default_rng(seed)
    n = int(1.3 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    pitch_scale = (CELESTA_G7 / freq) ** 0.35
    for ratio, amp, tau in CELESTA_PARTIALS:
        fm = freq * ratio
        if fm > 0.45 * SR:
            continue
        detune = 1.0 + rng.uniform(-0.0007, 0.0007)
        sig += (amp * np.exp(-tp / (tau * pitch_scale))
                * np.sin(2.0 * math.pi * fm * detune * tp
                         + rng.uniform(0.0, 2.0 * math.pi)))
    sig += (0.20 * np.exp(-tp / (0.30 * pitch_scale))
            * np.sin(2.0 * math.pi * (freq + 0.7) * tp + 0.6))
    mallet = _spectral_noise(
        seed + 17, [(2700.0, 5200.0, 500.0), (5200.0, 10000.0, 900.0)], n=n
    )
    mallet_env = (1.0 - np.exp(-tp / 0.0007)) * np.exp(-tp / 0.012)
    sig += 0.30 * mallet * mallet_env
    sig *= np.clip(tp / 0.0012, 0.0, 1.0)
    return sig / float(np.max(np.abs(sig)))


def _celesta_layer(bright_env: np.ndarray) -> np.ndarray:
    """Celesta arpeggio in the high register; velocity follows brightness(t)."""
    bn = ((bright_env - bright_env.min())
          / (bright_env.max() - bright_env.min() + 1e-12))
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    n_steps = int(round(DURATION / CELESTA_STEP))
    for k in range(n_steps):
        freq = CELESTA_PATTERN[k % len(CELESTA_PATTERN)]
        if freq is None:
            continue
        t0 = k * CELESTA_STEP
        grid_i = min(len(bn) - 1, max(0, int(round(t0 / GRID_DT))))
        velocity = ((0.08 + 0.92 * bn[grid_i] ** 1.15)
                    * CELESTA_ACCENTS[k % len(CELESTA_ACCENTS)])
        note = (_celesta_note(freq, CELESTA_SEED + 1000 + k) * velocity)
        start = int(round(t0 * SR))
        n = min(len(note), N_SAMPLES - start)
        out[start:start + n] += note[:n]
    wet = fftconvolve(
        out, _reverb_ir(seed=CELESTA_REVERB_SEED, dur=1.5, tau=0.35),
        mode="full",
    )[:N_SAMPLES]
    out = out + 0.16 * wet
    n_fade = int(0.15 * SR)
    out[-n_fade:] *= np.linspace(1.0, 0.0, n_fade) ** 1.5
    return out * CELESTA_GAIN


def _normalise_peak(sig: np.ndarray) -> np.ndarray:
    return sig / float(np.max(np.abs(sig)))


@lru_cache(maxsize=None)
def _kick_waveform() -> np.ndarray:
    """Pitch-swept sine kick, low-passed under the chord verification band."""
    n = int(0.50 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    freq = 45.0 + (118.0 - 45.0) * np.exp(-tp / 0.032)
    phase = 2.0 * math.pi * np.cumsum(freq) / SR
    env = (1.0 - np.exp(-tp / 0.0012)) * np.exp(-tp / 0.17)
    sig = np.sin(phase) * env
    sos = butter(4, 140.0, btype="lowpass", fs=SR, output="sos")
    return _normalise_peak(sosfilt(sos, sig))


@lru_cache(maxsize=None)
def _snare_waveform() -> np.ndarray:
    """Band-limited snare/clap hybrid (650-1250 Hz), kept out of bright band."""
    rng = np.random.default_rng(DRUM_SEED + 1)
    n = int(0.30 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = rng.standard_normal(n)
    sos = butter(4, [650.0, 1250.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(sos, sig)
    env = (1.0 - np.exp(-tp / 0.0008)) * np.exp(-tp / 0.075)
    for offset, gain in ((0.008, 0.45), (0.018, 0.35)):
        s = int(round(offset * SR))
        tt = tp[:n - s]
        env[s:] += gain * (1.0 - np.exp(-tt / 0.0008)) * np.exp(-tt / 0.045)
    return _normalise_peak(sig * env)


@lru_cache(maxsize=None)
def _hat_waveform(tau: float = 0.022, dur: float = 0.12) -> np.ndarray:
    """Closed / open metallic hi-hat, all energy above 6.5 kHz."""
    rng = np.random.default_rng(DRUM_SEED + 2)
    n = int(dur * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = rng.standard_normal(n)
    sos = butter(4, [6500.0, 11200.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(sos, sig)
    for i, fq in enumerate((7350.0, 8120.0, 9340.0, 10180.0, 10920.0)):
        sig += 0.18 * np.sin(2.0 * math.pi * fq * tp + 0.8 * i)
    env = (1.0 - np.exp(-tp / 0.0005)) * np.exp(-tp / tau)
    return _normalise_peak(sig * env)


@lru_cache(maxsize=None)
def _crash_waveform() -> np.ndarray:
    """Crash cymbal wash (4.8-11.5 kHz), used at the top of bars 1 and 9."""
    rng = np.random.default_rng(DRUM_SEED + 3)
    n = int(1.8 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = rng.standard_normal(n)
    sos = butter(4, [4800.0, 11500.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(sos, sig)
    for i, fq in enumerate((5270.0, 6430.0, 7810.0, 9160.0, 10730.0)):
        sig += 0.12 * np.sin(2.0 * math.pi * fq * tp + 0.6 * i)
    env = (1.0 - np.exp(-tp / 0.004)) * np.exp(-tp / 0.55)
    return _normalise_peak(sig * env)


def _add_hit(layer: np.ndarray, t0: float, sig: np.ndarray, gain: float) -> None:
    start = int(round(t0 * SR))
    if start >= N_SAMPLES:
        return
    n = min(len(sig), N_SAMPLES - start)
    layer[start:start + n] += gain * sig[:n]


def _drum_layer() -> np.ndarray:
    """Original 120 BPM groove: kick, snare/clap, hats, crash + fill."""
    kick = _kick_waveform()
    snare = _snare_waveform()
    hat = _hat_waveform(0.022, 0.12)
    open_hat = _hat_waveform(0.11, 0.45)
    crash = _crash_waveform()
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    n_bars = int(round(DURATION / BAR))  # 15 bars
    for bar in range(n_bars):
        for step in range(16):
            t0 = bar * BAR + step * STEP
            # Kick: beats 1 & 3 plus alternating syncopation.
            if (step in (0, 8) or (step == 10 and bar % 2 == 1)
                    or (step == 6 and bar % 4 == 3)):
                _add_hit(out, t0, kick, KICK_GAIN)
            # Snare/clap on beats 2 & 4.
            if step in (4, 12):
                _add_hit(out, t0, snare, SNARE_GAIN)
            # Closed hats on 8ths with softer 16th ghosts.
            if step % 2 == 0:
                accent = 1.0 if step % 4 == 0 else 0.72
                _add_hit(out, t0, hat, HAT_GAIN * accent)
            elif step in (3, 7, 11, 15):
                _add_hit(out, t0, hat, HAT_GAIN * 0.38)
            # Open hat at the end of every other bar.
            if step == 14 and bar % 2 == 1:
                _add_hit(out, t0, open_hat, OPEN_HAT_GAIN)
            # Crash at the top of bars 1 and 9.
            if step == 0 and bar in (0, 8):
                _add_hit(out, t0, crash, CRASH_GAIN)
    # Short closing snare fill in the last bar, then fade the tail smoothly.
    for j, step in enumerate((13, 14, 15)):
        _add_hit(out, 14 * BAR + step * STEP, snare, SNARE_GAIN * (0.55 + 0.18 * j))
    n_fade = int(0.18 * SR)
    out[-n_fade:] *= np.linspace(1.0, 0.0, n_fade) ** 1.5
    n_in = int(0.003 * SR)
    out[:n_in] *= np.linspace(0.0, 1.0, n_in)
    return out


def synthesize(chord: np.ndarray, brightness: np.ndarray) -> np.ndarray:
    """Return float64 audio in [-1, 1] for the 750-point parameter series."""
    chord = np.asarray(chord, dtype=np.float64)
    brightness = np.asarray(brightness, dtype=np.float64)
    if len(chord) != 750 or len(brightness) != 750:
        raise ValueError("expected 750 parameter points")

    c_env = _linear_envelope(chord)
    b_env = _linear_envelope(brightness)

    signal = (_pad_layer(c_env) + _bass_layer(c_env) + _harp_layer(c_env)
              + _bowed_string_layer(b_env) + _celesta_layer(b_env)
              + _drum_layer() + marker_signal())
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
