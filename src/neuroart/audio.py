"""Active retro-synth track + arcade drum groove for task 1.2.

The 30 s track is a from-scratch synth arrangement at 160 BPM (20 bars of 4/4,
1.5 s per bar) in G minor, in the spirit of aggressive retro / arcade
soundtracks (saw and pulse leads, fast arpeggio, distorted synth bass, punchy
drums).  Nothing is sampled: every instrument is synthesised here.

Parameter layers
----------------
  * chord      -- linear amplitude of the low chord stack, verified in the
                  150-340 Hz band (RMS * LOW_FACTOR).  The stack contains:
                    1) analog string/synth pad: chord tones G3/Bb3/D4 (or the
                       chord's own voicing), three detuned saw/pulse voices;
                    2) rhythmic off-beat synth stabs on the same chord voicing;
                    3) saturated 16th-note synth bass (saw + pulse + sub tri).
  * brightness -- linear amplitude of the bright retro-synth stack, verified
                  in the 2000-5600 Hz band (RMS * sqrt(2)).  It contains:
                    1) a saw + pulse lead with vibrato, soft distortion and a
                       dotted-8th echo, playing an active 4-bar motif in D5-D6;
                    2) a fast 16th-note pulse/saw arpeggio with 8th-note echo.
                  Every layer is normalised with a time-varying gain so that
                  its measured band envelope equals the requested parameter
                  series at the 750 grid points (short-window levelling plus
                  a few grid-calibration passes).
  * drums      -- 160 BPM groove: pitch-swept kick (<120 Hz), snare/clap
                  body (430-1300 Hz), 16th closed hats / off-beat open hats
                  (6.1-11.3 kHz), crashes at bars 1/9/17 and snare fills at
                  every 4th bar.  The drums are fixed and lie outside both
                  verification bands; they are independent of chord/brightness.

Band separation: the bright stack is band-limited to 380-11500 Hz and the low
stack to 30-1250 Hz, so neither leaks into the other's verification band.

Markers: an 1800 Hz tone, 80 ms long, sin^2 window, amplitude 0.23, starting
exactly at 4.0, 15.0 and 26.0 s, added on top of the music.  Its spectrum is
far outside the 2000-5600 Hz verification band and is rejected by the
measurement filter (tanh skirt at 2000 Hz), so markers do not disturb the
brightness measurement.  The final signal stays below full scale (checked in
write_wav).
"""
from __future__ import annotations

import math
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

SR = 24000
DURATION = 30.0
N_SAMPLES = int(round(SR * DURATION))  # 720000
GRID_DT = 0.04
N_GRID = 750

T_SAMPLES = np.arange(N_SAMPLES, dtype=np.float64) / SR
GRID_TIMES = np.arange(N_GRID, dtype=np.float64) * GRID_DT
GRID_INDEX = np.arange(N_GRID) * int(round(GRID_DT * SR))

# --- rhythm: 160 BPM, 20 bars in 30 s (beat 0.375 s, 16th 0.09375 s) ---
BPM = 160.0
BEAT = 60.0 / BPM
STEP = BEAT / 4.0
BAR = 4.0 * BEAT
N_BARS = 20

# --- verification bands / conventions shared with measure.py ---
LOW_BAND = (150.0, 340.0)
LOW_EDGE = 18.0
LOW_FACTOR = 2.262
HIGH_BAND = (2000.0, 5600.0)
HIGH_EDGE = 30.0
HIGH_FACTOR = math.sqrt(2.0)
RMS_WINDOW_S = 0.10

# --- markers (task requirement) ---
MARKER_TONE = 1800.0
MARKER_TIMES = (4.0, 15.0, 26.0)
MARKER_DURATION = 0.080
MARKER_AMPLITUDE = 0.23

# --- G minor harmony (4-bar loop: Gm - Ebmaj - Cm - D) ---
NOTE_HZ = {
    "G2": 98.0, "Bb2": 116.541, "C3": 130.813, "D3": 146.832,
    "Eb3": 155.563, "F3": 174.614, "G3": 196.0, "A3": 220.0,
    "Bb3": 233.082, "C4": 261.626, "D4": 293.665, "Eb4": 311.127,
    "F4": 349.228, "G4": 391.995, "A4": 440.0, "Bb4": 466.164,
    "C5": 523.251, "D5": 587.33, "Eb5": 622.254, "F5": 698.456,
    "G5": 783.991, "A5": 880.0, "Bb5": 932.328, "C6": 1046.502,
    "D6": 1174.659, "Eb6": 1244.508, "F6": 1396.913, "G6": 1567.982,
    "A6": 1760.0, "Eb2": 77.782, "C2": 65.406, "D2": 73.416,
    "F#3": 184.997, "F#4": 369.994, "F#5": 739.989, "F#6": 1479.978,
}

# (bass root, pad/stab voicing, arpeggio notes low->high)
CHORDS = (
    ("G2", ("G3", "Bb3", "D4"), ("G4", "Bb4", "D5", "G5", "Bb5", "D6", "G6")),
    ("Eb2", ("Eb3", "G3", "Bb3"), ("G4", "Bb4", "Eb5", "G5", "Bb5", "Eb6", "G6")),
    ("C2", ("G3", "C4", "Eb4"), ("G4", "C5", "Eb5", "G5", "C6", "Eb6", "G6")),
    ("D2", ("D3", "F#3", "A3", "D4"), ("A4", "D5", "F#5", "A5", "D6", "F#6", "A6")),
)

# 4-bar lead motif, (note, length in 16th steps)
LEAD_PHRASE = (
    (("D5", 2), ("G5", 2), ("Bb5", 2), ("A5", 1), ("G5", 1), ("D5", 2), ("G5", 2),
     ("Bb5", 1), ("C6", 1), ("D6", 2)),
    (("Eb5", 2), ("G5", 2), ("Bb5", 2), ("G5", 1), ("Eb5", 1), ("D5", 2), ("Eb5", 2),
     ("G5", 2), ("Bb5", 2)),
    (("C5", 2), ("Eb5", 2), ("G5", 2), ("C6", 2), ("Bb5", 1), ("G5", 1), ("Eb5", 2),
     ("C5", 2), ("D5", 1), ("Eb5", 1)),
    (("D5", 2), ("F#5", 2), ("A5", 2), ("D6", 2), ("C6", 1), ("A5", 1), ("F#5", 2),
     ("D5", 2), ("A5", 1), ("D6", 1)),
)

BASS_PATTERNS = (
    (0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 3, 2, 3),
    (0, 0, 2, 0, 0, 3, 0, 2, 0, 0, 2, 0, 0, 2, 3, 0),
    (0, 2, 0, 0, 0, 2, 0, 3, 0, 2, 0, 0, 0, 3, 2, 0),
    (0, 0, 2, 0, 0, 0, 2, 3, 0, 0, 2, 0, 0, 3, 2, 3),
)

KICK_PATTERNS = (
    (0, 4, 8, 12, 14),
    (0, 3, 4, 8, 11, 12),
    (0, 4, 8, 10, 12),
    (0, 4, 7, 8, 12, 14),
)

DRUM_LEVEL = 0.62


def marker_signal() -> np.ndarray:
    """Sum of the three 80 ms 1800 Hz sin^2-windowed sync tones."""
    n_mark = int(round(MARKER_DURATION * SR))
    n = np.arange(n_mark, dtype=np.float64)
    window = np.sin(np.pi * n / (n_mark - 1)) ** 2
    tone = MARKER_AMPLITUDE * window * np.sin(2.0 * math.pi * MARKER_TONE * n / SR)
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for t0 in MARKER_TIMES:
        start = int(round(t0 * SR))
        out[start:start + n_mark] += tone
    return out


# ---------------------------------------------------------------------------
# Band filtering / envelope measurement (shared convention with measure.py)
# ---------------------------------------------------------------------------
def fft_band(signal: np.ndarray, lo_hz: float, hi_hz: float, edge_hz: float,
             sr: int = SR, pad_s: float = 0.35) -> np.ndarray:
    """Zero-phase FFT band-pass with tanh skirts and zero padding.

    The gain is 0.5 at the nominal edges and flat (1.0) inside the band; the
    tanh skirt width is ``edge_hz``.  Zero padding avoids circular wrap-around
    at the clip boundaries.  ``edge_hz`` can be 0 for a hard mask.
    """
    pad = int(round(pad_s * sr))
    padded = np.concatenate((np.zeros(pad), signal, np.zeros(pad)))
    n = len(padded)
    freq = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(padded)
    if edge_hz > 0:
        mask = 0.5 * (1.0 + np.tanh((freq - lo_hz) / edge_hz))
        if hi_hz < 0.5 * sr:
            mask *= 0.5 * (1.0 + np.tanh((hi_hz - freq) / edge_hz))
    else:
        mask = ((freq >= lo_hz) & (freq <= hi_hz)).astype(np.float64)
    return np.fft.irfft(spec * mask, n=n)[pad:pad + len(signal)]


def band_rms_series(signal: np.ndarray, lo_hz: float, hi_hz: float,
                    edge_hz: float, win_s: float = RMS_WINDOW_S,
                    sr: int = SR) -> np.ndarray:
    """Sliding-RMS envelope of a band, sampled at the 750 grid centers."""
    y = fft_band(signal, lo_hz, hi_hz, edge_hz, sr=sr)
    win = int(round(win_s * sr))
    cs = np.concatenate(([0.0], np.cumsum(y * y)))
    idx = GRID_INDEX if sr == SR and len(signal) == N_SAMPLES else np.arange(N_GRID)
    a = np.clip(idx - win // 2, 0, len(y))
    b = np.clip(idx + win // 2, 0, len(y))
    return np.sqrt(np.maximum(cs[b] - cs[a], 0.0) / (b - a))


def _linear_envelope(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate a 750-point 25 Hz series to 24 kHz (edge hold)."""
    values = np.asarray(values, dtype=np.float64)
    return np.interp(T_SAMPLES, GRID_TIMES, values, left=values[0], right=values[-1])


# ---------------------------------------------------------------------------
# Oscillators and envelopes
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _osc(freq: float, n: int, kind: str = "saw", duty: float = 0.5,
         max_h: int = 18, vib_rate: float = 0.0, vib_depth: float = 0.0,
         vib_phase: float = 0.0, detune_cents: float = 0.0) -> np.ndarray:
    """Additive band-limited oscillator (saw / pulse / tri / sine), peak 1."""
    f = freq * (2.0 ** (detune_cents / 1200.0))
    t = np.arange(n, dtype=np.float64) / SR
    if vib_depth > 0.0 and vib_rate > 0.0:
        base = (2.0 * math.pi * f * t
                + (f * vib_depth / vib_rate) * np.sin(2.0 * math.pi * vib_rate * t + vib_phase))
    else:
        base = 2.0 * math.pi * f * t
    nmax = min(max_h, int(0.45 * SR / f))
    if kind == "sine":
        y = np.sin(base)
    elif kind == "tri":
        y = np.zeros(n, dtype=np.float64)
        for h in range(1, nmax + 1, 2):
            y += ((-1.0) ** ((h - 1) // 2)) / (h * h) * np.sin(h * base)
    elif kind == "pulse":
        y = np.zeros(n, dtype=np.float64)
        for h in range(1, nmax + 1):
            amp = math.sin(math.pi * h * duty) / h
            if abs(amp) > 1e-9:
                y += amp * np.cos(h * base)
        y *= 2.0 / math.pi
    else:  # saw
        y = np.zeros(n, dtype=np.float64)
        for h in range(1, nmax + 1):
            y += (1.0 / h) * np.sin(h * base)
    y -= y.mean()
    peak = float(np.max(np.abs(y)))
    if peak > 1e-12:
        y /= peak
    return y


def _env(n: int, attack: float, decay: float, sustain: float,
         release: float) -> np.ndarray:
    """ADSR-like envelope: sin^2 attack, exponential decay to sustain, power release."""
    t = np.arange(n, dtype=np.float64) / SR
    env = np.ones(n, dtype=np.float64)
    na = max(1, int(round(attack * SR)))
    if na < n:
        env[:na] = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, na)) ** 2
    else:
        env[:] = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, n)) ** 2
    if decay > 0.0:
        env *= sustain + (1.0 - sustain) * np.exp(-np.maximum(t - attack, 0.0) / decay)
    nr = max(1, int(round(release * SR)))
    if nr < n:
        env[-nr:] *= np.linspace(1.0, 0.0, nr) ** 1.5
    return env


def _add_note(layer: np.ndarray, t0: float, sig: np.ndarray, gain: float = 1.0) -> None:
    start = int(round(t0 * SR))
    if start >= N_SAMPLES:
        return
    n = min(len(sig), N_SAMPLES - start)
    layer[start:start + n] += gain * sig[:n]


# ---------------------------------------------------------------------------
# Bright retro-synth stack: saw/pulse lead + fast pulse/saw arpeggio
# ---------------------------------------------------------------------------
def _lead_layer() -> np.ndarray:
    """Saw + narrow-pulse lead with vibrato, overdrive and dotted-8th echo."""
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for bar in range(N_BARS):
        seq = LEAD_PHRASE[bar % len(LEAD_PHRASE)]
        step = 0
        for idx, (name, steps) in enumerate(seq):
            t0 = bar * BAR + step * STEP
            dur = steps * STEP * 0.95
            n = int(round(dur * SR))
            f = NOTE_HZ[name]
            vib = 0.0022 if dur > 0.16 else 0.0
            w1 = _osc(f, n, "saw", max_h=18, vib_rate=5.8, vib_depth=vib,
                      vib_phase=0.6 * idx)
            w2 = _osc(f, n, "pulse", duty=0.30, max_h=18, detune_cents=4.0,
                      vib_rate=5.8, vib_depth=vib, vib_phase=0.6 * idx)
            w3 = _osc(f * 0.5, n, "pulse", duty=0.5, max_h=10, detune_cents=-3.0) * 0.30
            wave = 0.62 * w1 + 0.48 * w2 + w3
            env = _env(n, 0.004, 0.06, 0.78, 0.03)
            vel = 1.0 if step % 4 == 0 else 0.88
            _add_note(out, t0, wave * env, vel)
            step += steps
    out = np.tanh(1.7 * out) / 1.7
    delay = int(round(3.0 * STEP * SR))
    echo = np.zeros_like(out)
    for k in range(1, 4):
        if delay * k < N_SAMPLES:
            echo[delay * k:] += (0.28 ** k) * out[:N_SAMPLES - delay * k]
    return out + 0.75 * echo


def _arp_layer() -> np.ndarray:
    """16th-note pulse/saw arpeggio with short decay and 8th-note echo."""
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for bar in range(N_BARS):
        _, _, notes = CHORDS[bar % len(CHORDS)]
        if bar % 2 == 0:
            pattern = (0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 2, 4, 6)
        else:
            pattern = (0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 4, 3, 2, 1, 2)
        for step, pi in enumerate(pattern):
            t0 = bar * BAR + step * STEP
            f = NOTE_HZ[notes[pi]]
            n = int(round(STEP * 0.94 * SR))
            duty = 0.25 if (bar + step) % 4 in (0, 1) else 0.125
            wave = (0.85 * _osc(f, n, "pulse", duty=duty, max_h=18)
                    + 0.30 * _osc(f, n, "saw", max_h=14, detune_cents=3.0))
            env = _env(n, 0.003, 0.04, 0.58, 0.028)
            vel = 1.0 if step % 4 == 0 else (0.86 if step % 2 == 0 else 0.74)
            _add_note(out, t0, wave * env, vel)
    out = np.tanh(1.35 * out) / 1.35
    delay = int(round(2.0 * STEP * SR))
    echo = np.zeros_like(out)
    for k in range(1, 3):
        if delay * k < N_SAMPLES:
            echo[delay * k:] += (0.22 ** k) * out[:N_SAMPLES - delay * k]
    return out + 0.55 * echo


def _bright_raw() -> np.ndarray:
    return _lead_layer() + 0.58 * _arp_layer()


# ---------------------------------------------------------------------------
# Low stack: synth pad, off-beat stabs, distorted 16th-note synth bass
# ---------------------------------------------------------------------------
def _pad_and_stabs() -> np.ndarray:
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for bar in range(N_BARS):
        _, pad_notes, _ = CHORDS[bar % len(CHORDS)]
        n = int(round(BAR * 1.025 * SR))
        for name in pad_notes:
            f = NOTE_HZ[name]
            wave = (0.55 * _osc(f, n, "saw", max_h=10)
                    + 0.35 * _osc(f, n, "saw", max_h=8, detune_cents=7.0)
                    + 0.30 * _osc(f, n, "pulse", duty=0.42, max_h=8, detune_cents=-6.0))
            env = _env(n, 0.015, 0.0, 1.0, 0.06)
            _add_note(out, bar * BAR, wave * env, 0.30)
        for step in (2, 6, 10, 14):
            t0 = bar * BAR + step * STEP
            n = int(round(0.10 * SR))
            for name in pad_notes:
                f = NOTE_HZ[name]
                wave = (0.7 * _osc(f, n, "saw", max_h=12)
                        + 0.3 * _osc(f, n, "pulse", duty=0.25, max_h=10))
                env = _env(n, 0.003, 0.04, 0.35, 0.025)
                _add_note(out, t0, wave * env, 0.17)
    return out


def _bass_layer() -> np.ndarray:
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    for bar in range(N_BARS):
        root, _, _ = CHORDS[bar % len(CHORDS)]
        root_hz = NOTE_HZ[root]
        pat = BASS_PATTERNS[bar % len(BASS_PATTERNS)]
        for step, idx in enumerate(pat):
            t0 = bar * BAR + step * STEP
            f = root_hz * (1.0, 1.0, 2.0, 1.5)[idx]
            n = int(round(STEP * 0.95 * SR))
            wave = (0.65 * _osc(f, n, "saw", max_h=14)
                    + 0.45 * _osc(f, n, "pulse", duty=0.35, max_h=12)
                    + 0.55 * _osc(f / 2.0 if f > 70.0 else f, n, "tri", max_h=8))
            env = _env(n, 0.002, 0.035, 0.55, 0.02)
            acc = 1.0 if step % 4 == 0 else (0.82 if step % 2 == 0 else 0.68)
            _add_note(out, t0, wave * env, acc * 0.75)
    return np.tanh(2.4 * out) / 2.4


def _low_raw() -> np.ndarray:
    return 0.85 * _pad_and_stabs() + 0.95 * _bass_layer()


# ---------------------------------------------------------------------------
# Drums: arcade/industrial groove
# ---------------------------------------------------------------------------
def _noise_band(seed: int, lo_hz: float, hi_hz: float, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x)


def _unit_peak(sig: np.ndarray) -> np.ndarray:
    return sig / float(np.max(np.abs(sig)))


@lru_cache(maxsize=None)
def _kick() -> np.ndarray:
    """Pitch-swept distorted kick, band-limited below 120 Hz."""
    n = int(0.32 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    freq = 48.0 + (190.0 - 48.0) * np.exp(-tp / 0.022)
    phase = 2.0 * math.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-tp / 0.085) * (1.0 - np.exp(-tp / 0.0008))
    sig += 0.10 * np.exp(-tp / 0.0025) * np.sin(2.0 * math.pi * 95.0 * tp)
    sig = np.tanh(1.8 * sig)
    return _unit_peak(fft_band(sig, 35.0, 120.0, 6.0))


@lru_cache(maxsize=None)
def _snare() -> np.ndarray:
    """Noise + body snare with double tap; kept in 430-1300 Hz."""
    n = int(0.22 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    noise = _noise_band(7101, 420.0, 1180.0, n)
    freq = 390.0 + 170.0 * np.exp(-tp / 0.02)
    phase = 2.0 * math.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-tp / 0.05) * 0.6
    env = (1.0 - np.exp(-tp / 0.0006)) * np.exp(-tp / 0.085)
    env2 = env.copy()
    s = int(0.011 * SR)
    env2[s:] += 0.5 * (1.0 - np.exp(-tp[:n - s] / 0.0006)) * np.exp(-tp[:n - s] / 0.055)
    sig = _unit_peak(np.tanh(2.2 * (noise * 0.9 + body) * env2) / 2.2)
    return _unit_peak(fft_band(sig, 430.0, 1300.0, 12.0))


@lru_cache(maxsize=None)
def _hat(tau: float = 0.018, dur: float = 0.075) -> np.ndarray:
    """Closed/open metallic hi-hat, 6.1-11.3 kHz."""
    n = int(dur * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = _noise_band(7102 if tau < 0.05 else 7103, 6100.0, 11300.0, n)
    for i, fq in enumerate((7350.0, 8340.0, 9420.0, 10270.0, 11210.0)):
        sig += 0.10 * np.sin(2.0 * math.pi * fq * tp + 0.7 * i)
    sig *= (1.0 - np.exp(-tp / 0.0004)) * np.exp(-tp / tau)
    return _unit_peak(sig)


@lru_cache(maxsize=None)
def _crash() -> np.ndarray:
    """Crash cymbal wash, 6.0-11.5 kHz."""
    n = int(1.2 * SR)
    tp = np.arange(n, dtype=np.float64) / SR
    sig = _noise_band(7104, 6000.0, 11500.0, n)
    for i, fq in enumerate((6120.0, 7080.0, 8250.0, 9540.0, 10860.0, 11240.0)):
        sig += 0.08 * np.sin(2.0 * math.pi * fq * tp + 0.5 * i)
    sig *= (1.0 - np.exp(-tp / 0.003)) * np.exp(-tp / 0.36)
    return _unit_peak(sig)


def _drum_layer() -> np.ndarray:
    out = np.zeros(N_SAMPLES, dtype=np.float64)
    kick, snare = _kick(), _snare()
    hat = _hat(0.018, 0.075)
    open_hat = _hat(0.085, 0.28)
    crash = _crash()
    for bar in range(N_BARS):
        kicks = set(KICK_PATTERNS[bar % len(KICK_PATTERNS)])
        if bar == N_BARS - 1:
            kicks = {0, 4, 8}
        for st in kicks:
            _add_note(out, bar * BAR + st * STEP, kick,
                      0.26 if st % 4 == 0 else 0.21)
        for st in (4, 12):
            _add_note(out, bar * BAR + st * STEP, snare, 0.34)
        for st in (7, 15):
            _add_note(out, bar * BAR + st * STEP, snare, 0.11)
        if bar % 4 == 3:
            for j, st in enumerate((13, 14, 15)):
                _add_note(out, bar * BAR + st * STEP, snare, 0.16 + 0.055 * j)
        if bar == N_BARS - 1:
            for j, st in enumerate(range(8, 16)):
                _add_note(out, bar * BAR + st * STEP, snare, 0.10 + 0.030 * j)
        for st in range(16):
            if st in (2, 6, 10, 14) and bar % 2 == 1:
                _add_note(out, bar * BAR + st * STEP, open_hat,
                          0.13 if st in (6, 14) else 0.085)
            acc = 1.0 if st % 4 == 0 else (0.78 if st % 2 == 0 else 0.52)
            _add_note(out, bar * BAR + st * STEP, hat, 0.125 * acc)
        if bar in (0, 8, 16):
            _add_note(out, bar * BAR, crash, 0.20)
    n_fade = int(0.05 * SR)
    out[-n_fade:] *= np.linspace(1.0, 0.0, n_fade)
    n_in = int(0.002 * SR)
    out[:n_in] *= np.linspace(0.0, 1.0, n_in)
    return out * DRUM_LEVEL


# ---------------------------------------------------------------------------
# Envelope calibration: force each stack's measured band envelope to its series
# ---------------------------------------------------------------------------
def _short_flatten(raw: np.ndarray, target: np.ndarray, lo_hz: float,
                   hi_hz: float, edge_hz: float, factor: float,
                   win_s: float = 0.02, iters: int = 2) -> np.ndarray:
    """Level the raw stack with a short-window band RMS so grid calibration is stable."""
    target_env = _linear_envelope(target)
    out = raw.copy()
    win = max(1, int(round(win_s * SR)))
    for _ in range(iters):
        y = fft_band(out, lo_hz, hi_hz, edge_hz)
        env = np.sqrt(np.maximum(uniform_filter1d(y * y, size=win, mode="nearest"), 1e-18))
        gain = (target_env / factor) / np.maximum(env, float(np.max(env)) * 0.02)
        out *= gain
    return out


def _grid_calibrate(raw: np.ndarray, target: np.ndarray, lo_hz: float,
                    hi_hz: float, edge_hz: float, factor: float,
                    iters: int = 3, max_step: float = 3.0,
                    floor_rel: float = 0.02) -> np.ndarray:
    """Iteratively correct the gain on the 750 grid points (interpolated to 24 kHz)."""
    out = raw.copy()
    target_grid = np.asarray(target, dtype=np.float64)
    for _ in range(iters):
        est = band_rms_series(out, lo_hz, hi_hz, edge_hz) * factor
        corr = target_grid / np.maximum(est, float(np.max(target_grid)) * floor_rel)
        corr = np.clip(corr, 1.0 / max_step, max_step)
        out *= np.interp(T_SAMPLES, GRID_TIMES, corr)
    return out


def synthesize(chord: np.ndarray, brightness: np.ndarray) -> np.ndarray:
    """Return the 30 s float64 track in [-1, 1] for 750-point parameter series."""
    chord = np.asarray(chord, dtype=np.float64)
    brightness = np.asarray(brightness, dtype=np.float64)
    if len(chord) != N_GRID or len(brightness) != N_GRID:
        raise ValueError("expected 750 parameter points")

    bright = _bright_raw()
    bright = _short_flatten(bright, brightness, *HIGH_BAND, HIGH_EDGE, HIGH_FACTOR,
                            win_s=0.02, iters=2)
    bright = _grid_calibrate(bright, brightness, *HIGH_BAND, HIGH_EDGE, HIGH_FACTOR,
                             iters=3)
    # Keep the bright stack strictly above the low band and below Nyquist.
    bright = fft_band(bright, 380.0, 11500.0, 10.0)

    low = _low_raw()
    low = _short_flatten(low, chord, *LOW_BAND, LOW_EDGE, LOW_FACTOR,
                         win_s=0.02, iters=2)
    low = _grid_calibrate(low, chord, *LOW_BAND, LOW_EDGE, LOW_FACTOR, iters=3)
    # Keep the low stack strictly below the bright verification band.
    low = fft_band(low, 30.0, 1250.0, 20.0)

    music = bright + low + _drum_layer()
    peak = float(np.max(np.abs(music + marker_signal())))
    if peak >= 0.999:
        raise ValueError(f"signal would clip: peak={peak:.4f}")
    return music + marker_signal()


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
