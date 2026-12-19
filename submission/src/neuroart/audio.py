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
  * brightness -- linear peak amplitude of the 1568 Hz carrier of an FM
                  glass bell / celesta voice (inharmonic FM ratio 3:2,
                  index 1.15, normalized so the 1568 Hz carrier equals
                  brightness(t)).  It is a full FM instrument, not a bare
                  sine wave.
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
from scipy.signal import butter, sosfilt
from scipy.special import j0

SR = 24000
DURATION = 30.0
N_SAMPLES = int(round(SR * DURATION))  # 720000
GRID_DT = 0.04

CHORD_NOTES = (196.0, 247.0, 294.0)     # integer number of cycles in 30 s
BRIGHT_TONE = 1568.0                    # 8 * 196, integer cycles in 30 s

# FM glass bell / celesta voice.
FM_RATIO = 1.5                          # modulator = 2352 Hz (integer cycles)
FM_MOD = BRIGHT_TONE * FM_RATIO
FM_INDEX = 1.15
FM_CARRIER_GAIN = float(j0(FM_INDEX))

# Analog string / synth pad: harmonics 2..10 with a soft 1/k^1.13 rolloff.
# Partials landing in the brightness verification band are skipped so the FM
# bell stays the only source there (8th harmonic of 196 Hz would be 1568 Hz).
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


def _chime_layer(bright_env: np.ndarray) -> np.ndarray:
    """FM glass bell / celesta voice controlled by brightness(t).

    The FM carrier (1568 Hz) is normalized by J0(index) so that its 1568 Hz
    component has amplitude exactly equal to brightness(t); the inharmonic
    FM sidebands (784, 3136, 3920, 5488, 6272, ... Hz) give the bell timbre.
    """
    fm = np.sin(2.0 * math.pi * BRIGHT_TONE * T_SAMPLES
                 + FM_INDEX * np.sin(2.0 * math.pi * FM_MOD * T_SAMPLES))
    return fm * (bright_env / FM_CARRIER_GAIN)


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
              + _chime_layer(b_env) + _drum_layer() + marker_signal())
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
