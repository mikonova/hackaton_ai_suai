"""Flow-wave renderer for task 1.1 (active neon version).

Parameter definitions (agreed before looking at test):
  * width    -- full vertical extent of the wave ribbon in pixels
                (topmost coloured core pixel to bottommost one);
  * contrast -- peak 8-bit brightness of the wave core lines, 0..255
                (maximum RGB channel of the brightest core pixels).

Visual language: a fast, beat-driven neon ribbon for the 160 BPM retro-synth
track.  ``N_STRANDS`` strands weave independently: every strand has its own
wavelength, direction/speed, opposing 2nd harmonic, fast 3rd ripple, travelling
phase warp and local amplitude modulation.  A 160 BPM beat envelope (kick /
snare accents + 16th-note shimmer) rhythmically compresses the spread and
boosts the weave, pulses the glow, and drives a cloud of bright neon sparks
that ride the same deforming field.  To keep the declared width exact, each
frame's strand field is affinely normalised vertically so that its top/bottom
extent equals width; sparks are clipped inside the ribbon envelope and stay
below the core peak brightness.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 768, 432
FPS = 25
N_FRAMES = 750
BG_RGB = (10, 14, 34)
WAVE_CY = 250.0
X_LEFT, X_RIGHT = 14, 754
N_STRANDS = 36
WAVELENGTH = 420.0
OMEGA = 2.0 * math.pi * 0.42        # base temporal angular frequency, rad/s
SUPERSAMPLE = 2

# Rhythm shared with the soundtrack (160 BPM, 16th-note grid).
BPM = 160.0
BEAT = 60.0 / BPM
STEP = BEAT / 4.0
BAR = 4.0 * BEAT

MARKER_FRAMES = (100, 375, 650)
MARKER_BOX = (718, 20, 742, 44)     # inclusive pixel coordinates


def _make_background() -> Image.Image:
    """Dark navy background with a subtle vertical gradient."""
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    top = np.array([8, 11, 27], dtype=np.float32)
    bottom = np.array([13, 17, 39], dtype=np.float32)
    grad = top[None, None, :] + (bottom - top)[None, None, :] * y[:, :, None]
    arr = np.repeat(grad, W, axis=1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


_BACKGROUND = _make_background()
_FONT = ImageFont.load_default(size=14)
_FONT_SMALL = ImageFont.load_default(size=12)


def _rhythm(t: float) -> tuple[float, float, float]:
    """Beat-synchronous envelopes: (kick/snare pulse, 16th pulse, bar flash)."""
    beat_pos = (t / BEAT) % 1.0
    beat_idx = int(math.floor(t / BEAT)) % 4
    accent = 1.0 if beat_idx in (0, 2) else 0.72
    kick_pulse = accent * math.exp(-beat_pos * 4.2)
    step_pulse = math.exp(-((t / STEP) % 1.0) * 3.2)
    bar_flash = math.exp(-((t % BAR) / BEAT) * 2.4)
    return kick_pulse, step_pulse, bar_flash


def _strand_colors(n: int):
    """Neon four-stop core gradient and saturated glow colours.

    Core colours are normalised so max(R,G,B) == 1; multiplying by the
    contrast value yields the declared peak 8-bit brightness exactly.
    """
    t = np.linspace(0.0, 1.0, n)
    core_stops_t = np.array([0.0, 0.34, 0.67, 1.0])
    core_stops = np.array([
        [0.18, 0.93, 1.00],   # neon cyan (top)
        [0.42, 0.52, 1.00],   # electric blue
        [0.82, 0.32, 1.00],   # neon violet
        [1.00, 0.26, 0.74],   # hot magenta (bottom)
    ])
    glow_stops_t = np.array([0.0, 0.34, 0.67, 1.0])
    glow_stops = np.array([
        [0.02, 0.40, 1.00],
        [0.20, 0.20, 1.00],
        [0.58, 0.10, 1.00],
        [1.00, 0.10, 0.62],
    ])
    core = np.stack([np.interp(t, core_stops_t, core_stops[:, c]) for c in range(3)], axis=1)
    core /= core.max(axis=1, keepdims=True)
    glow = np.stack([np.interp(t, glow_stops_t, glow_stops[:, c]) for c in range(3)], axis=1)
    u = np.linspace(-1.0, 1.0, n)
    return core, glow, u


def _dust_palette(up: np.ndarray, phase: np.ndarray, t: float,
                  kick_pulse: float, step_pulse: float) -> np.ndarray:
    """Five-stop arcade neon palette: cyan -> lime -> yellow -> orange -> magenta."""
    stops = np.array([
        [0.00, 0.95, 1.00],   # neon cyan
        [0.35, 1.00, 0.38],   # acid lime
        [1.00, 0.95, 0.20],   # solar yellow
        [1.00, 0.40, 0.16],   # arcade orange
        [1.00, 0.16, 0.82],   # hot magenta
    ])
    g = np.clip(
        1.28 * up
        + 0.40 * np.sin(1.2 * phase + 1.35 * t + 1.8 * kick_pulse)
        + 0.18 * np.sin(4.0 * phase + 2.7 * step_pulse),
        -1.0, 1.0,
    )
    knots = [-1.0, -0.5, 0.0, 0.5, 1.0]
    return np.stack([np.interp(g, knots, stops[:, c]) for c in range(3)], axis=1)


_CORE_RGB, _GLOW_RGB, _STRAND_U = _strand_colors(N_STRANDS)
_X_SAMPLES = np.arange(X_LEFT, X_RIGHT + 1, 2, dtype=np.float32)
_SPAN_X = float(X_RIGHT - X_LEFT)


def _make_sparkles(n: int = 160, seed: int = 23):
    """Deterministic bright neon sparks riding inside the ribbon."""
    rng = np.random.default_rng(seed)
    size = rng.uniform(0.95, 1.75, n)
    big = rng.choice(n, size=22, replace=False)
    size[big] = rng.uniform(1.95, 2.55, big.size)
    return {
        "x0": rng.uniform(0.0, _SPAN_X, n),
        "u": rng.uniform(-0.88, 0.88, n),
        "speed": rng.uniform(-96.0, 96.0, n),
        "phase": rng.uniform(0.0, 2.0 * math.pi, n),
        "freq": rng.uniform(0.7, 2.6, n),
        "size": size,
        "dance": rng.uniform(-11.0, 11.0, n),
    }


_SPARKLES = _make_sparkles()
_SPARKLE_PHASE = np.arange(len(_SPARKLES["x0"]), dtype=np.float64)


# Calibration constants compensating for the 1-px core line thickness and
# the H.264 yuv420p round-trip (slight attenuation + offset of peak
# brightness), so that the visible width in pixels (bounding span of bright
# core pixels) and the peak line brightness measured on decoded frames match
# the declared CSV parameters.  Fitted on validation only.
WIDTH_LINE_BIAS_PX = 1.16
CONTRAST_CODEC_GAIN = 1.016034
CONTRAST_CODEC_OFFSET = 4.58925


def _field_raw(x, t: float, u, kick_pulse: float = 0.0,
               step_pulse: float = 0.0):
    """Unnormalised neon ribbon field for lateral x and strand label u.

    Every strand gets its own wavelength, signed speed, opposing second
    harmonic, third ripple, travelling phase warp and moving local amplitude
    modulation.  Beat envelopes squeeze the ribbon spread and boost the weave.
    The raw field is vertically normalised per frame in `_geometry`, so the
    overall top/bottom extent stays exactly `width`.
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    tau = 2.0 * math.pi

    # main travelling wave: strand-specific wavelength / direction / speed
    lam1 = WAVELENGTH * (0.88 + 0.16 * np.sin(2.3 * u + 0.4)
                         + 0.08 * np.sin(4.7 * u + 1.1))
    om1 = OMEGA * (0.55 + 0.72 * np.sin(2.0 * u + 0.7)
                   + 0.22 * np.cos(3.3 * u + 0.2))
    ph1 = 0.85 * u + 0.32 * np.sin(2.3 * u + 0.8) + 0.18 * np.sin(5.0 * u + 0.2)

    # opposing second harmonic (weaving)
    lam2 = lam1 * (0.44 + 0.07 * np.sin(2.1 * u + 1.2))
    om2 = -OMEGA * (0.85 + 0.28 * np.cos(1.4 * u + 0.5))
    ph2 = 1.5 * u + 0.5 * np.sin(1.7 * u)
    a2 = 0.28 + 0.10 * np.sin(2.6 * u + 0.2)

    # fast third ripple (sharp folds)
    lam3 = lam1 * (0.29 + 0.04 * np.cos(1.9 * u + 0.7))
    om3 = OMEGA * (1.05 + 0.35 * np.sin(2.8 * u + 1.1))
    ph3 = -1.1 * u + 0.4 * np.cos(2.2 * u + 0.4)
    a3 = 0.10 + 0.045 * np.sin(3.4 * u + 1.4)

    # moving local amplitude modulation (pinch / swell along x)
    lmod = 300.0 + 80.0 * np.sin(1.3 * u + 0.6)
    omod = 0.40 * (1.0 + 0.35 * np.sin(1.8 * u))
    pmod = 1.6 * u + 0.6 * np.sin(2.2 * u)
    mdepth = 0.26 + 0.07 * np.cos(1.5 * u) + 0.05 * kick_pulse

    # travelling phase warp
    lwarp = 270.0 + 70.0 * np.sin(1.9 * u + 2.0)
    owarp = -0.45 + 0.32 * np.sin(2.4 * u) - 0.14 * kick_pulse
    pwarp = 1.0 * u + 0.5 * np.cos(2.0 * u)
    warp = 0.50 + 0.22 * np.sin(2.8 * u + 0.3) + 0.08 * np.sin(4.4 * u)

    phi1 = (tau * x / lam1 - om1 * t + ph1
            + warp * np.sin(tau * x / lwarp + owarp * t + pwarp))
    phi2 = tau * x / lam2 + om2 * t + ph2
    phi3 = tau * x / lam3 - om3 * t + ph3
    wave = np.sin(phi1) + a2 * np.sin(phi2) + a3 * np.sin(phi3)
    wave *= 1.0 + mdepth * np.cos(tau * x / lmod + omod * t + pmod)

    spread = 0.47 - 0.075 * kick_pulse - 0.015 * step_pulse
    weave_gain = 1.0 + 0.20 * kick_pulse + 0.06 * step_pulse
    return spread * u + (1.0 - spread) * weave_gain * wave


def _geometry(t: float, width: float):
    """Normalised strand curves plus the raw-field mapping for the sparks."""
    eff_width = max(float(width) - WIDTH_LINE_BIAS_PX, 4.0)
    kick_pulse, step_pulse, _ = _rhythm(t)
    raw = _field_raw(_X_SAMPLES[None, :], t, _STRAND_U[:, None],
                     kick_pulse, step_pulse)
    raw_min = float(raw.min())
    raw_max = float(raw.max())
    raw_mid = 0.5 * (raw_min + raw_max)
    raw_span = max(raw_max - raw_min, 1e-6)
    scale = eff_width / raw_span
    ys = WAVE_CY + (raw - raw_mid) * scale
    return _X_SAMPLES, ys, raw_mid, scale, eff_width, kick_pulse, step_pulse


def wave_geometry(t: float, width: float):
    """Return (x_samples, y_strands_pixels) in final-frame coordinates."""
    xs, ys = _geometry(t, width)[:2]
    return xs, ys


def render_frame(frame_idx: int, width: float, contrast: float,
                 draw_marker: bool | None = None) -> Image.Image:
    """Render one 768x432 RGB frame."""
    t = frame_idx / FPS
    declared_contrast = float(np.clip(contrast, 0.0, 255.0))
    contrast = float(np.clip(
        declared_contrast * CONTRAST_CODEC_GAIN - CONTRAST_CODEC_OFFSET,
        0.0, 255.0,
    ))
    (xs, ys, raw_mid, raw_scale, eff_width,
     kick_pulse, step_pulse) = _geometry(t, width)
    _, _, bar_flash = _rhythm(t)

    S = SUPERSAMPLE
    # --- glow layer (drawn supersampled, blurred, added to background) ---
    glow = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    glow_scale = ((0.27 + 0.085 * kick_pulse + 0.04 * step_pulse
                   + 0.05 * bar_flash) * contrast / 255.0)
    for j in range(N_STRANDS):
        col = tuple(int(round(c * 255 * glow_scale)) for c in _GLOW_RGB[j])
        pts = list(zip((xs * S).tolist(), (ys[j] * S).tolist()))
        gdraw.line(pts, fill=col, width=2 * S, joint="curve")
    glow = glow.filter(ImageFilter.GaussianBlur(radius=1.7 * S))
    canvas = ImageChops.add(_BACKGROUND.resize((W * S, H * S), Image.Resampling.NEAREST), glow)

    # --- crisp core lines ---
    cdraw = ImageDraw.Draw(canvas)
    for j in range(N_STRANDS):
        col = tuple(int(round(c * contrast)) for c in _CORE_RGB[j])
        pts = list(zip((xs * S).tolist(), (ys[j] * S).tolist()))
        cdraw.line(pts, fill=col, width=max(1, S), joint="curve")

    # --- bright neon sparks riding the independently deforming strands ---
    sp = _SPARKLES
    xp = X_LEFT + np.mod(sp["x0"] + sp["speed"] * t
                         + sp["dance"] * np.sin(2.0 * math.pi * 0.62 * t + sp["phase"]),
                         _SPAN_X)
    up = sp["u"]
    raw_sp = _field_raw(xp, t, up, kick_pulse, step_pulse)
    yp = WAVE_CY + (raw_sp - raw_mid) * raw_scale
    # Keep every halo strictly inside the normalised ribbon envelope.
    pad = 2.25 * sp["size"] + 1.0
    yp = np.clip(yp, WAVE_CY - 0.5 * eff_width + pad, WAVE_CY + 0.5 * eff_width - pad)

    # Beat-synchronous twinkle (strictly below the core peak).
    tw = (0.80
          + 0.13 * np.sin(2.0 * math.pi * sp["freq"] * t + sp["phase"])
          + 0.07 * np.sin(2.0 * math.pi * (3.1 / BEAT) * t + 2.0 * sp["phase"])
          + 0.10 * kick_pulse + 0.06 * step_pulse)
    tw = np.clip(tw, 0.52, 0.96)
    dust_cols = _dust_palette(up, sp["phase"], t, kick_pulse, step_pulse)
    # White-hot centers: blend each neon colour toward white, keeping max=1.
    core_rgb = 0.58 * dust_cols + 0.42
    core_rgb /= core_rgb.max(axis=1, keepdims=True)
    for i in range(len(xp)):
        cx, cy = xp[i] * S, yp[i] * S
        r = sp["size"][i] * S
        # layered neon halos (drawn first, stay below the core brightness)
        for halo_scale, halo_gain in ((2.25, 0.34), (1.55, 0.62)):
            col = tuple(min(255, int(round(c * contrast * tw[i] * halo_gain)))
                        for c in dust_cols[i])
            rh = r * halo_scale
            cdraw.ellipse((cx - rh, cy - rh, cx + rh, cy + rh), fill=col)
        # bright neon center
        core_col = tuple(min(255, int(round(c * contrast * tw[i])))
                         for c in core_rgb[i])
        cdraw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=core_col)

    frame = canvas.resize((W, H), Image.Resampling.BOX)

    # --- crisp 1x overlay: header and synchronisation square ---
    d = ImageDraw.Draw(frame)
    header = "NEUROART / FLOW"
    d.text((22, 15), header, font=_FONT, fill=(196, 205, 225))
    d.text((178, 15), f"{t:05.2f}s", font=_FONT, fill=(135, 150, 185))
    beat_led = (255, 90, 180) if kick_pulse > 0.55 else (72, 86, 126)
    d.ellipse((318, 17, 330, 29), fill=beat_led)
    d.text((336, 15), "160 BPM", font=_FONT_SMALL, fill=(135, 150, 185))

    if draw_marker is None:
        draw_marker = frame_idx in MARKER_FRAMES
    if draw_marker:
        x1, y1, x2, y2 = MARKER_BOX
        d.rectangle((x1, y1, x2, y2), fill=(255, 255, 255))
    return frame


def frame_iter(widths: np.ndarray, contrasts: np.ndarray, start: int = 0,
               stop: int | None = None):
    """Yield RGB bytes for frames in [start, stop)."""
    n = len(widths) if stop is None else stop
    for i in range(start, n):
        img = render_frame(i, widths[i], contrasts[i])
        yield img.tobytes()


if __name__ == "__main__":
    import time
    t0 = time.time()
    for i in range(5):
        im = render_frame(i, 140.0, 160.0)
    print("5 frames in", round(time.time() - t0, 3), "s", im.size)
    im.save("/tmp/opencode/visual_test.png")
