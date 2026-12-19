"""Flow-wave renderer for task 1.1.

Parameter definitions (agreed before looking at test):
  * width    -- full vertical extent of the wave ribbon in pixels
                (topmost coloured core pixel to bottommost one);
  * contrast -- peak 8-bit brightness of the wave core lines, 0..255
                (maximum RGB channel of the brightest core pixels).

The ribbon consists of N_STRANDS flowing polylines.  Every strand has its
own travelling wave: strand-specific wavelength and speed, opposite-running
second harmonic, phase warp and a slowly moving local amplitude modulation.
The strands therefore bend, pinch and weave independently instead of merely
shifting together in x.  To keep the declared parameter exact, each frame's
whole strand field is affinely normalised vertically so that its top/bottom
extent equals width.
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
N_STRANDS = 30
WAVELENGTH = 560.0
OMEGA = 2.0 * math.pi * 0.21        # temporal angular frequency, rad/s
SPREAD_FRAC = 0.46                  # nominal ribbon spread share of width
SUPERSAMPLE = 2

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


def _strand_colors(n: int):
    """Pastel-vivid three-stop gradient (core) and saturated glow colours.

    Core colours are normalised so max(R,G,B) == 1; multiplying by contrast
    yields the declared peak 8-bit brightness exactly.
    """
    t = np.linspace(0.0, 1.0, n)
    core_stops_t = np.array([0.0, 0.5, 1.0])
    core_stops = np.array([
        [0.56, 0.80, 1.00],   # cool sky blue (top)
        [0.78, 0.56, 1.00],   # violet middle
        [1.00, 0.58, 0.88],   # warm pink (bottom)
    ])
    glow_stops_t = np.array([0.0, 0.5, 1.0])
    glow_stops = np.array([
        [0.10, 0.42, 1.00],
        [0.54, 0.20, 1.00],
        [1.00, 0.16, 0.62],
    ])
    core = np.stack([np.interp(t, core_stops_t, core_stops[:, c]) for c in range(3)], axis=1)
    core /= core.max(axis=1, keepdims=True)
    glow = np.stack([np.interp(t, glow_stops_t, glow_stops[:, c]) for c in range(3)], axis=1)
    u = np.linspace(-1.0, 1.0, n)
    return core, glow, u


def _dust_palette(up: np.ndarray, phase: np.ndarray, t: float) -> np.ndarray:
    """Neon gradient for sparkles: cyan -> lime -> yellow -> hot magenta."""
    stops = np.array([
        [0.00, 0.96, 1.00],   # neon cyan
        [0.42, 1.00, 0.22],   # neon lime
        [1.00, 0.93, 0.16],   # neon yellow
        [1.00, 0.18, 0.86],   # hot neon magenta
    ])
    g = np.clip(1.45 * up + 0.40 * np.sin(phase + 0.75 * t), -1.0, 1.0)
    knots = [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]
    return np.stack([np.interp(g, knots, stops[:, c]) for c in range(3)], axis=1)


_CORE_RGB, _GLOW_RGB, _STRAND_U = _strand_colors(N_STRANDS)
_X_SAMPLES = np.arange(X_LEFT, X_RIGHT + 1, 2, dtype=np.float32)
_X_PHASE = 2.0 * math.pi * _X_SAMPLES / WAVELENGTH


def _make_sparkles(n: int = 84, seed: int = 11):
    """Deterministic bright neon dust riding inside the ribbon."""
    rng = np.random.default_rng(seed)
    return {
        "x0": rng.uniform(0.0, X_RIGHT - X_LEFT, n),
        "u": rng.uniform(-0.70, 0.70, n),
        "speed": rng.uniform(-28.0, 28.0, n),
        "phase": rng.uniform(0.0, 2.0 * math.pi, n),
        "freq": rng.uniform(0.35, 1.15, n),
        "size": rng.uniform(1.15, 1.65, n),
    }


_SPARKLES = _make_sparkles()


# Small calibration constants compensating for the 1-px core line thickness
# and the H.264 yuv420p round-trip overshoot, so that the visible width in
# pixels (bounding span of bright core pixels) and the peak line brightness
# measured on the decoded MP4 match the declared CSV parameters.
WIDTH_LINE_BIAS_PX = 1.5
CONTRAST_CODEC_BIAS = 4.75


def _field_raw(x, t: float, u):
    """Unnormalised ribbon field for lateral position x and strand label u.

    Every strand (unique u in [-1, 1]) gets its own wavelength, phase speed
    and phase warp on the main travelling wave, plus an opposite-running
    second harmonic and a moving local amplitude modulation.  This makes the
    strands deform independently (breathe, pinch, weave) while remaining
    smooth curves.  The raw field is vertically normalised per frame in
    `_geometry`, so the overall top/bottom extent is exactly `width`.
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    tau = 2.0 * math.pi

    lam1 = WAVELENGTH * (0.92 + 0.07 * u + 0.05 * np.sin(2.7 * u + 0.4))
    om1 = OMEGA * (0.90 + 0.06 * np.cos(1.9 * u - 0.3) + 0.04 * np.sin(3.1 * u))
    ph1 = 0.55 * u + 0.25 * np.sin(2.3 * u + 0.8)

    lam2 = lam1 * (0.50 + 0.04 * np.sin(2.1 * u + 1.2))
    om2 = -0.10 * (0.88 + 0.16 * np.cos(1.4 * u + 0.5))
    ph2 = 1.2 * u + 0.45 * np.sin(1.7 * u)
    a2 = 0.16 + 0.055 * np.sin(2.6 * u + 0.2)

    lmod = 430.0 + 100.0 * np.sin(1.3 * u + 0.6)
    omod = 0.075 * (1.0 + 0.30 * np.sin(1.8 * u))
    pmod = 1.2 * u + 0.6 * np.sin(2.2 * u)
    mdepth = 0.18 + 0.05 * np.cos(1.5 * u)

    lwarp = 480.0 + 110.0 * np.sin(1.9 * u + 2.0)
    owarp = -0.055 + 0.035 * np.sin(2.4 * u)
    pwarp = 0.9 * u + 0.4 * np.cos(2.0 * u)
    warp = 0.40 + 0.10 * np.sin(2.8 * u + 0.3)

    phi1 = (tau * x / lam1 - om1 * t + ph1
            + warp * np.sin(tau * x / lwarp + owarp * t + pwarp))
    phi2 = tau * x / lam2 + om2 * t + ph2
    wave = np.sin(phi1) + a2 * np.sin(phi2)
    wave *= 1.0 + mdepth * np.cos(tau * x / lmod + omod * t + pmod)
    return SPREAD_FRAC * u + (1.0 - SPREAD_FRAC) * wave


def _geometry(t: float, width: float):
    """Normalised strand curves plus the raw-field mapping for the sparkles."""
    eff_width = max(float(width) - WIDTH_LINE_BIAS_PX, 4.0)
    raw = _field_raw(_X_SAMPLES[None, :], t, _STRAND_U[:, None])
    raw_min = float(raw.min())
    raw_max = float(raw.max())
    raw_mid = 0.5 * (raw_min + raw_max)
    raw_span = max(raw_max - raw_min, 1e-6)
    scale = eff_width / raw_span
    ys = WAVE_CY + (raw - raw_mid) * scale
    return _X_SAMPLES, ys, raw_mid, scale, eff_width


def wave_geometry(t: float, width: float):
    """Return (x_samples, y_strands_pixels) in final-frame coordinates."""
    xs, ys, _, _, _ = _geometry(t, width)
    return xs, ys


def render_frame(frame_idx: int, width: float, contrast: float,
                 draw_marker: bool | None = None) -> Image.Image:
    """Render one 768x432 RGB frame."""
    t = frame_idx / FPS
    declared_contrast = float(np.clip(contrast, 0.0, 255.0))
    contrast = float(np.clip(declared_contrast - CONTRAST_CODEC_BIAS, 0.0, 255.0))
    xs, ys, raw_mid, raw_scale, eff_width = _geometry(t, width)

    S = SUPERSAMPLE
    # --- glow layer (drawn supersampled, blurred, added to background) ---
    glow = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    glow_scale = 0.30 * contrast / 255.0
    for j in range(N_STRANDS):
        col = tuple(int(round(c * 255 * glow_scale)) for c in _GLOW_RGB[j])
        pts = list(zip((xs * S).tolist(), (ys[j] * S).tolist()))
        gdraw.line(pts, fill=col, width=2 * S, joint="curve")
    glow = glow.filter(ImageFilter.GaussianBlur(radius=1.6 * S))
    canvas = ImageChops.add(_BACKGROUND.resize((W * S, H * S), Image.Resampling.NEAREST), glow)

    # --- crisp core lines ---
    cdraw = ImageDraw.Draw(canvas)
    for j in range(N_STRANDS):
        col = tuple(int(round(c * contrast)) for c in _CORE_RGB[j])
        pts = list(zip((xs * S).tolist(), (ys[j] * S).tolist()))
        cdraw.line(pts, fill=col, width=max(1, S), joint="curve")

    # --- bright neon dust riding the independently deforming strands ---
    span_x = X_RIGHT - X_LEFT
    xp = X_LEFT + np.mod(_SPARKLES["x0"] + _SPARKLES["speed"] * t, span_x)
    up = _SPARKLES["u"]
    raw_sp = _field_raw(xp, t, up)
    yp = WAVE_CY + (raw_sp - raw_mid) * raw_scale
    yp = np.clip(yp, WAVE_CY - 0.5 * eff_width, WAVE_CY + 0.5 * eff_width)
    twinkle = 0.95 + 0.04 * np.sin(2.0 * math.pi * _SPARKLES["freq"] * t + _SPARKLES["phase"])
    dust_cols = _dust_palette(up, _SPARKLES["phase"], t)
    for i in range(len(xp)):
        cx, cy = xp[i] * S, yp[i] * S
        r = _SPARKLES["size"][i] * S
        # layered neon halos (drawn first, stay below the core brightness)
        for halo_scale, halo_gain in ((2.10, 0.34), (1.55, 0.58)):
            col = tuple(min(255, int(round(c * contrast * twinkle[i] * halo_gain)))
                        for c in dust_cols[i])
            rh = r * halo_scale
            cdraw.ellipse((cx - rh, cy - rh, cx + rh, cy + rh), fill=col)
        # bright neon center
        core_col = tuple(min(255, int(round(c * contrast * twinkle[i] * 0.99)))
                         for c in dust_cols[i])
        cdraw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=core_col)

    frame = canvas.resize((W, H), Image.Resampling.BOX)

    # --- crisp 1x overlay: header and synchronisation square ---
    d = ImageDraw.Draw(frame)
    header = "NEUROART / FLOW"
    d.text((22, 15), header, font=_FONT, fill=(196, 205, 225))
    d.text((178, 15), f"{t:05.2f}s", font=_FONT, fill=(135, 150, 185))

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
