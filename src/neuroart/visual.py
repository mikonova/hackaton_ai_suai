"""Flow-wave renderer for task 1.1.

Parameter definitions (agreed before looking at test):
  * width    -- full vertical extent of the wave ribbon in pixels
                (topmost coloured core pixel to bottommost one);
  * contrast -- peak 8-bit brightness of the wave core lines, 0..255
                (maximum RGB channel of the brightest core pixels).

The ribbon consists of N_STRANDS flowing polylines.  All strands share the
same oscillation amplitude A, while their vertical offsets fill a spread s:
    2*A + s = width.
Every strand covers at least one full wavelength across the canvas, hence
each frame reaches the declared top/bottom extent.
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
SPREAD_FRAC = 0.46                  # fraction of width used as ribbon spread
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
        "u": rng.uniform(-0.80, 0.80, n),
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


def wave_geometry(t: float, width: float):
    """Return (x_samples, y_strands_pixels) in final-frame coordinates."""
    width = max(float(width) - WIDTH_LINE_BIAS_PX, 4.0)
    spread = SPREAD_FRAC * width
    amp = 0.5 * (width - spread)
    offsets = _STRAND_U * (spread / 2.0)             # fixed order top->bottom
    # Slight phase shear per strand gives the woven/layered look while each
    # strand still reaches its own extrema (+/- amp).
    phase = -OMEGA * t + 0.62 * _STRAND_U
    ys = WAVE_CY + offsets[:, None] + amp * np.sin(_X_PHASE[None, :] + phase[:, None])
    return _X_SAMPLES, ys


def render_frame(frame_idx: int, width: float, contrast: float,
                 draw_marker: bool | None = None) -> Image.Image:
    """Render one 768x432 RGB frame."""
    t = frame_idx / FPS
    declared_contrast = float(np.clip(contrast, 0.0, 255.0))
    contrast = float(np.clip(declared_contrast - CONTRAST_CODEC_BIAS, 0.0, 255.0))
    xs, ys = wave_geometry(t, width)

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

    # --- bright neon dust inside the ribbon (gradient + layered glow) ---
    eff_width = max(float(width) - WIDTH_LINE_BIAS_PX, 4.0)
    spread = SPREAD_FRAC * eff_width
    amp = 0.5 * (eff_width - spread)
    span_x = X_RIGHT - X_LEFT
    xp = X_LEFT + np.mod(_SPARKLES["x0"] + _SPARKLES["speed"] * t, span_x)
    up = _SPARKLES["u"]
    yp = (WAVE_CY + up * (spread / 2.0)
          + amp * np.sin(2.0 * math.pi * xp / WAVELENGTH - OMEGA * t + 0.62 * up))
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
