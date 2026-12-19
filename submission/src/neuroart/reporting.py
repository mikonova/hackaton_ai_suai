"""Diagnostic plots for the report (spectrogram, key frames, parameters)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from . import audio as audio_mod
from . import media, visual


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_spectrogram(wav_path: Path, out_png: Path, record_id: str) -> None:
    sig, sr = audio_mod.read_wav_pcm16(wav_path)
    f, t, Sxx = spectrogram(sig, fs=sr, window="hann", nperseg=1024,
                            noverlap=768, scaling="spectrum", mode="magnitude")
    db = 20.0 * np.log10(np.maximum(Sxx, 1e-7))
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=120)
    m = f <= 11600
    mesh = ax.pcolormesh(t, f[m], db[m], shading="auto", cmap="magma",
                         vmin=-120, vmax=-20)
    for t0 in audio_mod.MARKER_TIMES:
        ax.axvline(t0, color="cyan", lw=0.7, ls="--", alpha=0.7)
    ax.set_ylim(0, 11600)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Частота, Гц")
    ax.set_title(f"Спектрограмма {record_id}: ретро-синт лид + арпеджио (яркая полоса 2.0–5.6 кГц), "
                 "пэд/стабы/бас (низ 150–340 Гц), барабаны 160 BPM, маркеры 1800 Гц",
                 fontsize=8.6)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label("дБ (отн. макс.)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_key_frames(video_path: Path, params_csv: Path, out_png: Path,
                    record_id: str) -> None:
    rows = _read_csv(params_csv)
    frames = media.extract_frame_hashes_or_rgb(video_path, [0, 100, 375, 650])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=120)
    for ax, idx in zip(axes.ravel(), [0, 100, 375, 650]):
        ax.imshow(frames[idx])
        ax.set_axis_off()
        r = rows[idx]
        ax.set_title(
            f"кадр {idx} ({idx / visual.FPS:.2f} с): "
            f"width={float(r['width']):.1f} px, contrast={float(r['contrast']):.1f}",
            fontsize=10,
        )
    fig.suptitle(f"Ключевые кадры visual.mp4 — {record_id} "
                 "(кадры 100/375/650 содержат белый квадрат синхронизации)", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_parameter_series(visual_csv: Path, audio_csv: Path, alpha: np.ndarray,
                          beta: np.ndarray, out_png: Path, record_id: str) -> None:
    vrows = _read_csv(visual_csv)
    arows = _read_csv(audio_csv)
    t = np.array([float(r["time_s"]) for r in vrows])
    width = np.array([float(r["width"]) for r in vrows])
    contrast = np.array([float(r["contrast"]) for r in vrows])
    chord = np.array([float(r["chord"]) for r in arows])
    brightness = np.array([float(r["brightness"]) for r in arows])

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), dpi=120)
    ax = axes[0, 0]
    ax.plot(t, alpha, color="tab:blue", lw=1.2, label="эталон: α-мощность")
    ax2 = ax.twinx()
    ax2.plot(t, width, color="tab:orange", lw=1.2, label="width, px")
    ax.set_title("α (8–13 Гц) → width")
    ax.set_xlabel("с"); ax.set_ylabel("α, мкВ²", color="tab:blue")
    ax2.set_ylabel("width, px", color="tab:orange")

    ax = axes[0, 1]
    ax.plot(t, beta, color="tab:green", lw=1.2)
    ax2 = ax.twinx()
    ax2.plot(t, contrast, color="tab:red", lw=1.2)
    ax.set_title("β (13–30 Гц) → contrast")
    ax.set_xlabel("с"); ax.set_ylabel("β, мкВ²", color="tab:green")
    ax2.set_ylabel("contrast (0–255)", color="tab:red")

    ax = axes[1, 0]
    ax.plot(t, alpha, color="tab:blue", lw=1.2)
    ax2 = ax.twinx()
    ax2.plot(t, chord, color="tab:purple", lw=1.2)
    ax.set_title("α (8–13 Гц) → chord")
    ax.set_xlabel("с"); ax.set_ylabel("α, мкВ²", color="tab:blue")
    ax2.set_ylabel("chord, лин. амплитуда", color="tab:purple")

    ax = axes[1, 1]
    ax.plot(t, beta, color="tab:green", lw=1.2)
    ax2 = ax.twinx()
    ax2.plot(t, brightness, color="tab:brown", lw=1.2)
    ax.set_title("β (13–30 Гц) → brightness")
    ax.set_xlabel("с"); ax.set_ylabel("β, мкВ²", color="tab:green")
    ax2.set_ylabel("brightness, лин. амплитуда", color="tab:brown")

    fig.suptitle(f"Параметры и эталонные полосы — {record_id}", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
