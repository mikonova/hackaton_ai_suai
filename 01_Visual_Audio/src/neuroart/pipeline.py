"""End-to-end record processing pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import audio as audio_mod
from . import features, mapping, measure, media, visual

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_VISUAL_HEADER = ["record_id", "time_s", "width", "contrast"]
TEMPLATE_AUDIO_HEADER = ["record_id", "time_s", "chord", "brightness"]


def write_visual_csv(path: Path, record_id: str, width: np.ndarray,
                     contrast: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = features.reference_grid()
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(TEMPLATE_VISUAL_HEADER)
        for i, t in enumerate(grid):
            w.writerow([record_id, f"{t:.2f}", f"{width[i]:.3f}", f"{contrast[i]:.3f}"])


def write_audio_csv(path: Path, record_id: str, chord: np.ndarray,
                    brightness: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = features.reference_grid()
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(TEMPLATE_AUDIO_HEADER)
        for i, t in enumerate(grid):
            w.writerow([record_id, f"{t:.2f}", f"{chord[i]:.6f}", f"{brightness[i]:.6f}"])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def process_record(record_id: str, x: np.ndarray, out_dir: Path,
                   verify_pixels: bool = True, verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha, beta = features.band_series(x)
    model = mapping.fit_record_params(alpha, beta)
    cols = model["columns"]
    width, contrast = cols["width"], cols["contrast"]
    chord, brightness = cols["chord"], cols["brightness"]

    write_visual_csv(out_dir / "visual_params.csv", record_id, width, contrast)
    write_audio_csv(out_dir / "audio_params.csv", record_id, chord, brightness)

    signal = audio_mod.synthesize(chord, brightness)
    wav_info = audio_mod.write_wav(signal, out_dir / "audio.wav")
    if verbose:
        print(f"[{record_id}] WAV: peak={wav_info['float_peak']:.3f} "
              f"({wav_info['float_peak_dbfs']:.2f} dBFS), clipped={wav_info['pcm_clipped_samples']}")

    frames = visual.frame_iter(width, contrast)
    media.encode_video(frames, out_dir / "visual.mp4")
    if verbose:
        print(f"[{record_id}] encoded visual.mp4")
    media.mux_audio(out_dir / "visual.mp4", out_dir / "audio.wav",
                    out_dir / "neuroart.mp4")
    if verbose:
        print(f"[{record_id}] muxed neuroart.mp4")

    report: dict = {
        "record_id": record_id,
        "csv_vs_own_features": {
            "r_alpha_width": pearson(alpha, width),
            "r_beta_contrast": pearson(beta, contrast),
            "r_alpha_chord": pearson(alpha, chord),
            "r_beta_brightness": pearson(beta, brightness),
        },
        "param_ranges": {
            "width_px": [float(width.min()), float(width.max())],
            "contrast": [float(contrast.min()), float(contrast.max())],
            "chord": [float(chord.min()), float(chord.max())],
            "brightness": [float(brightness.min()), float(brightness.max())],
        },
        "wav": wav_info,
        "audio_wav_diagnostics": measure.audio_diagnostics(out_dir / "audio.wav"),
        "audio_mp4_diagnostics": measure.audio_diagnostics(out_dir / "neuroart.mp4"),
        "audio_spectral_check": measure.spectral_check_audio(
            out_dir / "audio.wav", chord, brightness
        ),
    }

    # Marker frames: check in visual.mp4 and in neuroart.mp4.
    marker_frames = measure.detect_marker_frames(out_dir / "visual.mp4")
    marker_frames_neuro = measure.detect_marker_frames(out_dir / "neuroart.mp4")
    report["marker_frames_visual"] = marker_frames
    report["marker_frames_neuroart"] = marker_frames_neuro
    report["marker_frame_errors"] = [i - e for i, e in zip(marker_frames, visual.MARKER_FRAMES)]

    if verify_pixels:
        if verbose:
            print(f"[{record_id}] measuring decoded pixels (750 frames)...")
        w_meas, c_meas = measure.measure_video(out_dir / "visual.mp4")
        # CSV was rounded to 3 decimals; read it back to compare with pixels.
        report["pixel_measurement"] = {
            "frames": int(len(w_meas)),
            "width_px_mean_declared": float(np.mean(width)),
            "width_px_mean_measured": float(np.mean(w_meas)),
            "width_px_mae": float(np.mean(np.abs(w_meas - width))),
            "width_px_bias": float(np.mean(w_meas - width)),
            "contrast_mean_declared": float(np.mean(contrast)),
            "contrast_mean_measured": float(np.mean(c_meas)),
            "contrast_mae": float(np.mean(np.abs(c_meas - contrast))),
            "contrast_bias": float(np.mean(c_meas - contrast)),
            "r_width_measured_vs_declared": pearson(w_meas, width),
            "r_contrast_measured_vs_declared": pearson(c_meas, contrast),
            "r_width_measured_vs_alpha": pearson(w_meas, alpha),
            "r_contrast_measured_vs_beta": pearson(c_meas, beta),
        }

    with open(out_dir / "verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[{record_id}] done")
    return report
