#!/usr/bin/env python3
"""Build the complete submission for the two test records.

Run from the project root:
    PYTHONPATH=src ./bin/python src/build_submission.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = None
for _cand in (HERE.parent, *HERE.parents, Path.cwd()):
    if (_cand / "starter.py").exists() and (_cand / "data").is_dir():
        ROOT = _cand
        break
if ROOT is None:
    ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starter import load, rows  # noqa: E402
from neuroart import features, mapping, pipeline, reporting, visual  # noqa: E402

SRC_PACKAGE = ROOT / "src" / "neuroart"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "submission"))
    ap.add_argument("--records", default="", help="comma separated record ids (default: all test)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--skip-pixels", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report_dir = out / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    items = [r for r in rows("art") if r["split"] == args.split]
    if args.records:
        wanted = set(args.records.split(","))
        items = [r for r in items if r["record_id"] in wanted]
    if not items:
        raise SystemExit("no records selected")

    summary = {"split": args.split, "records": {}, "codec_calibration": {
        "width_line_bias_px": visual.WIDTH_LINE_BIAS_PX,
        "contrast_codec_gain": visual.CONTRAST_CODEC_GAIN,
        "contrast_codec_offset": visual.CONTRAST_CODEC_OFFSET,
    }}
    record_models = {}

    for item in items:
        rid = item["record_id"]
        x = load(rid)
        rec_dir = out / rid
        rep = pipeline.process_record(rid, x, rec_dir, verify_pixels=not args.skip_pixels)
        summary["records"][rid] = rep

        # Keep the per-record folder clean: only required deliverables.
        verif = rec_dir / "verification.json"
        if verif.exists():
            shutil.move(str(verif), str(report_dir / f"verification_{rid}.json"))

        alpha, beta = features.band_series(x)
        model = mapping.fit_record_params(alpha, beta)
        record_models[rid] = model["record"]
        reporting.plot_spectrogram(rec_dir / "audio.wav",
                                   report_dir / f"spectrogram_{rid}.png", rid)
        reporting.plot_key_frames(rec_dir / "visual.mp4",
                                  rec_dir / "visual_params.csv",
                                  report_dir / f"frames_{rid}.png", rid)
        reporting.plot_parameter_series(rec_dir / "visual_params.csv",
                                        rec_dir / "audio_params.csv",
                                        alpha, beta,
                                        report_dir / f"parameters_{rid}.png", rid)

    # --- models ---
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    mapping_cfg = {
        "description": "Per-record affine min/max mapping band power -> art parameters",
        "ranges": mapping.asdict(mapping.RANGES),
        "signs": {
            "alpha_to_width": "+",
            "beta_to_contrast": "+",
            "alpha_to_chord": "+",
            "beta_to_brightness": "+",
        },
        "feature_definition": {
            "window": "Hann, 250 samples, periodic (fftbins=True)",
            "hop_samples": features.HOP,
            "alpha_hz": "[8, 13)",
            "beta_hz": "[13, 30]",
            "psd": "one-sided |FFT|^2, band sum * 0.5, mean over 10 channels",
            "grid": "0..29.96 s, step 0.04 s, 750 points, constant edge interpolation",
        },
        "record_affine_coefficients": record_models,
    }
    (models_dir / "mapping.json").write_text(
        json.dumps(mapping_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (models_dir / "record_params.json").write_text(
        json.dumps(record_models, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # also mirror into repository-level models/
    root_models = ROOT / "models"
    root_models.mkdir(parents=True, exist_ok=True)
    for name in ("mapping.json", "record_params.json"):
        shutil.copy2(models_dir / name, root_models / name)

    # --- source code ---
    src_out = out / "src"
    if src_out.exists():
        shutil.rmtree(src_out)
    (src_out).mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC_PACKAGE, src_out / "neuroart",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "src" / "build_submission.py", src_out / "build_submission.py")
    shutil.copy2(ROOT / "starter.py", src_out / "starter.py")

    # --- templates copied into submission ---
    tmpl_out = out / "templates"
    tmpl_out.mkdir(parents=True, exist_ok=True)
    for tmpl in (ROOT / "templates").glob("*.csv"):
        shutil.copy2(tmpl, tmpl_out / tmpl.name)

    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Submission built at", out)


if __name__ == "__main__":
    main()
