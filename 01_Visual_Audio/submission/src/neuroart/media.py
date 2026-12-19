"""ffmpeg helpers built on the bundled imageio-ffmpeg binary."""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 768, 432
FPS = 25
FRAME_BYTES = W * H * 3


def encode_video(frames_iter, out_path: Path, crf: int = 14, preset: str = "medium") -> None:
    """Encode an iterator of RGB24 frame bytes to H.264 yuv420p MP4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-framerate", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frames = 0
    try:
        for buf in frames_iter:
            proc.stdin.write(buf)
            frames += 1
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg video encode failed ({rc}): {stderr}")
    if frames != 750:
        raise RuntimeError(f"expected 750 frames, wrote {frames}")


def mux_audio(video_path: Path, wav_path: Path, out_path: Path,
              bitrate: str = "192k") -> None:
    """Copy H.264 video and add mono 24 kHz AAC audio."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path), "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate,
        "-ar", "24000", "-ac", "1", "-t", "30",
        "-movflags", "+faststart", str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg mux failed: " + res.stderr.decode("utf-8", "replace"))


def probe(path: Path) -> str:
    res = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True,
    )
    return res.stderr


def decode_frames(path: Path):
    """Yield decoded RGB24 frames (768x432x3 uint8) from the video stream."""
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(FRAME_BYTES)
        if len(buf) < FRAME_BYTES:
            break
        yield np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3)
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg frame decode failed: {stderr}")


def decode_audio_pcm16(path: Path, sr: int = 24000) -> np.ndarray:
    """Decode first audio stream to mono float64 in [-1,1)."""
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(sr), "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg audio decode failed: " + res.stderr.decode("utf-8", "replace"))
    pcm = np.frombuffer(res.stdout, dtype="<i2")
    return pcm.astype(np.float64) / 32768.0


def extract_frame_hashes_or_rgb(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    want = set(indices)
    out = {}
    for i, frame in enumerate(decode_frames(path)):
        if i in want:
            out[i] = frame
        if len(out) == len(want):
            break
    return out
