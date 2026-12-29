"""FFmpeg-backed video IO. Frames are RGB uint8 arrays of shape (N, H, W, 3)."""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import config


def check_disk():
    free = shutil.disk_usage(config.DATA if config.DATA.exists() else Path.home()).free
    if free < config.MIN_FREE_BYTES:
        raise RuntimeError(f"Only {free / 1e9:.1f} GB of disk is free; free some space before rendering.")


def probe(path):
    """Parse `ffmpeg -i` output so ffprobe is not required."""
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    video = re.search(r"Stream #\S+.*?Video:.*?,\s(\d{2,5})x(\d{2,5})[^\n]*", log)
    if not video:
        raise ValueError("Not a readable video file.")
    width, height = int(video[1]), int(video[2])
    rate = re.search(r"([\d.]+) fps", video[0]) or re.search(r"([\d.]+) tbr", video[0])
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", log)
    rotation = re.search(r"rotation of (-?[\d.]+)", log)
    if rotation and abs(int(float(rotation[1]))) in (90, 270):
        width, height = height, width
    return {"width": width, "height": height, "fps": float(rate[1]) if rate else 24.0,
            "duration": int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) if length else 0.0,
            "has_audio": bool(re.search(r"Stream #\S+.*?Audio:", log))}


def has_audio(path):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    return bool(re.search(r"Stream #\S+.*?Audio:", log))


def _even(x):
    return max(2, int(round(x / 2)) * 2)


def ingest(source, destination, start=0.0, seconds=None):
    """Normalise an upload: capped size, fps and length; audio kept."""
    meta = probe(source)
    scale = min(1.0, config.MAX_SIDE / max(meta["width"], meta["height"]))
    width, height = _even(meta["width"] * scale), _even(meta["height"] * scale)
    fps = min(meta["fps"], config.MAX_FPS)
    seconds = min(seconds or config.MAX_SECONDS, config.MAX_SECONDS)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source), "-t", str(seconds),
                    "-vf", f"scale={width}:{height},fps={fps},setsar=1", "-c:v", "libx264", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(destination)], check=True)
    return probe(destination)


def read(path):
    meta = probe(path)
    w, h = meta["width"], meta["height"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def write(path, frames, fps, audio_from=None, crf=17, audio_start=0.0):
    check_disk()
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if audio_from:
        # The video decides the length: short audio is padded with silence, long audio is cut.
        cmd += ["-ss", str(audio_start), "-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-af", "apad",
                "-c:a", "aac", "-t", f"{len(frames) / fps:.6f}"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("FFmpeg failed to encode the video.")
