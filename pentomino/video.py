"""Frame I/O over ffmpeg pipes.

The OpenCV build on the target box has no FFmpeg support (``FFMPEG: NO``), so
``cv2.VideoCapture`` cannot open anything.  Decoding and encoding go through
the ``ffmpeg`` binary instead; cv2 is only used for array operations.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int

    def __str__(self):
        return (
            f"{self.width}x{self.height} @ {self.fps:g} fps, "
            f"{self.duration:.2f} s, ~{self.frames} frames"
        )


def has_audio(path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout
    return bool(out.strip())


def probe(path) -> VideoInfo:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    j = json.loads(out)
    st = j["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    duration = float(j["format"]["duration"])
    return VideoInfo(
        width=int(st["width"]),
        height=int(st["height"]),
        fps=fps,
        duration=duration,
        frames=int(round(duration * fps)),
    )


class FrameReader:
    """Yields 8-bit grayscale frames in order until the stream ends."""

    def __init__(self, path, info: VideoInfo | None = None):
        self.info = info or probe(path)
        self._n = self.info.width * self.info.height
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(path),
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            stdout=subprocess.PIPE,
        )

    def __iter__(self):
        while True:
            buf = self._proc.stdout.read(self._n)
            if len(buf) < self._n:
                return
            yield np.frombuffer(buf, np.uint8).reshape(self.info.height, self.info.width)

    def close(self):
        if self._proc.poll() is None:
            self._proc.stdout.close()
            self._proc.kill()
        self._proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FrameWriter:
    """Encodes 8-bit grayscale frames to H.264, optionally muxing an audio track."""

    def __init__(self, path, width, height, fps, crf=18, preset="medium", audio=None):
        self.width, self.height = int(width), int(height)
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "gray",
            "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "-",
        ]
        if audio:
            cmd += ["-i", str(audio)]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p"]
        if audio:
            # -shortest: the source audio and the raw video pipe can disagree by
            # a few ms, which would otherwise leave an audio-only tail.
            cmd += ["-map", "0:v:0", "-map", "1:a:0",
                    "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-movflags", "+faststart", str(path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        if frame.shape != (self.height, self.width):
            raise ValueError(f"frame {frame.shape} != {(self.height, self.width)}")
        self._proc.stdin.write(frame.tobytes())

    def close(self):
        if self._proc.stdin:
            self._proc.stdin.close()
        code = self._proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg encoder exited with {code}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
