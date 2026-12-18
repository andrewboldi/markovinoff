"""Synthetic inputs: a little 'piece' (sections A B A C, so A's two copies give the chain somewhere to jump) and a
video that writes each frame's own number on itself as stripes, so a test can read back which frame it sees."""
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest
import soundfile as sf

FF = imageio_ffmpeg.get_ffmpeg_exe()
A = [60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65, 64, 67, 71, 76]
B = [57, 52, 55, 59, 62, 59, 55, 52, 53, 57, 60, 64, 60, 57, 53, 50]
C = [70, 66, 63, 58, 61, 66, 70, 73, 75, 72, 68, 63, 66, 61, 58, 54]
D = [62, 69, 73, 66, 59, 71, 64, 68, 61, 75, 57, 70, 65, 60, 72, 67]  # shares no passage with A, B or C
A_APART = 16 * 0.35 * 2  # seconds between the two copies of A
BITS, W, H = 10, 640, 360


def piece(sr=48000, ioi=0.35, sections=(A, B, A, C)):
    """Sections A, B, A, C of 16 notes each, unless told otherwise; the second A is a sample-exact copy of the first."""
    t = np.arange(int(1.2 * sr)) / sr
    env = np.exp(-3.0 * t) * (1 - np.exp(-t * 400.0))
    y, s0, step = None, int(0.5 * sr), int(round(ioi * sr))
    notes = []
    for sec in sections:
        for k, m in enumerate(sec):
            notes.append((s0 + k * step, m))
        s0 += len(sec) * step
    y = np.zeros(s0 + int(1.5 * sr))
    for i, m in notes:
        f0 = 440.0 * 2 ** ((m - 69) / 12)
        n = 0.25 * env * sum((0.55 ** h) * np.sin(2 * np.pi * f0 * (h + 1) * t) for h in range(4))
        y[i:i + len(n)] += n
    return y.astype(np.float32), sr


def stripes(n: int) -> np.ndarray:
    """Frame number n as BITS black/white stripes (robust to compression and color-range conversion)."""
    row = np.repeat([255 if (n >> b) & 1 else 0 for b in range(BITS)], W // BITS).astype(np.uint8)
    return np.tile(row, (H, 1))


def read_stripes(frames: np.ndarray) -> np.ndarray:
    s = frames.reshape(len(frames), H, BITS, W // BITS)[:, H // 4:3 * H // 4, :, 8:-8].mean(axis=(1, 3))
    return ((s > 128) * (1 << np.arange(BITS))).sum(1)


def make_video(path, seconds: float, fps: str = "30", size=(W, H), audio=True, sr=48000, sections=(A, B, A, C)) -> None:
    """A stripes video (size other than 640x360 is plain gray) with the synthetic piece as PCM sound."""
    from fractions import Fraction
    n = int(seconds * float(Fraction(fps)))
    w, h = size
    data = b"".join((stripes(k) if (w, h) == (W, H) else np.full((h, w), 128, np.uint8)).tobytes() for k in range(n))
    args = [FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", fps, "-i", "-"]
    if audio:
        y, _ = piece(sr, sections=sections)
        y = np.resize(y, int(seconds * sr))
        wav = str(path) + ".wav"
        sf.write(wav, np.stack([y, y], 1), sr, subtype="PCM_16")
        args += ["-i", wav, "-c:a", "pcm_s16le"]
    args += ["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(args, input=data, check=True)


def decode_gray(path) -> np.ndarray:
    raw = subprocess.run([FF, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


@pytest.fixture
def piece_video(tmp_path):
    """The synthetic piece with stripes, 30 fps, as .mkv."""
    y, sr = piece()
    p = tmp_path / "src.mkv"
    make_video(p, len(y) / sr)
    return p


def ffmpeg_children() -> list:
    """This test process's ffmpeg children, running or not yet reaped (Linux /proc)."""
    from pathlib import Path
    import os
    me, out = os.getpid(), []
    for st in Path("/proc").glob("[0-9]*/stat"):
        try:
            s = st.read_text()
        except OSError:
            continue
        comm, rest = s[s.index("(") + 1:s.rindex(")")], s[s.rindex(")") + 2:].split()
        if int(rest[1]) == me and comm.startswith("ffmpeg"):
            out.append((st.parent.name, comm, rest[0]))
    return out
