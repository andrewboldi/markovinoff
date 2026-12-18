"""Markovinoff's engine: re-route a performance video along a Markov chain of similar-sounding moments.

This is the video textures recipe (Schödl, Szeliski, Salesin & Essa, SIGGRAPH 2000) applied to sound:

  1. prepare   one ffmpeg pass makes a constant-frame-rate working copy (at most 1280x720), the sound as a wav,
               and tiny 64x36 gray frames for the picture's share of the cost;
  2. features  a log constant-Q spectrogram and the note onsets, the only places a cut may happen;
  3. costs     the windowed L2 distance between every pair of onsets, plus 15% from the picture;
  4. walk      the best of many random walks that jump between cheap pairs and end at the real ending;
  5. render    the spliced sound (equal-power crossfades) and the picture cut frame-exactly with it.

report(stage, fraction) is called as the work goes, for a progress display.
"""
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter

SR_A = 22050       # analysis sample rate
HOP = 512          # analysis hop (23.2 ms)
SR_OUT = 48000     # the sound's sample rate in the working copy and the result
VW, VH = 64, 36    # tiny gray frames for the video term
PRE_S = 0.05       # cut this long before the attack, on both sides of a jump
XFADE_MS = 40.0    # equal-power crossfade, centered on the cut
# The roughest jump allowed, as the window cost of the sound alone: a fixed level, so a piece with no close matches gets
# few jumps or none, rather than its least bad. Set 6% above the roughest jump (4252) of a Maple Leaf Rag demo whose
# jumps all sounded seamless; most jumps of a violin demo that sounded rough cost 4778 or more.
MAX_SOUND_COST = 4500.0
STAGES = ("prepare", "features", "costs", "walk", "render")

Report = Callable[[str, float], None]


class UserError(Exception):
    """A problem with the input that the person can fix; its message is shown to them."""


def ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(src: str) -> dict:
    """fps, size, duration and whether there is sound, from ffmpeg's own report."""
    try:
        reader = imageio_ffmpeg.read_frames(str(src))
        meta = next(reader)
        reader.close()
    except (RuntimeError, OSError, StopIteration, KeyError) as e:
        raise UserError("That file doesn't look like a video ffmpeg can read.") from e
    w, h = meta["size"]
    return {"fps": float(meta["fps"]), "w": int(w), "h": int(h), "duration": float(meta.get("duration") or 0.0),
            "audio": bool(meta.get("audio_codec"))}


def working_fps(fps: float) -> int:
    """A whole frame rate near the source's, at most 30 (59.94 becomes 30, 23.976 becomes 24)."""
    if not fps or fps != fps:
        return 30
    r = round(fps)
    while r > 30:
        r = round(r / 2)
    return max(r, 10)


def _run_ffmpeg(args: list, duration: float, report: Report, stage: str) -> None:
    """Run ffmpeg with -progress on stdout, reporting out_time / duration."""
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-nostdin", "-y", *args, "-progress", "pipe:1", "-nostats"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in p.stdout:
            if line.startswith("out_time_us=") and duration > 0:
                try:
                    frac = min(int(line.split("=", 1)[1]) / 1e6 / duration, 1.0)
                except ValueError:
                    continue
                report(stage, frac)
        err = p.stderr.read()
    except BaseException:  # stopped partway (the job was left, or failed): don't leave ffmpeg behind
        p.kill()
        p.wait()
        raise
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err.strip()[-500:]}")


def prepare(src: str, work: Path, report: Report, limit_s: float | None = None) -> dict:
    """The working copy: video.mp4 (constant frame rate, short GOP, no sound), audio.wav (48 kHz stereo) and
    tiny.gray (64x36 gray frames at the same rate), of the first limit_s seconds if the video is longer. cropped_from
    is then the original's length, else None."""
    info = probe(src)
    if not info["audio"]:
        raise UserError("This video has no sound to work with.")
    crop = limit_s is not None and info["duration"] > limit_s + 1
    span = limit_s if crop else info["duration"]
    R = working_fps(info["fps"])
    fc = (f"[0:v]fps={R},scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:"
          f"force_divisible_by=2,format=yuv420p,split=2[v][s];[s]scale={VW}:{VH}:flags=area,format=gray[t]")
    _run_ffmpeg([*(["-t", f"{limit_s:.3f}"] if crop else []), "-i", str(src), "-filter_complex", fc,
                 "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-g", str(R),
                 "-bf", "0", str(work / "video.mp4"),
                 "-map", "[t]", "-f", "rawvideo", str(work / "tiny.gray"),
                 "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(SR_OUT), "-c:a", "pcm_s16le", str(work / "audio.wav")],
                span, report, "prepare")
    out = probe(str(work / "video.mp4"))
    return {"fps": R, "w": out["w"], "h": out["h"], "cropped_from": info["duration"] if crop else None}


# ---------------------------------------------------------------- features


def cqt_db(y: np.ndarray, sr: int, hop: int = HOP) -> np.ndarray:
    """Log-magnitude constant-Q spectrogram, (n_frames, 84) in dB re max, clipped to [-60, 0]."""
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(24), n_bins=84, bins_per_octave=12))
    return np.clip(librosa.amplitude_to_db(C, ref=np.max, top_db=None), -60.0, 0.0).T.astype(np.float32)


def onset_frames(y: np.ndarray, sr: int, hop: int = HOP, delta: float = 0.2) -> np.ndarray:
    """Note onsets as frame indices: peaks of spectral flux, scaled by its 99.5th percentile (so one loud
    click can't hide every real onset), with delta 0.2 to skip the beating between ringing notes."""
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    env = np.minimum(env / max(np.percentile(env, 99.5), 1e-9), 1.0)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, delta=delta, normalize=False,
                                    units="frames")
    return np.unique(on).astype(int)


def attack_times(y: np.ndarray, sr: int, frames: np.ndarray, hop: int = HOP, fine_hop: int = 64,
                 search_s: float = 0.05) -> np.ndarray:
    """Onsets refined to the peak of a fine-hop spectral flux, in seconds."""
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=fine_hop, n_fft=512)
    t_env = np.arange(len(env)) * fine_hop / sr
    out = []
    for f in frames:
        t0 = f * hop / sr
        lo, hi = np.searchsorted(t_env, [t0 - search_s, t0 + search_s])
        out.append(t_env[lo + int(np.argmax(env[lo:hi]))] if hi > lo else t0)
    return np.asarray(out)


def features(work: Path, report: Report) -> dict:
    y, sr = sf.read(str(work / "audio.wav"), dtype="float32", always_2d=True)
    total = len(y) / sr
    if total < 1.0:
        raise UserError("This video's sound is too short to work with.")
    mono = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=SR_A)
    report("features", 0.1)
    F = cqt_db(mono, SR_A)
    report("features", 0.7)
    on = onset_frames(mono, SR_A)
    on_t = attack_times(mono, SR_A, on)
    report("features", 1.0)
    V = np.fromfile(work / "tiny.gray", np.uint8)
    V = V[:len(V) // (VW * VH) * VW * VH].reshape(-1, VH, VW).astype(np.float32) / 255.0
    return {"F": F, "on": on, "on_t": on_t, "total": float(total), "V": V, "y": y.T, "mono": mono}


# ---------------------------------------------------------------- costs


@dataclass(frozen=True)
class Jump:
    """When the playhead reaches onset src, continue from onset dst instead."""
    src: int
    dst: int
    cost: float


@dataclass(frozen=True)
class Segment:
    """A stretch of the source, in seconds, played as is."""
    src_start: float
    src_end: float


def window_cost(F: np.ndarray, on: np.ndarray, past: int = 43, future: int = 43) -> np.ndarray:
    """C[i, j] = sum_k w_k ||F[on_i + k] - F[on_j + k]||^2 / sum_k w_k over k in [-past, future), triangular w:
    video textures' windowed cost, evaluated only at onsets. Pairs whose window leaves the recording get inf."""
    n, on = F.shape[0], np.asarray(on)
    k = np.arange(-past, future)
    w = np.clip(1.0 - np.abs(k + 0.5) / max(past, future), 0.05, None)
    valid = (on - past >= 0) & (on + future <= n)
    idx = on[valid][:, None] + k[None, :]
    X = (F[idx].astype(np.float64) * np.sqrt(w)[None, :, None]).reshape(len(idx), -1)
    sq = np.einsum("ij,ij->i", X, X)
    D = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0) / w.sum()
    np.fill_diagonal(D, 0.0)
    C = np.full((len(on), len(on)), np.inf)
    vi = np.flatnonzero(valid)
    C[np.ix_(vi, vi)] = D
    return C


def video_cost(V: np.ndarray, fps: float, t: np.ndarray, half: int = 3) -> np.ndarray:
    """Mean squared pixel difference over frames [-half, half] around each time t."""
    idx = np.clip(np.round(np.asarray(t) * fps).astype(int)[:, None] + np.arange(-half, half + 1), 0, len(V) - 1)
    X = V[idx].reshape(len(t), -1).astype(np.float64)
    sq = np.einsum("ij,ij->i", X, X)
    return np.maximum(sq[:, None] + sq[None, :] - 2.0 * X @ X.T, 0.0) / X.shape[1]


def combined_cost(feat: dict, fps: float, video_share: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """(C_audio + lam * C_video, C_audio), lam set so the video term's median is video_share of the audio term's."""
    Ca = window_cost(feat["F"], feat["on"])
    if len(Ca) == 0 or len(feat["V"]) == 0:
        return Ca, Ca
    Cv = video_cost(feat["V"], fps, feat["on_t"] - PRE_S)
    fin = np.isfinite(Ca) & ~np.eye(len(Ca), dtype=bool)
    lam = video_share * np.median(Ca[fin]) / max(np.median(Cv[fin]), 1e-12) if fin.any() else 0.0
    return Ca + lam * Cv, Ca


def candidates(C: np.ndarray, on_t: np.ndarray, min_sep_s: float = 4.0, nms_radius: int = 2, max_per_src: int = 4,
               allowed: np.ndarray | None = None) -> list[Jump]:
    """Jumps that are local minima of C, at least min_sep_s apart, and allowed (a boolean matrix; all if None)."""
    on_t = np.asarray(on_t)
    if len(on_t) < 2:
        return []
    M = np.array(C, dtype=np.float64)
    M[np.abs(on_t[:, None] - on_t[None, :]) < min_sep_s] = np.inf
    finite = np.isfinite(M)
    if not finite.any():
        return []
    local = minimum_filter(M, size=2 * nms_radius + 1, mode="constant", cval=np.inf)
    keep = finite & (M <= local) & (True if allowed is None else allowed)
    out = []
    for i in range(len(on_t)):
        js = np.flatnonzero(keep[i])
        for j in js[np.argsort(M[i, js], kind="stable")][:max_per_src]:
            out.append(Jump(i, int(j), float(M[i, j])))
    return out


def loudness_guard(mono: np.ndarray, sr: int, on_t, J: list[Jump], max_db: float = 4.0, win: float = 0.3) -> list[Jump]:
    """Keep jumps whose first win seconds after the cut are within max_db of what the original would have played
    (a sudden level change is easy to hear even when the notes match)."""
    level = {}

    def after(i):
        a = max(int((on_t[i] - PRE_S) * sr), 0)
        x = mono[a:a + int(win * sr)].astype(np.float64)
        return 10 * np.log10(np.mean(x ** 2) + 1e-12) if len(x) else -120.0
    kept = []
    for j in J:
        for i in (j.src, j.dst):
            if i not in level:
                level[i] = after(i)
        if abs(level[j.dst] - level[j.src]) <= max_db:
            kept.append(j)
    return kept


# ---------------------------------------------------------------- walk


def walk(on_t, jumps: list[Jump], total_s: float, target_s: float, seed: int, min_gap_s: float = 4.0,
         ramp_s: float = 4.0, tol: float = 0.12, end_frac: float = 0.75, min_jumps: int = 3,
         wander_band: tuple[float, float] = (0.85, 1.45), bin_s: float = 0.25) -> tuple[list[Segment], list[dict]]:
    """Walk from the start to the real ending at total_s, jumping between candidate cut points.

    After each jump the walk waits min_gap_s plus an exponential time with mean ramp_s, then takes the first cut
    point (PRE_S before an onset) with an allowed destination, drawn with weight
        exp(-cost / sigma) * exp(-|projected - target| / (0.25 * target)) * novelty,
    the lecture's P_ij ~ exp(-C_ij / sigma) times a length control and a novelty term. The control keeps the
    projected length (if the walk never jumped again) within target * wander_band while wandering and within
    target * (1 +- tol) after end_frac * target; once inside that it plays to the ending. Stretches already
    heard twice are not jumped into, and one about to play a fourth time forces a jump.
    """
    rng = np.random.default_rng(seed)
    cut = np.asarray(on_t, dtype=float) - PRE_S
    by_src = defaultdict(list)
    for j in jumps:
        by_src[j.src].append(j)
    srcs = np.array(sorted(by_src, key=lambda i: cut[i]), dtype=int)
    src_cut = cut[srcs]
    sigma = max(float(np.median([j.cost for j in jumps])) if jumps else 1.0, 1e-9)
    lam = 0.25 * target_s
    plays = np.zeros(int(np.ceil(total_s / bin_s)) + 2, dtype=int)

    def bins(a, b):
        return int(np.ceil(a / bin_s - 0.5)), int(np.ceil(b / bin_s - 0.5))

    def mark(a, b):
        i0, i1 = bins(a, b)
        plays[i0:i1] += 1

    def most_played(a, b):
        i0, i1 = bins(a, b)
        return int(plays[i0:max(i1, i0 + 1)].max(initial=0))

    def wait():
        return min_gap_s + min(rng.exponential(ramp_s), 3.0 * ramp_s)

    segs, log = [], []
    seg_start = pos = 0.0
    t_out = last_jump = 0.0
    next_at = wait()
    k = 0
    while k < len(srcs):
        s, c = srcs[k], src_cut[k]
        k += 1
        if c <= pos + 1e-9:
            continue
        mark(pos, c)
        pos = c
        t_c = t_out + (c - seg_start)
        P0 = t_c + (total_s - c)
        if t_c - last_jump < min_gap_s:
            continue
        ending = t_c >= end_frac * target_s and len(log) >= min_jumps
        lo, hi = ((1 - tol) * target_s, (1 + tol) * target_s) if ending else \
            (wander_band[0] * target_s, wander_band[1] * target_s)

        def outside(P):
            return max(lo - P, 0.0, P - hi)

        off = outside(P0)
        if (ending and off == 0.0) or t_c > 2.0 * target_s:
            break
        nxt = src_cut[k] if k < len(srcs) else total_s
        must = (ending and off > 0.0) or most_played(c, nxt) >= 3
        if not must and t_c < next_at:
            continue
        opts = [j for j in by_src[s] if cut[j.dst] >= 0 and most_played(cut[j.dst], cut[j.dst] + min_gap_s) <= 1
                and (outside(P0 + c - cut[j.dst]) == 0.0 or outside(P0 + c - cut[j.dst]) < off)]
        if not opts:
            continue
        w = np.array([np.exp(-j.cost / sigma) * np.exp(-abs(P0 + (c - cut[j.dst]) - target_s) / lam)
                      * np.exp(-most_played(cut[j.dst], cut[j.dst] + min_gap_s)) for j in opts])
        j = opts[rng.choice(len(opts), p=w / w.sum())]
        segs.append(Segment(seg_start, c))
        log.append({"t_out": t_c, "cost": j.cost, "src_from": float(c), "src_to": float(cut[j.dst])})
        seg_start = pos = float(cut[j.dst])
        t_out = last_jump = t_c
        next_at = t_c + wait()
        k = int(np.searchsorted(src_cut, pos + 1e-9))
    mark(pos, total_s)
    segs.append(Segment(seg_start, total_s))
    return segs, log


def score_walk(segs, log, cost_ref: float, total_s: float, target_s: float, jump_every_s: float) -> float:
    """Lower is better: cheap jumps, about one jump per jump_every_s, most of the piece heard, few re-plays."""
    if not log:
        return np.inf
    c = float(np.mean([e["cost"] for e in log])) / cost_ref
    ideal = max(2.0, target_s / jump_every_s)
    grid = np.arange(0.0, total_s, 0.5)
    plays = np.array([sum(s.src_start <= g < s.src_end for s in segs) for g in grid])
    return c + 0.5 * abs(len(log) - ideal) / ideal + 1.0 * (plays == 0).mean() + 2.0 * (plays > 2).mean()


def choose_walk(on_t, J, total_s, target_s, n_seeds, report: Report, jump_every_s: float = 10.0, **walk_kw):
    """The best of n_seeds random walks."""
    if not J:
        return [Segment(0.0, total_s)], []
    cost_ref = float(np.median([j.cost for j in J]))
    best = None
    for seed in range(n_seeds):
        segs, log = walk(on_t, J, total_s, target_s, seed, **walk_kw)
        sc = score_walk(segs, log, cost_ref, total_s, target_s, jump_every_s)
        if best is None or sc < best[0]:
            best = (sc, segs, log)
        if seed % 10 == 9:
            report("walk", (seed + 1) / n_seeds)
    return best[1], best[2]


# ---------------------------------------------------------------- render


def render_audio(y: np.ndarray, sr: int, segs: list[Segment], xfade_ms: float = XFADE_MS) -> np.ndarray:
    """The segments back to back, with equal-power crossfades centered on each joint."""
    def take(a, b):
        out = np.zeros((y.shape[0], b - a), dtype=np.float32)
        lo, hi = max(a, 0), min(b, y.shape[1])
        if hi > lo:
            out[:, lo - a:hi - a] = y[:, lo:hi]
        return out
    idx = [(int(round(s.src_start * sr)), int(round(s.src_end * sr))) for s in segs]
    if len(idx) == 1:
        return take(*idx[0])
    h = int(round(xfade_ms * 1e-3 * sr / 2))
    x = (np.arange(2 * h) + 0.5) / (2 * h)
    fade_in, fade_out = np.sin(np.pi / 2 * x), np.cos(np.pi / 2 * x)
    n_out = sum(b - a for a, b in idx)
    out = np.zeros((y.shape[0], n_out + 2 * h), dtype=np.float32)
    pos = h
    for k, (a, b) in enumerate(idx):
        lead, tail = (h if k > 0 else 0), (h if k < len(idx) - 1 else 0)
        chunk = take(a - lead, b + tail)
        if lead:
            chunk[:, :2 * h] *= fade_in
        if tail:
            chunk[:, -2 * h:] *= fade_out
        out[:, pos - lead: pos - lead + chunk.shape[1]] += chunk
        pos += b - a
    return out[:, h:h + n_out]


def frame_plan(segs: list[Segment], fps: Fraction) -> list[tuple[int, int]]:
    """(first source frame, frame count) per segment: output frame n shows the source frame nearest to where
    the sound is at that moment, so the picture is never more than half a frame off and errors never add up."""
    f = float(fps)
    plan, T = [], 0.0
    for s in segs:
        n0, n1 = round(T * f), round((T + s.src_end - s.src_start) * f)
        plan.append((n0 + round((s.src_start - T) * f), n1 - n0))
        T += s.src_end - s.src_start
    return plan


def band_plan(plan: list[tuple[int, int]], log: list[dict], fps: int, total_s: float) -> dict:
    """What the page's band needs, timed by the frame plan: segment k plays source frames m0_k... and jump k
    takes effect on the output frame where the picture cuts."""
    segments, jumps, n = [], [], 0
    for k, (m0, cnt) in enumerate(plan):
        if k:
            jumps.append({"t_out": n / fps, "src_from": log[k - 1]["src_from"], "src_to": log[k - 1]["src_to"]})
        segments.append({"src_start": m0 / fps, "src_end": (m0 + cnt) / fps})
        n += cnt
    return {"total": total_s, "length": n / fps, "fps": fps, "segments": segments, "jumps": jumps}


def render_video(work: Path, plan: list[tuple[int, int]], fps: int, w: int, h: int, report: Report) -> None:
    """Decode each planned run of the working copy (seeking half a frame before its first frame, so the first
    frame returned is exactly that frame) and pipe the frames, in order, into one encoder with the sound."""
    frame_bytes = w * h * 3 // 2
    total = sum(n for _, n in plan)
    enc = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-i", str(work / "result.wav"), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(work / "result.mp4")],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sent, last, dec = 0, None, None
    try:
        runs = [(m0, n) for m0, n in plan if n > 0]
        for i, (m0, n) in enumerate(runs):
            dec = subprocess.Popen([ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max((m0 - 0.5) / fps, 0.0):.6f}",
                                    "-i", str(work / "video.mp4"), "-frames:v", str(n), "-vf", "setpts=N/FRAME_RATE/TB",
                                    "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            got = 0
            while got < n:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                enc.stdin.write(buf)
                last, got, sent = buf, got + 1, sent + 1
                if sent % 25 == 0:
                    report("render", sent / total)
            dec.stdout.close()
            dec.wait()
            if got < n and (last is None or i < len(runs) - 1 and n - got > 2):
                raise RuntimeError(f"the decoder returned {got} of {n} frames from frame {m0}")
            for _ in range(n - got):  # the last run may outlast the source's last frame by a frame or two
                enc.stdin.write(last)
                sent += 1
    except BaseException:  # stopped partway: the decoder would block forever on its full pipe
        for proc in (dec, enc):
            if proc is not None:
                proc.kill()
                proc.wait()
        raise
    enc.stdin.close()
    err = enc.stderr.read().decode(errors="replace")
    if enc.wait() != 0:
        raise RuntimeError(f"encoding failed: {err.strip()[-500:]}")
    report("render", 1.0)


def remix(src: str, work: Path, report: Report = lambda stage, frac: None, target_s: float | None = None,
          jump_every_s: float = 30.0, n_seeds: int = 120, limit_s: float | None = None) -> dict:
    """The whole recipe: src -> work/result.mp4, plus the band's plan (also saved as work/plan.json). The walk
    aims at 1.2 times the original's length unless told otherwise: room for a jump back even in a short clip."""
    work = Path(work)
    vid = prepare(src, work, report, limit_s)
    report("prepare", 1.0)
    feat = features(work, report)
    total = feat["total"]
    C, Ca = combined_cost(feat, vid["fps"])
    J = candidates(C, feat["on_t"], min_sep_s=min(4.0, total / 4), allowed=Ca <= MAX_SOUND_COST)
    J = [j for j in J if feat["on_t"][j.src] - PRE_S >= 0 and feat["on_t"][j.dst] - PRE_S >= 0]
    J = loudness_guard(feat["mono"], SR_A, feat["on_t"], J)
    report("costs", 1.0)
    segs, log = choose_walk(feat["on_t"], J, total, target_s or 1.2 * total, n_seeds, report, jump_every_s,
                            min_gap_s=min(8.0, total / 6), ramp_s=min(8.0, total / 6))
    report("walk", 1.0)
    sf.write(str(work / "result.wav"), render_audio(feat["y"], SR_OUT, segs).T, SR_OUT, subtype="PCM_16")
    plan = frame_plan(segs, Fraction(vid["fps"]))
    render_video(work, plan, vid["fps"], vid["w"], vid["h"], report)
    band = band_plan(plan, log, vid["fps"], total)
    band["cropped_from"] = vid["cropped_from"]
    (work / "plan.json").write_text(json.dumps(band))
    for name in ("video.mp4", "tiny.gray", "audio.wav", "result.wav"):
        (work / name).unlink(missing_ok=True)
    return band
