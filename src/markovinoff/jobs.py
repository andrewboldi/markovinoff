"""Markovinoff jobs: one at a time, in order, each in its own folder, with a gentle time estimate for the page."""
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import engine
from .engine import STAGES, UserError

log = logging.getLogger("markovinoff")
MAX_SECONDS = float(os.environ.get("MARKOVINOFF_MAX_SECONDS", "600"))
KEEP_S = 3600.0
# Expected seconds of work per second of video, per stage (measured on a laptop-class CPU). The estimate starts
# from these and then follows how fast this machine actually goes.
RATE = {"prepare": 0.10, "features": 0.05, "costs": 0.01, "walk": 0.05, "render": 0.30}
LABEL = {"waiting": "waiting for the video before yours", "fetch": "fetching the video", "prepare": "reading the video",
         "features": "listening for every note", "costs": "comparing every moment with every other",
         "walk": "choosing a path", "render": "cutting the new version"}
YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def too_long(seconds: float) -> str:
    """Why a video over the limit is refused, giving its length as m:ss: in whole minutes, 10:19 reads as 10."""
    s = round(seconds)
    return f"That video is {s // 60}:{s % 60:02d} long; Markovinoff takes videos up to {MAX_SECONDS / 60:g} minutes."


def youtube_id(url: str) -> str | None:
    """The video id of a YouTube watch, share, shorts or embed link; None for anything else (so the downloader is
    only ever pointed at YouTube, never at an address someone typed)."""
    s = (url or "").strip()
    if not s or any(c.isspace() for c in s):
        return None
    u = urlparse(s if "://" in s else "https://" + s)
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or host not in YT_HOSTS or u.username or u.password or u.port not in (None, 443, 80):
        return None
    parts = [p for p in u.path.split("/") if p]
    if host.endswith("youtu.be"):
        cand = parts[0] if parts else ""
    elif u.path == "/watch":
        cand = parse_qs(u.query).get("v", [""])[0]
    elif len(parts) >= 2 and parts[0] in ("shorts", "live", "embed", "v"):
        cand = parts[1]
    else:
        return None
    return cand if YT_ID.match(cand) else None


class Canceled(Exception):
    """Raised at a job's next progress report once the person has left it."""


class Job:
    def __init__(self, root: Path):
        self.id = uuid.uuid4().hex[:12]
        self.work = root / self.id
        self.work.mkdir(parents=True)
        self.state, self.stage, self.error = "queued", "waiting", None
        self.created, self.finished = time.time(), None
        self.duration: float | None = None
        self.src: Path | None = None
        self.video_id: str | None = None
        self.t0: dict[str, float] = {}
        self.took: dict[str, float] = {}
        self.frac: dict[str, float] = {}
        self.fetch_eta: float | None = None
        self.ahead = 0
        self.canceled = False

    def report(self, stage: str, frac: float) -> None:
        if self.canceled:
            raise Canceled
        now = time.time()
        if stage != self.stage:
            if self.stage in self.t0 and self.stage not in self.took:
                self.took[self.stage] = now - self.t0[self.stage]
            self.stage = stage
            self.t0.setdefault(stage, now)
        self.frac[stage] = max(self.frac.get(stage, 0.0), min(max(frac, 0.0), 1.0))

    def eta(self) -> float | None:
        """Seconds left: the running stage from its own pace once it has some, the rest from RATE scaled by how
        fast the finished stages went."""
        if self.state != "running" or not self.duration:
            return self.fetch_eta if self.stage == "fetch" else None
        expected = {s: RATE[s] * self.duration for s in STAGES}
        done = [s for s in STAGES if s in self.took]
        exp_done = sum(expected[s] for s in done)
        speed = min(max(sum(self.took[s] for s in done) / exp_done, 0.25), 6.0) if exp_done > 0.3 else 1.0
        left = (self.fetch_eta or 0.0) if self.stage == "fetch" else 0.0
        for s in STAGES:
            if s in self.took:
                continue
            f = self.frac.get(s, 0.0)
            if s == self.stage and f > 0.08 and s in self.t0:
                left += (time.time() - self.t0[s]) * (1 - f) / f
            else:
                left += expected[s] * speed * (1 - f)
        return left

    def progress(self) -> float:
        if self.state == "done":
            return 1.0
        if not self.duration or self.stage in ("waiting", "fetch"):
            return 0.0
        w = {s: RATE[s] for s in STAGES}
        return sum(w[s] * (1.0 if s in self.took else self.frac.get(s, 0.0)) for s in STAGES) / sum(w.values())

    def public(self) -> dict:
        eta = self.eta()
        label = LABEL.get(self.stage, "")
        if self.stage == "waiting":
            label = ("starting" if self.ahead == 0 else label if self.ahead == 1
                     else f"waiting for the {self.ahead} videos before yours")
        return {"id": self.id, "state": self.state, "stage": self.stage, "label": label,
                "progress": round(self.progress(), 4), "eta": None if eta is None else round(eta, 1),
                "ahead": self.ahead, "error": self.error}


class Jobs:
    """The queue, its worker thread, and a cleaner that removes jobs an hour after they finish."""

    def __init__(self, root: Path, youtube: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        for old in self.root.iterdir():  # leftovers from an earlier run
            shutil.rmtree(old, ignore_errors=True)
        self.youtube = youtube
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._cleaner, daemon=True).start()

    def new(self) -> Job:
        job = Job(self.root)
        with self.lock:
            self.jobs[job.id] = job
        return job

    def start(self, job: Job) -> None:
        with self.lock:
            self.order.append(job.id)
            self._renumber()
        self.q.put(job.id)

    def drop(self, job: Job) -> None:
        with self.lock:
            self.jobs.pop(job.id, None)
        shutil.rmtree(job.work, ignore_errors=True)

    def cancel(self, jid: str) -> bool:
        """Stop and remove an unfinished job (a queued one at once, a running one at its next progress report);
        a finished one keeps its result. False if there is no such job."""
        with self.lock:
            job = self.jobs.get(jid)
            if job is None:
                return False
            if job.state in ("done", "error"):
                return True
            job.canceled = True
            queued = job.state == "queued"
            if queued:
                self.jobs.pop(jid, None)
                self._renumber()
        if queued:
            shutil.rmtree(job.work, ignore_errors=True)
        return True

    def get(self, jid: str) -> Job | None:
        with self.lock:
            return self.jobs.get(jid)

    def _renumber(self) -> None:
        waiting = [self.jobs[j] for j in self.order if j in self.jobs and self.jobs[j].state in ("queued", "running")]
        for k, job in enumerate(waiting):
            job.ahead = k

    def _worker(self) -> None:
        while True:
            job = self.get(self.q.get())
            with self.lock:  # cancel() decides queued-or-running under the same lock
                if job is None or job.canceled:
                    continue
                job.state = "running"
            try:
                if job.video_id:
                    job.report("fetch", 0.0)
                    job.src = fetch(job.video_id, job.work, job)
                job.duration = job.duration or engine.probe(str(job.src))["duration"]
                if job.duration > MAX_SECONDS + 1:
                    raise UserError(too_long(job.duration))
                engine.remix(str(job.src), job.work, job.report)
                job.src.unlink(missing_ok=True)
                job.state = "done"
            except Canceled:
                pass
            except UserError as e:
                job.state, job.error = "error", str(e)
            except Exception:  # noqa: BLE001 - shown to the person as a plain apology, logged in full
                log.exception("job %s failed", job.id)
                job.state, job.error = "error", "Something went wrong while making this one. Try another video?"
            job.finished = time.time()
            if job.canceled:
                self.drop(job)
            with self.lock:
                self._renumber()

    def _cleaner(self) -> None:
        while True:
            time.sleep(60)
            now = time.time()
            with self.lock:
                old = [j for j in self.jobs.values() if (j.finished or j.created + 6 * KEEP_S) < now - KEEP_S]
                for j in old:
                    self.jobs.pop(j.id, None)
            for j in old:
                shutil.rmtree(j.work, ignore_errors=True)


def fetch(video_id: str, work: Path, job: Job) -> Path:
    """Download a YouTube video (at most 720 lines) into work/, reporting progress; refuse long videos up front."""
    import yt_dlp

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                job.report("fetch", d.get("downloaded_bytes", 0) / total)
            job.fetch_eta = d.get("eta")

    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, "socket_timeout": 30,
            "outtmpl": str(work / "source.%(ext)s"), "merge_output_format": "mkv", "ffmpeg_location": engine.ffmpeg(),
            "format": "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720]+ba/b[height<=720]/bv*+ba/b",
            "progress_hooks": [hook], "max_filesize": 2_000_000_000}
    try:
        import deno
        opts["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except Exception:  # noqa: BLE001 - fall back to a deno on PATH, if any
        pass
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                raise UserError("Live streams can't be used; try a finished video.")
            dur = float(info.get("duration") or 0)
            if dur > MAX_SECONDS + 1:
                raise UserError(too_long(dur))
            job.duration = dur or None
            ydl.process_info(info)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        if "confirm you" in msg and "bot" in msg:
            raise UserError("YouTube didn't let this server download that video. Download it yourself and drop the "
                            "file here, or run Markovinoff on your own computer.") from e
        if "Private video" in msg or "unavailable" in msg.lower():
            raise UserError("That video isn't available to download (it may be private or removed).") from e
        raise UserError("Couldn't download that video from YouTube.") from e
    files = [p for p in work.iterdir() if p.name.startswith("source.") and not p.name.endswith((".part", ".ytdl"))]
    if not files:
        raise UserError("Couldn't download that video from YouTube.")
    return max(files, key=lambda p: p.stat().st_size)
