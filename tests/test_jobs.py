import time

import pytest

from markovinoff import jobs
from markovinoff.jobs import RATE, Job, youtube_id


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=AA46yII2LA8", "youtube.com/watch?v=AA46yII2LA8&t=42s",
    "https://youtu.be/AA46yII2LA8?si=xyz", "https://m.youtube.com/watch?v=AA46yII2LA8",
    "https://www.youtube.com/shorts/AA46yII2LA8", "https://music.youtube.com/watch?v=AA46yII2LA8",
    "  https://youtu.be/AA46yII2LA8  ",
])
def test_youtube_links_give_their_video_id(url):
    assert youtube_id(url) == "AA46yII2LA8"


@pytest.mark.parametrize("url", [
    "", "AA46yII2LA8", "https://vimeo.com/123", "https://youtube.com.evil.example/watch?v=AA46yII2LA8",
    "https://evil.example/?u=https://youtu.be/AA46yII2LA8", "http://169.254.169.254/latest/meta-data",
    "file:///etc/passwd", "https://user:pw@youtube.com/watch?v=AA46yII2LA8", "https://www.youtube.com:8080/watch?v=AA46yII2LA8",
    "https://www.youtube.com/watch?v=short", "https://www.youtube.com/playlist?list=PLe5She3tGv50",
    "https://youtu.be/AA46yII2LA8 rm -rf /",
])
def test_anything_else_is_not_a_youtube_link(url):
    """The downloader is only ever pointed at YouTube: never at another site or a local or internal address."""
    assert youtube_id(url) is None


def _running(tmp_path, duration=100.0):
    job = Job(tmp_path)
    job.state, job.duration = "running", duration
    return job


def test_estimate_starts_from_the_expected_rates(tmp_path):
    job = _running(tmp_path)
    job.report("prepare", 0.0)
    assert job.eta() == pytest.approx(sum(RATE.values()) * 100.0, rel=0.01)


def test_estimate_follows_this_machines_speed(tmp_path):
    """Once a stage has finished at twice the expected time, the rest is expected to take twice as long too."""
    job = _running(tmp_path)
    job.report("prepare", 0.0)
    job.t0["prepare"] -= 2 * RATE["prepare"] * 100.0  # prepare took twice its expected time
    job.report("features", 0.0)
    rest = sum(RATE[s] for s in ("features", "costs", "walk", "render")) * 100.0
    assert job.eta() == pytest.approx(2 * rest, rel=0.02)


def test_download_time_counts_only_while_downloading(tmp_path):
    job = _running(tmp_path)
    job.report("fetch", 0.5)
    job.fetch_eta = 30.0
    during = job.eta()
    job.report("prepare", 0.0)
    assert during == pytest.approx(30.0 + sum(RATE.values()) * 100.0, rel=0.01)
    assert job.eta() == pytest.approx(sum(RATE.values()) * 100.0, rel=0.01)


def test_progress_only_moves_forward_within_a_stage(tmp_path):
    job = _running(tmp_path)
    job.report("render", 0.6)
    job.report("render", 0.4)  # a late, out-of-order report
    assert job.frac["render"] == 0.6
    time.sleep(0.01)
    assert 0 < job.progress() < 1


def test_a_canceled_job_stops_at_its_next_progress_report(tmp_path):
    from markovinoff.jobs import Canceled, Job
    job = Job(tmp_path)
    job.report("features", 0.2)
    job.canceled = True
    with pytest.raises(Canceled):
        job.report("features", 0.5)


def test_the_waiting_label_says_how_many_videos_are_ahead(tmp_path):
    from markovinoff.jobs import Job
    job = Job(tmp_path)
    assert job.public()["label"] == "starting"  # queued, but next in line: the worker is about to take it
    job.ahead = 1
    assert job.public()["label"] == "waiting for the video before yours"
    job.ahead = 3
    assert job.public()["label"] == "waiting for the 3 videos before yours"
    job.report("prepare", 0.1)
    assert job.public()["label"] == "reading the video"


def test_a_long_youtube_video_is_fetched_not_refused(tmp_path, monkeypatch):
    """A link to a video over the limit is not refused: only its first MAX_SECONDS are downloaded, and the waiting
    estimate counts only that part."""
    import yt_dlp

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def extract_info(self, url, download=False):
            return {"duration": 3 * jobs.MAX_SECONDS, "live_status": "not_live"}
        def process_info(self, info):
            fetched.append((info.get("section_start"), info.get("section_end")))
            (tmp_path / "source.mkv").write_bytes(b"video")
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    fetched = []
    job = jobs.Job(tmp_path)
    assert jobs.fetch("dQw4w9WgXcQ", tmp_path, job) == tmp_path / "source.mkv"
    assert job.duration == jobs.MAX_SECONDS
    assert fetched == [(0, jobs.MAX_SECONDS)], "only the part that will be used is downloaded"
