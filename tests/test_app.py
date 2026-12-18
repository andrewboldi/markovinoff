import json
import os
import socket
import time

import pytest
from conftest import ffmpeg_children, make_video
from fastapi.testclient import TestClient

from markovinoff import app as appmod


@pytest.fixture
def client(tmp_path):
    with TestClient(appmod.create_app(tmp_path / "jobs", youtube=False)) as c:
        yield c


def wait_done(c, jid, limit=180):
    t0 = time.time()
    while time.time() - t0 < limit:
        s = c.get(f"/api/jobs/{jid}").json()
        if s["state"] in ("done", "error"):
            return s
        time.sleep(0.3)
    raise AssertionError("job did not finish")


def test_an_upload_comes_back_as_a_video_and_a_plan(client, piece_video):
    r = client.post("/api/jobs", files={"file": ("piece.mkv", piece_video.read_bytes(), "video/x-matroska")})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    s = wait_done(client, jid)
    assert s["state"] == "done", s
    assert s["progress"] == 1.0
    plan = client.get(f"/api/jobs/{jid}/plan").json()
    assert set(plan) >= {"total", "length", "fps", "segments", "jumps"}
    assert plan["jumps"], "the synthetic piece repeats a section, so there is something to jump between"
    v = client.get(f"/api/jobs/{jid}/video")
    assert v.status_code == 200 and v.headers["content-type"] == "video/mp4"
    assert v.content[4:8] == b"ftyp"
    part = client.get(f"/api/jobs/{jid}/video", headers={"Range": "bytes=0-99"})  # browsers seek with ranges
    assert part.status_code == 206 and len(part.content) == 100


def test_a_finished_job_keeps_only_its_result(client, piece_video):
    jid = client.post("/api/jobs", files={"file": ("piece.mkv", piece_video.read_bytes())}).json()["id"]
    assert wait_done(client, jid)["state"] == "done"
    work = client.app.state.jobs.get(jid).work
    assert sorted(p.name for p in work.iterdir()) == ["plan.json", "result.mp4"]


def test_a_video_without_sound_is_a_plain_error(client, tmp_path):
    make_video(tmp_path / "mute.mkv", 4.0, audio=False)
    jid = client.post("/api/jobs", files={"file": ("mute.mkv", (tmp_path / "mute.mkv").read_bytes())}).json()["id"]
    s = wait_done(client, jid)
    assert s["state"] == "error" and "no sound" in s["error"]


def test_youtube_links_are_refused_when_youtube_is_off(client):
    r = client.post("/api/jobs", data={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert r.status_code == 400 and "drop the video file here" in r.json()["detail"]
    assert not any(client.app.state.jobs.root.iterdir())


def test_a_link_that_is_not_youtube_is_refused(tmp_path):
    with TestClient(appmod.create_app(tmp_path / "jobs", youtube=True)) as c:
        r = c.post("/api/jobs", data={"url": "http://169.254.169.254/latest/meta-data"})
        assert r.status_code == 400 and "YouTube link" in r.json()["detail"]
        assert not any(c.app.state.jobs.root.iterdir())


def test_a_request_with_neither_file_nor_link_is_refused(client):
    assert client.post("/api/jobs").status_code == 400
    assert client.post("/api/jobs", data={"url": "  "}).status_code == 400


def test_a_file_over_the_limit_is_refused_while_streaming(client, monkeypatch):
    monkeypatch.setattr(appmod, "MAX_UPLOAD", 100_000)
    r = client.post("/api/jobs", files={"file": ("big.mp4", b"\0" * 300_000, "video/mp4")})
    assert r.status_code == 413 and "larger than" in r.json()["detail"]
    assert not any(client.app.state.jobs.root.iterdir()), "the partial upload is removed"


def test_a_file_over_the_limit_is_refused_by_its_declared_size(client, monkeypatch):
    monkeypatch.setattr(appmod, "MAX_UPLOAD", 100_000)
    made = []
    new = client.app.state.jobs.new
    monkeypatch.setattr(client.app.state.jobs, "new", lambda: made.append(1) or new())
    r = client.post("/api/jobs", files={"file": ("big.mp4", b"\0" * 1_300_000, "video/mp4")})
    assert r.status_code == 413
    assert not made, "refused from its Content-Length, before any of it is read"


def test_unknown_or_unfinished_jobs_have_no_result(client, piece_video):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/video").status_code == 404
    jid = client.post("/api/jobs", files={"file": ("piece.mkv", piece_video.read_bytes())}).json()["id"]
    assert client.get(f"/api/jobs/{jid}/video").status_code == 404  # not done yet: it takes seconds
    assert client.get(f"/api/jobs/{jid}/plan").status_code == 404
    wait_done(client, jid)  # let it finish before its folder goes away


def test_info_tells_the_page_what_this_server_can_do(client):
    i = client.get("/api/info").json()
    assert i["youtube"] is False and i["max_minutes"] == 10 and i["max_upload_mb"] == 500
    assert i["command"].startswith("uvx ")


def test_the_page_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "<title>Markovinoff</title>" in page.text
    for path in ("/app.js", "/style.css", "/fonts/texgyrepagella-regular.otf", "/fonts/GUST-FONT-LICENSE.txt"):
        assert client.get(path).status_code == 200, path


def test_free_port_moves_on_when_the_preferred_one_is_taken():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        taken = s.getsockname()[1]
        port = appmod.free_port("127.0.0.1", taken)
    assert port != taken and port > 0


def test_a_result_still_being_written_is_not_served(client):
    job = client.app.state.jobs.new()
    job.state, job.stage = "running", "render"
    (job.work / "result.mp4").write_bytes(b"half a video")  # the encoder writes it as it goes
    (job.work / "plan.json").write_text("{}")
    assert client.get(f"/api/jobs/{job.id}/video").status_code == 404
    assert client.get(f"/api/jobs/{job.id}/plan").status_code == 404


def test_leaving_a_running_job_stops_it_and_frees_the_queue(client, piece_video):
    data = piece_video.read_bytes()
    first = client.post("/api/jobs", files={"file": ("a.mkv", data)}).json()["id"]
    second = client.post("/api/jobs", files={"file": ("b.mkv", data)}).json()["id"]
    t0 = time.time()
    while client.get(f"/api/jobs/{first}").json()["state"] != "running" and time.time() - t0 < 30:
        time.sleep(0.05)
    assert client.get(f"/api/jobs/{second}").json()["ahead"] == 1
    assert client.delete(f"/api/jobs/{first}").status_code == 200
    assert wait_done(client, second)["state"] == "done"
    assert client.get(f"/api/jobs/{first}").status_code == 404
    assert not (client.app.state.jobs.root / first).exists()
    assert ffmpeg_children() == []


def test_leaving_a_queued_job_removes_it_before_it_starts(client, piece_video):
    data = piece_video.read_bytes()
    first = client.post("/api/jobs", files={"file": ("a.mkv", data)}).json()["id"]
    second = client.post("/api/jobs", files={"file": ("b.mkv", data)}).json()["id"]
    assert client.delete(f"/api/jobs/{second}").status_code == 200
    assert client.get(f"/api/jobs/{second}").status_code == 404
    assert not (client.app.state.jobs.root / second).exists()
    assert wait_done(client, first)["state"] == "done"


def test_leaving_a_finished_job_keeps_its_result(client, piece_video):
    jid = client.post("/api/jobs", files={"file": ("a.mkv", piece_video.read_bytes())}).json()["id"]
    assert wait_done(client, jid)["state"] == "done"
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    assert client.get(f"/api/jobs/{jid}/video").status_code == 200
    assert client.delete("/api/jobs/nope").status_code == 404


def test_the_local_server_tells_the_page_it_is_the_server(client):
    r = client.get("/config.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert 'export const MODE = "server";' in r.text
    assert f"export const COMMAND = {json.dumps(appmod.COMMAND)};" in r.text


def test_the_static_page_alone_is_the_browser_version_with_the_same_command():
    js = (appmod.STATIC / "config.js").read_text()
    assert 'export const MODE = "browser";' in js
    assert f"export const COMMAND = {json.dumps(appmod.COMMAND)};" in js


@pytest.mark.skipif(os.name != "posix", reason="TIME_WAIT reuse is the POSIX meaning of SO_REUSEADDR")
def test_restarting_soon_after_keeps_the_same_port():
    """A server just stopped leaves its connections in TIME_WAIT for a minute; uvicorn binds through that, so the
    port check must too, or a quick restart lands on a random port."""
    lst = socket.socket()
    lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lst.bind(("127.0.0.1", 0))
    lst.listen()
    port = lst.getsockname()[1]
    cli = socket.create_connection(("127.0.0.1", port))
    conn, _ = lst.accept()
    conn.close()  # the server side closes first, so its end waits in TIME_WAIT
    time.sleep(0.05)
    cli.close()
    lst.close()
    assert appmod.free_port("127.0.0.1", port) == port


def test_scripts_are_javascript_even_where_the_system_says_text(tmp_path, monkeypatch):
    """The page's scripts are modules, which browsers refuse unless served as JavaScript, and Python takes .js's
    type from the Windows registry, where some machines say text/plain."""
    import mimetypes
    mimetypes.guess_type("x.js")  # loads the database; types_map is then the very dict guess_type reads
    monkeypatch.setitem(mimetypes.types_map, ".js", "text/plain")  # what such a registry entry does
    assert mimetypes.guess_type("x.js")[0] == "text/plain"  # the simulation took
    with TestClient(appmod.create_app(tmp_path / "jobs", youtube=False)) as c:
        for path in ("/app.js", "/player.js", "/engine/worker.js"):
            kind = c.get(path).headers["content-type"].split(";")[0]
            assert kind in ("text/javascript", "application/javascript"), (path, kind)


def test_an_upload_over_the_limit_is_made_from_its_beginning(client, tmp_path, monkeypatch):
    """A video over the length limit is not refused: Markovinoff uses its first MAX_SECONDS, and the plan says how
    long the original was, so the page can say so."""
    from markovinoff import jobs as jobsmod
    monkeypatch.setattr(jobsmod, "MAX_SECONDS", 20.0)
    make_video(tmp_path / "long.mkv", 26.0, fps="10")
    jid = client.post("/api/jobs", files={"file": ("long.mkv", (tmp_path / "long.mkv").read_bytes())}).json()["id"]
    s = wait_done(client, jid)
    assert s["state"] == "done", s
    plan = client.get(f"/api/jobs/{jid}/plan").json()
    assert plan["total"] == pytest.approx(20.0, abs=0.15) and plan["cropped_from"] == pytest.approx(26.0, abs=0.15)
    assert all(seg["src_end"] <= plan["total"] + 1e-9 for seg in plan["segments"])
