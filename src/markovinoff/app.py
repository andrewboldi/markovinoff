"""The Markovinoff page and its small API.

    markovinoff                     # opens the page in your browser (YouTube links and uploads)
    markovinoff --port 8000 --no-browser
"""
import argparse
import json
import mimetypes
import os
import socket
import tempfile
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .jobs import MAX_SECONDS, Jobs, youtube_id

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = int(os.environ.get("MARKOVINOFF_MAX_UPLOAD_MB", "500")) * 1_000_000
COMMAND = "uvx --from git+https://github.com/andrewboldi/markovinoff markovinoff"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".3gp", ".ogv", ".wmv", ".flv"}


def create_app(root: Path, youtube: bool = True) -> FastAPI:
    mimetypes.add_type("text/javascript", ".js")  # module scripts need it; Windows' registry may say text/plain
    app = FastAPI(title="Markovinoff", docs_url=None, redoc_url=None, openapi_url=None)
    jobs = Jobs(root, youtube)
    app.state.jobs = jobs

    @app.middleware("http")
    async def limit_upload(request: Request, call_next):
        size = request.headers.get("content-length")
        if request.url.path == "/api/jobs" and size and size.isdigit() and int(size) > MAX_UPLOAD + 1_000_000:
            return JSONResponse({"detail": f"That file is larger than {MAX_UPLOAD // 1_000_000} MB."}, status_code=413)
        return await call_next(request)

    @app.get("/api/info")
    def info():
        return {"youtube": youtube, "max_minutes": round(MAX_SECONDS / 60), "max_upload_mb": MAX_UPLOAD // 1_000_000,
                "command": COMMAND}

    @app.post("/api/jobs")
    async def create(file: UploadFile | None = File(None), url: str | None = Form(None)):
        if file is not None and file.filename:
            job = jobs.new()
            suffix = Path(file.filename).suffix.lower()
            job.src = job.work / ("source" + (suffix if suffix in VIDEO_SUFFIXES else ".video"))
            size = 0
            with open(job.src, "wb") as out:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        out.close()
                        jobs.drop(job)
                        raise HTTPException(413, f"That file is larger than {MAX_UPLOAD // 1_000_000} MB.")
                    out.write(chunk)
        elif url and url.strip():
            vid = youtube_id(url)
            if vid is None:
                raise HTTPException(400, "That doesn't look like a YouTube link.")
            if not youtube:
                raise HTTPException(400, "YouTube blocks downloads from hosted servers like this one, so drop the video "
                                         "file here instead, or run Markovinoff on your own computer.")
            job = jobs.new()
            job.video_id = vid
        else:
            raise HTTPException(400, "Send a video file or a YouTube link.")
        jobs.start(job)
        return {"id": job.id}

    @app.delete("/api/jobs/{jid}")
    def cancel(jid: str):
        if not jobs.cancel(jid):
            raise HTTPException(404, "No such job.")
        return {"ok": True}

    def finished(jid: str, name: str) -> Path:
        job = jobs.get(jid)
        if job is None or job.state != "done" or not (job.work / name).exists():
            raise HTTPException(404, "No such result (results are kept for an hour).")
        return job.work / name

    @app.get("/api/jobs/{jid}")
    def status(jid: str):
        job = jobs.get(jid)
        if job is None:
            raise HTTPException(404, "No such job (results are kept for an hour).")
        return job.public()

    @app.get("/api/jobs/{jid}/video")
    def video(jid: str):
        return FileResponse(finished(jid, "result.mp4"), media_type="video/mp4", filename="markovinoff.mp4",
                            content_disposition_type="inline")

    @app.get("/api/jobs/{jid}/plan")
    def plan(jid: str):
        return FileResponse(finished(jid, "plan.json"), media_type="application/json")

    @app.get("/config.js", include_in_schema=False)
    def config():  # in place of the static config.js, which is the in-browser version's
        return Response(f'export const MODE = "server";\nexport const COMMAND = {json.dumps(COMMAND)};\n',
                        media_type="text/javascript", headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def free_port(host: str, preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            if os.name == "posix":  # as uvicorn binds: through a just-stopped server's TIME_WAIT, never onto a listener
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


def main(argv=None) -> None:
    import uvicorn
    ap = argparse.ArgumentParser(prog="markovinoff", description="Video textures for sound: re-route a performance "
                                 "video along a Markov chain of similar-sounding moments.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page in a browser")
    a = ap.parse_args(argv)
    root = Path(os.environ.get("MARKOVINOFF_HOME") or Path.home() / ".cache" / "markovinoff")
    root.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(root)  # uploads spool here, not in a RAM-backed /tmp
    app = create_app(root / "jobs", youtube=os.environ.get("MARKOVINOFF_YOUTUBE", "1") != "0")
    port = free_port(a.host, a.port)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{port}/"
    print(f"Markovinoff is running at {url}  (press Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(1.2, webbrowser.open, [url]).start()
    uvicorn.run(app, host=a.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
