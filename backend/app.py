"""ReelToText public backend.

Downloads public video audio with yt-dlp (or accepts an upload), extracts
compact MP3 audio with ffmpeg, and transcribes with timestamps.

Transcription providers, in order:
  1. Groq Whisper API (env GROQ_API_KEY) - free tier, fast, best quality.
  2. Local faster-whisper (if installed) - no key needed, needs real CPU/RAM
     (e.g. an Oracle Always Free VM). Model via env WHISPER_MODEL (default base).

Jobs are kept in memory; the frontend polls for progress. History lives in
the visitor's browser (localStorage), so no database is needed.
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_CHAT_MODEL = os.environ.get("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
MAX_DURATION_SEC = int(os.environ.get("MAX_DURATION_SEC", "1800"))  # 30 min
MAX_JOBS_PER_IP_HOUR = int(os.environ.get("MAX_JOBS_PER_IP_HOUR", "10"))
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app = FastAPI(title="ReelToText API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=2)
ip_hits: dict[str, deque] = defaultdict(deque)

SUPPORTED_HOSTS = (
    "instagram.com", "youtube.com", "youtu.be", "tiktok.com",
    "facebook.com", "fb.watch", "fb.com",
)


def rate_limit(request: Request):
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown")
    now = time.time()
    hits = ip_hits[ip]
    while hits and hits[0] < now - 3600:
        hits.popleft()
    if len(hits) >= MAX_JOBS_PER_IP_HOUR:
        raise HTTPException(429, "Too many videos from your connection this hour. Please try again later.")
    hits.append(now)


def set_job(job_id: str, **fields):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(fields, updated_at=time.time())


def new_job(source: str) -> str:
    job_id = uuid.uuid4().hex[:16]
    with jobs_lock:
        # keep memory bounded: drop finished jobs older than 2 hours
        cutoff = time.time() - 7200
        for old in [k for k, v in jobs.items() if v["updated_at"] < cutoff]:
            del jobs[old]
        active = sum(1 for v in jobs.values() if v["status"] in ("queued", "working"))
        if active >= 12:
            raise HTTPException(503, "The free server is busy right now. Please try again in a few minutes.")
        jobs[job_id] = {
            "id": job_id, "status": "queued", "stage": "Queued", "percent": 2,
            "source": source, "title": None, "author": None, "thumbnail": None,
            "duration": None, "language": None, "segments": [], "text": None,
            "error": None, "created_at": time.time(), "updated_at": time.time(),
        }
    return job_id


def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def friendly_download_error(stderr: str) -> str:
    s = stderr.lower()
    if any(k in s for k in ("private", "login", "log in", "sign in", "cookies", "age")):
        return ("This video looks private or login-only, so it can't be fetched from a link. "
                "Download the video and use the Upload tab instead.")
    if any(k in s for k in ("not available", "unavailable", "removed", "404")):
        return "This video is unavailable or was removed. Check the link, or use the Upload tab."
    if any(k in s for k in ("429", "too many requests", "rate", "blocked", "captcha", "bot")):
        return ("The platform is blocking downloads from this server right now. "
                "Please wait a bit, or download the video and use the Upload tab.")
    return ("Couldn't fetch this video from the link. It may be private or blocked — "
            "download the video and use the Upload tab instead.")


def extract_audio(src: str, workdir: str) -> str:
    """Any media file -> compact 16kHz mono MP3 (64kbps). ~0.48MB per minute."""
    out = os.path.join(workdir, "audio.mp3")
    r = run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
             "-b:a", "64k", out], timeout=900)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("Couldn't read audio from this file. Try another video file (MP4/MOV/WebM).")
    return out


def probe_duration(path: str) -> float | None:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path], timeout=60)
    try:
        return float(r.stdout.strip())
    except (ValueError, AttributeError):
        return None


def split_audio(mp3: str, workdir: str, chunk_sec: int = 600) -> list[str]:
    """Split into <=10-min chunks so each Groq upload stays well under 25MB."""
    pattern = os.path.join(workdir, "chunk_%03d.mp3")
    r = run(["ffmpeg", "-y", "-i", mp3, "-f", "segment", "-segment_time", str(chunk_sec),
             "-c", "copy", pattern], timeout=300)
    chunks = sorted(os.path.join(workdir, f) for f in os.listdir(workdir)
                    if f.startswith("chunk_") and f.endswith(".mp3"))
    return chunks if chunks else [mp3]


def transcribe_groq(mp3: str, workdir: str, language: str | None, job_id: str):
    chunks = split_audio(mp3, workdir)
    segments, texts, detected = [], [], None
    offset = 0.0
    for i, chunk in enumerate(chunks):
        set_job(job_id, percent=55 + int(40 * i / len(chunks)),
                stage=f"Transcribing ({i + 1}/{len(chunks)})" if len(chunks) > 1 else "Transcribing")
        data = {"model": GROQ_MODEL, "response_format": "verbose_json",
                "timestamp_granularities[]": "segment"}
        if language:
            data["language"] = language
        with open(chunk, "rb") as fh:
            resp = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                data=data, files={"file": (os.path.basename(chunk), fh, "audio/mpeg")},
                timeout=600)
        if resp.status_code == 429:
            raise RuntimeError("Today's free transcription quota is used up. Please try again tomorrow.")
        if resp.status_code != 200:
            raise RuntimeError("The transcription service returned an error. Please try again.")
        body = resp.json()
        detected = detected or body.get("language")
        texts.append((body.get("text") or "").strip())
        for seg in body.get("segments") or []:
            segments.append({"start": round(seg["start"] + offset, 2),
                             "end": round(seg["end"] + offset, 2),
                             "text": seg["text"].strip()})
        offset += probe_duration(chunk) or 600
        set_job(job_id, segments=segments)
    return " ".join(t for t in texts if t), segments, detected


_local_model = None


def transcribe_local(mp3: str, language: str | None, job_id: str):
    global _local_model
    from faster_whisper import WhisperModel  # optional dependency
    if _local_model is None:
        set_job(job_id, stage="Loading speech model (first time only)", percent=50)
        _local_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    seg_iter, info = _local_model.transcribe(mp3, language=language, vad_filter=True)
    segments, texts = [], []
    total = info.duration or 1
    for seg in seg_iter:
        segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2),
                         "text": seg.text.strip()})
        texts.append(seg.text.strip())
        set_job(job_id, segments=segments,
                percent=min(95, 55 + int(40 * seg.end / total)), stage="Transcribing")
    return " ".join(texts), segments, info.language


def process(job_id: str, kind: str, payload: str, language: str | None, filename: str | None = None):
    workdir = tempfile.mkdtemp(prefix="reeltotext-")
    try:
        set_job(job_id, status="working", stage="Fetching the video", percent=10)
        if kind == "url":
            out_tmpl = os.path.join(workdir, "media.%(ext)s")
            extra = os.environ.get("YTDLP_EXTRA_ARGS", "").split()
            r = run(["yt-dlp", "--no-playlist", "--max-filesize", f"{MAX_UPLOAD_MB}M",
                     "-f", "bestaudio/best", "--write-info-json", *extra,
                     "-o", out_tmpl, payload], timeout=900)
            media = next((os.path.join(workdir, f) for f in os.listdir(workdir)
                          if f.startswith("media.") and not f.endswith(".info.json")), None)
            info_file = next((os.path.join(workdir, f) for f in os.listdir(workdir)
                              if f.endswith(".info.json")), None)
            if info_file:
                import json
                with open(info_file) as fh:
                    info = json.load(fh)
                set_job(job_id, title=info.get("title"),
                        author=info.get("uploader") or info.get("channel"),
                        thumbnail=info.get("thumbnail"), duration=info.get("duration"))
            if r.returncode != 0 or not media:
                raise RuntimeError(friendly_download_error(r.stderr or ""))
            src = media
        else:
            src = payload  # uploaded file already saved in its own temp dir
            set_job(job_id, title=filename)

        set_job(job_id, stage="Extracting audio", percent=35)
        mp3 = extract_audio(src, workdir)
        duration = probe_duration(mp3)
        if duration and duration > MAX_DURATION_SEC:
            raise RuntimeError(
                f"This video is {int(duration // 60)} minutes long. The free version "
                f"handles up to {MAX_DURATION_SEC // 60} minutes per video.")
        set_job(job_id, duration=duration, stage="Transcribing", percent=55)

        if GROQ_API_KEY:
            text, segments, detected = transcribe_groq(mp3, workdir, language, job_id)
        else:
            try:
                text, segments, detected = transcribe_local(mp3, language, job_id)
            except ImportError:
                raise RuntimeError("Transcription is not configured on this server yet.")
        if not text:
            raise RuntimeError("No speech was found in this video.")
        set_job(job_id, status="done", stage="Done", percent=100,
                text=text, segments=segments, language=detected)
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the user
        set_job(job_id, status="failed", stage="Failed", error=str(exc))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if kind == "upload":
            shutil.rmtree(os.path.dirname(payload), ignore_errors=True)


class JobRequest(BaseModel):
    url: str
    language: str | None = None


@app.get("/api/health")
def health():
    return {"ok": True, "provider": "groq" if GROQ_API_KEY else "local",
            "max_upload_mb": MAX_UPLOAD_MB, "max_duration_min": MAX_DURATION_SEC // 60}


@app.post("/api/jobs")
def create_job(req: JobRequest, request: Request):
    rate_limit(request)
    url = req.url.strip()
    m = re.search(r"https?://[^\s]+", url)
    if m:
        url = m.group(0)
    host = re.sub(r"^https?://(www\.|m\.)?", "", url).split("/")[0].lower()
    if not any(host == h or host.endswith("." + h) for h in SUPPORTED_HOSTS):
        raise HTTPException(400, "Paste a public Instagram, YouTube, TikTok or Facebook video link.")
    job_id = new_job(url)
    executor.submit(process, job_id, "url", url, req.language or None)
    return {"id": job_id}


@app.post("/api/jobs/upload")
async def create_upload_job(request: Request, file: UploadFile = File(...),
                            language: str = Form("")):
    rate_limit(request)
    tmpdir = tempfile.mkdtemp(prefix="reeltotext-upload-")
    ext = os.path.splitext(file.filename or "video.mp4")[1][:10] or ".mp4"
    path = os.path.join(tmpdir, "upload" + ext)
    size = 0
    with open(path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                shutil.rmtree(tmpdir, ignore_errors=True)
                raise HTTPException(413, f"File is too large. The free version accepts up to {MAX_UPLOAD_MB}MB.")
            out.write(chunk)
    job_id = new_job("upload")
    executor.submit(process, job_id, "upload", path, language or None, file.filename)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found (the free server may have restarted). Please try again.")
    return job


class TextRequest(BaseModel):
    text: str
    target_language: str | None = None


def groq_chat(system: str, user: str) -> str:
    if not GROQ_API_KEY:
        raise HTTPException(503, "AI summary/translate needs the free Groq key configured on the server.")
    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": GROQ_CHAT_MODEL, "temperature": 0.4,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": user[:24000]}]},
        timeout=180)
    if resp.status_code == 429:
        raise HTTPException(429, "Today's free AI quota is used up. Please try again tomorrow.")
    if resp.status_code != 200:
        raise HTTPException(502, "The AI service returned an error. Please try again.")
    return resp.json()["choices"][0]["message"]["content"].strip()


@app.post("/api/summary")
def summary(req: TextRequest):
    return {"result": groq_chat(
        "Summarize this video transcript. Reply with: a one-line headline, "
        "3-5 key takeaways as bullet points, the best quote, and 5 hashtags. "
        "Keep the transcript's language.",
        req.text)}


@app.post("/api/translate")
def translate(req: TextRequest):
    target = req.target_language or "Bengali"
    return {"result": groq_chat(
        f"Translate this transcript into {target}. Output only the translation, "
        "keeping paragraph breaks.", req.text)}
