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
import html as html_lib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from urllib.parse import parse_qs, quote, urlparse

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


def run(cmd, timeout=240):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def friendly_download_error(stderr: str) -> str:
    s = stderr.lower()
    if any(k in s for k in ("not a bot", "429", "too many requests", "rate",
                            "blocked", "captcha", "bot", "please wait")):
        return ("The platform is blocking downloads from this server right now. "
                "Please wait a bit, or download the video and use the Upload tab.")
    if any(k in s for k in ("private", "login", "log in", "sign in", "cookies", "age")):
        return ("This video looks private or login-only, so it can't be fetched from a link. "
                "Download the video and use the Upload tab instead.")
    if any(k in s for k in ("not available", "unavailable", "removed", "404")):
        return "This video is unavailable or was removed. Check the link, or use the Upload tab."
    return ("Couldn't fetch this video from the link. It may be private or blocked — "
            "download the video and use the Upload tab instead.")


def extract_audio(src: str, workdir: str) -> str:
    """Any media file -> compact 16kHz mono MP3 (64kbps). ~0.48MB per minute."""
    out = os.path.join(workdir, "audio.mp3")
    r = run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
             "-b:a", "64k", out], timeout=240)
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
        set_job(job_id, percent=65 + int(30 * i / len(chunks)),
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
                timeout=240)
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
                percent=min(95, 65 + int(30 * seg.end / total)), stage="Transcribing")
    return " ".join(texts), segments, info.language


# ---------------------------------------------------------------------------
# Link fetching fallbacks.
#
# YouTube/Instagram/TikTok/Facebook all score datacenter IPs (Render etc.) as
# bots: yt-dlp gets "Sign in to confirm you're not a bot" / login walls even
# for public videos, and youtube-transcript-api gets RequestBlocked. No
# player_client flag fixes an IP block. So for links we try, in order:
#   YouTube: captions (transcript-api -> Invidious public instances ->
#            yt-dlp subtitle-only) -> audio via Invidious adaptive formats
#            -> yt-dlp with alternate player clients + browser impersonation.
#   TikTok:  tikwm resolver -> yt-dlp impersonated.
#   IG/FB:   yt-dlp impersonated -> IG embed-page scrape (IG only).
# If everything is blocked we keep the honest "use Upload" error.
# ---------------------------------------------------------------------------

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36")

# Static Invidious instances known to expose the API (Dec 2026); discovery
# via api.invidious.io adds more. Override with env INVIDIOUS_INSTANCES.
INVIDIOUS_STATIC = [
    "https://invidious.darkness.services",
    "https://yt.chocolatemoo53.com",
    "https://inv.nadeko.net",
    "https://invidious.nerdvpn.de",
    "https://invidious.flokinet.to",
    "https://yewtu.be",
    "https://invidious.privacyredirect.com",
    "https://invidious.perennialte.ch",
    "https://invidious.0011.lt",
]
PIPED_STATIC = [
    "https://pipedapi.kavin.rocks",
    "https://pipedapi-libre.kavin.rocks",
    "https://api.piped.yt",
    "https://pipedapi.adminforge.de",
    "https://pipedapi.leptons.xyz",
    "https://piped-api.garudalinux.org",
    "https://pipedapi.drgns.space",
    "https://pipedapi.privacy.com.de",
    "https://watchapi.whatever.social",
    "https://pipedapi-libre.privacyredirect.com",
]
_invidious_cache: dict = {"at": 0.0, "list": []}


def http_get(url: str, timeout: float = 7, **kw):
    return httpx.get(url, timeout=timeout, follow_redirects=True,
                     headers={"User-Agent": BROWSER_UA, **kw.pop("headers", {})}, **kw)


def platform_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if "youtube" in host or "youtu.be" in host:
        return "youtube"
    if "instagram" in host:
        return "instagram"
    if "tiktok" in host:
        return "tiktok"
    if "facebook" in host or "fb." in host:
        return "facebook"
    return "other"


def youtube_video_id(url: str) -> str | None:
    p = urlparse(url)
    if "youtu.be" in p.netloc:
        vid = p.path.strip("/").split("/")[0]
        return vid or None
    qs = parse_qs(p.query)
    if qs.get("v"):
        return qs["v"][0]
    m = re.search(r"/(?:shorts|live|embed|v)/([\w-]{6,})", p.path)
    return m.group(1) if m else None


def clean_caption_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)                 # VTT word-timing tags
    s = html_lib.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def dedupe_segments(raw: list[dict]) -> list[dict]:
    """Auto-captions roll: each cue repeats the previous line plus new words.
    Collapse those into one growing segment; drop blanks/duplicates."""
    out: list[dict] = []
    acc_words: list[str] = []
    for seg in raw:
        text = clean_caption_text(seg.get("text") or "")
        if not text or text in ("[Music]", "[Applause]"):
            continue
        start, end = float(seg["start"]), float(seg["end"])
        if end <= start:
            end = start + 0.5
        words = text.split()
        # Drop the longest prefix of this cue that repeats the tail of
        # everything said so far (rolling auto-captions).
        overlap = 0
        for k in range(min(len(words), len(acc_words)), 1, -1):
            if acc_words[-k:] == words[:k]:
                overlap = k
                break
        new_words = words[overlap:]
        if not new_words:
            if out:
                out[-1]["end"] = max(out[-1]["end"], round(end, 2))
            continue
        acc_words += new_words
        out.append({"start": round(start, 2), "end": round(end, 2),
                    "text": " ".join(new_words)})
    return out


def parse_vtt(vtt: str) -> list[dict]:
    def ts(s: str) -> float:
        parts = [float(x) for x in s.strip().replace(",", ".").split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]

    raw = []
    for block in re.split(r"\n\s*\n", vtt.replace("\r\n", "\n")):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        cue = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if cue is None:
            continue
        m = re.match(r"([\d:.,]+)\s*-->\s*([\d:.,]+)", lines[cue])
        if not m:
            continue
        raw.append({"start": ts(m.group(1)), "end": ts(m.group(2)),
                    "text": " ".join(lines[cue + 1:])})
    return dedupe_segments(raw)


def pick_caption_track(tracks: list[dict], language: str | None) -> dict | None:
    """tracks: dicts with language_code/lang, is_generated/auto, label, url."""
    if not tracks:
        return None

    def code(t):
        return (t.get("language_code") or t.get("languageCode") or t.get("lang") or "").lower()

    def generated(t):
        return bool(t.get("is_generated") or "auto" in (t.get("label") or "").lower())

    prefs = []
    if language:
        prefs.append(language.lower())
    prefs += ["en", "bn"]
    for pref in prefs:
        matches = [t for t in tracks if code(t) == pref or code(t).startswith(pref + "-")]
        if matches:
            return sorted(matches, key=generated)[0]   # manual before auto
    return sorted(tracks, key=generated)[0]


def captions_via_transcript_api(video_id: str, language: str | None):
    from youtube_transcript_api import YouTubeTranscriptApi
    api = YouTubeTranscriptApi()
    tracks = [{"language_code": t.language_code, "is_generated": t.is_generated,
               "label": t.language, "_t": t} for t in api.list(video_id)]
    track = pick_caption_track(tracks, language)
    if not track:
        return None
    fetched = track["_t"].fetch()
    raw = [{"start": s.start, "end": s.start + s.duration, "text": s.text}
           for s in fetched]
    segments = dedupe_segments(raw)
    if segments:
        return segments, track["language_code"]
    return None


def invidious_instances() -> list[str]:
    env = os.environ.get("INVIDIOUS_INSTANCES", "").strip()
    if env:
        return [u.strip().rstrip("/") for u in env.split(",") if u.strip()]
    now = time.time()
    if _invidious_cache["list"] and now - _invidious_cache["at"] < 600:
        return _invidious_cache["list"]
    found = []
    try:
        r = http_get("https://api.invidious.io/instances.json?sort_by=health", timeout=4)
        for _name, info in r.json():
            uri = (info.get("uri") or "").rstrip("/")
            if uri.startswith("https://") and (info.get("api") or info.get("cors")):
                found.append(uri)
    except Exception:  # noqa: BLE001 - discovery is best-effort
        pass
    merged = list(dict.fromkeys(INVIDIOUS_STATIC + found))
    _invidious_cache.update(at=now, list=merged)
    return merged


def piped_instances() -> list[str]:
    env = os.environ.get("PIPED_INSTANCES", "").strip()
    if env:
        return [u.strip().rstrip("/") for u in env.split(",") if u.strip()]
    return PIPED_STATIC


def race_first(tasks: dict, budget: float, job_id: str | None = None,
               stage: str | None = None, pct_from: int = 0, pct_to: int = 0):
    """Run callables in parallel; return first truthy result within budget
    seconds, else None. Losers are abandoned (daemon threads), never awaited.
    While waiting, creep the progress percent so the UI never looks frozen."""
    if not tasks:
        return None
    pool = ThreadPoolExecutor(max_workers=min(len(tasks), 16))
    futures = {pool.submit(fn): name for name, fn in tasks.items()}
    deadline = time.time() + budget
    result = None
    try:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                for fut in as_completed(futures, timeout=min(remaining, 1.0)):
                    try:
                        val = fut.result()
                    except Exception:  # noqa: BLE001 - a source failing is normal
                        val = None
                    if val:
                        result = val
                        break
                    del futures[fut]
                if result or not futures:
                    break
            except FuturesTimeout:
                if job_id and stage and pct_to > pct_from:
                    frac = 1 - max(0.0, deadline - time.time()) / budget
                    set_job(job_id, stage=stage,
                            percent=int(pct_from + (pct_to - pct_from) * frac))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return result


def _meta_from_invidious(data: dict) -> dict:
    thumbs = data.get("videoThumbnails") or []
    return {"title": data.get("title"), "author": data.get("author"),
            "thumbnail": thumbs[0].get("url") if thumbs else None,
            "duration": data.get("lengthSeconds")}


def captions_via_invidious_instance(base: str, video_id: str, language, stash: dict):
    r = http_get(f"{base}/api/v1/videos/{video_id}", timeout=6)
    if r.status_code != 200:
        return None
    data = r.json()
    if not isinstance(data, dict) or not data.get("title"):
        return None
    stash.setdefault("invidious", []).append((base, data))
    track = pick_caption_track(data.get("captions") or [], language)
    if not track or not track.get("url"):
        return None
    url = track["url"]
    if url.startswith("/"):
        url = base + url
    r = http_get(url, timeout=6)
    if r.status_code != 200 or "WEBVTT" not in r.text[:200]:
        return None
    segments = parse_vtt(r.text)
    if not segments:
        return None
    code = (track.get("language_code") or track.get("languageCode") or "en").lower()
    return {"segments": segments, "language": code, "meta": _meta_from_invidious(data),
            "source": f"invidious:{base}"}


def captions_via_piped_instance(base: str, video_id: str, language, stash: dict):
    r = http_get(f"{base}/streams/{video_id}", timeout=6)
    if r.status_code != 200:
        return None
    data = r.json()
    if not isinstance(data, dict) or not data.get("title"):
        return None
    stash.setdefault("piped", []).append((base, data))
    tracks = [{"language_code": t.get("code"), "label": t.get("name"),
               "is_generated": t.get("autoGenerated"), "url": t.get("url")}
              for t in data.get("subtitles") or [] if t.get("url")]
    track = pick_caption_track(tracks, language)
    if not track:
        return None
    r = http_get(track["url"], timeout=6)
    if r.status_code != 200 or "WEBVTT" not in r.text[:200]:
        return None
    segments = parse_vtt(r.text)
    if not segments:
        return None
    meta = {"title": data.get("title"), "author": data.get("uploader"),
            "thumbnail": data.get("thumbnailUrl"), "duration": data.get("duration")}
    return {"segments": segments, "language": (track["language_code"] or "en").lower(),
            "meta": meta, "source": f"piped:{base}"}


def ytdlp_base_args() -> list[str]:
    args = ["yt-dlp", "--no-playlist", "--no-warnings",
            "--socket-timeout", "10", "--retries", "1", "--fragment-retries", "1"]
    args += os.environ.get("YTDLP_EXTRA_ARGS", "").split()
    return args


def captions_via_ytdlp(url: str, workdir: str, language: str | None):
    langs = f"{language}.*,en.*,bn.*" if language else "en.*,bn.*"
    subdir = tempfile.mkdtemp(dir=workdir, prefix="subs-")
    try:
        run([*ytdlp_base_args(), "--skip-download", "--write-subs",
             "--write-auto-subs", "--sub-langs", langs, "--sub-format", "vtt",
             "--extractor-args", "youtube:player_client=tv,android_vr,mweb",
             "-o", os.path.join(subdir, "cap.%(ext)s"), url], timeout=18)
    except subprocess.TimeoutExpired:
        return None
    vtts = [os.path.join(subdir, f) for f in os.listdir(subdir) if f.endswith(".vtt")]

    def rank(path):
        name = os.path.basename(path).lower()
        for i, pref in enumerate([language, "en", "bn"]):
            if pref and f".{pref}" in name:
                return i
        return 9

    for path in sorted(vtts, key=rank):
        with open(path, encoding="utf-8", errors="ignore") as fh:
            segments = parse_vtt(fh.read())
        if segments:
            m = re.search(r"\.([a-z]{2}(?:-[a-zA-Z]+)?)\.vtt$", path)
            return {"segments": segments,
                    "language": m.group(1).lower() if m else (language or "en"),
                    "meta": {}, "source": "yt-dlp-subs"}
    return None


def youtube_captions_race(url, video_id, workdir, language, job_id, stash):
    """All caption sources in parallel, 22s budget, first success wins."""
    tasks = {}
    tasks["transcript-api"] = lambda: (
        (lambda g: {"segments": g[0], "language": g[1], "meta": {},
                    "source": "transcript-api"} if g else None)(
            captions_via_transcript_api(video_id, language)))
    for base in invidious_instances():
        tasks[f"inv:{base}"] = (lambda b=base:
                                captions_via_invidious_instance(b, video_id, language, stash))
    for base in piped_instances():
        tasks[f"piped:{base}"] = (lambda b=base:
                                  captions_via_piped_instance(b, video_id, language, stash))
    tasks["yt-dlp-subs"] = lambda: captions_via_ytdlp(url, workdir, language)
    return race_first(tasks, budget=22, job_id=job_id,
                      stage="Fetching captions", pct_from=18, pct_to=38)


def download_file(url: str, dest: str, max_mb: int = MAX_UPLOAD_MB,
                  timeout: float = 30) -> bool:
    try:
        with httpx.stream("GET", url, timeout=httpx.Timeout(timeout, connect=6),
                          follow_redirects=True,
                          headers={"User-Agent": BROWSER_UA}) as resp:
            if resp.status_code != 200:
                return False
            size = 0
            with open(dest, "wb") as out:
                for chunk in resp.iter_bytes(1024 * 256):
                    size += len(chunk)
                    if size > max_mb * 1024 * 1024:
                        return False
                    out.write(chunk)
        return os.path.getsize(dest) > 10_000
    except Exception:  # noqa: BLE001
        return False


def _audio_from_invidious(entry, workdir, tag):
    _base, data = entry
    audios = [f for f in data.get("adaptiveFormats") or []
              if (f.get("type") or "").startswith("audio/") and f.get("url")]
    if not audios:
        return None
    audios.sort(key=lambda f: int(f.get("bitrate") or 0))
    dest = os.path.join(workdir, f"media.inv-{tag}")
    return dest if download_file(audios[0]["url"], dest, timeout=30) else None


def _audio_from_piped(entry, workdir, tag):
    _base, data = entry
    audios = [f for f in data.get("audioStreams") or [] if f.get("url")]
    if not audios:
        return None
    audios.sort(key=lambda f: int(f.get("bitrate") or 0))
    dest = os.path.join(workdir, f"media.piped-{tag}")
    return dest if download_file(audios[0]["url"], dest, timeout=30) else None


def media_via_tikwm(url: str, workdir: str, job_id: str) -> str | None:
    try:
        body = {}
        for attempt in range(2):   # free API allows ~1 request/second
            r = httpx.post("https://www.tikwm.com/api/",
                           data={"url": url, "hd": "0"}, timeout=8,
                           headers={"User-Agent": BROWSER_UA})
            body = r.json()
            if body.get("code") == 0:
                break
            time.sleep(1.2)
        data = body.get("data") or {}
        play = data.get("play") or data.get("wmplay") or data.get("music")
        if not play:
            return None
        author = (data.get("author") or {}).get("nickname")
        set_job(job_id, title=data.get("title"), author=author,
                thumbnail=data.get("cover"), duration=data.get("duration"))
        dest = os.path.join(workdir, "media.tikwm")
        return dest if download_file(play, dest, timeout=30) else None
    except Exception:  # noqa: BLE001
        return None


def media_via_instagram_embed(url: str, workdir: str) -> str | None:
    m = re.search(r"instagram\.com/(?:reel|reels|p|tv)/([\w-]+)", url)
    if not m:
        return None
    try:
        r = http_get(f"https://www.instagram.com/reel/{m.group(1)}/embed/captioned/",
                     timeout=8)
        found = re.search(r'"video_url":"([^"]+)"', r.text)
        if not found:
            return None
        video_url = json.loads(f'"{found.group(1)}"')
        dest = os.path.join(workdir, "media.igembed")
        return dest if download_file(video_url, dest, timeout=30) else None
    except Exception:  # noqa: BLE001
        return None


def oembed_metadata(url: str, job_id: str):
    endpoints = {
        "youtube": "https://www.youtube.com/oembed?format=json&url=",
        "tiktok": "https://www.tiktok.com/oembed?url=",
    }
    ep = endpoints.get(platform_of(url))
    if not ep:
        return
    try:
        r = http_get(ep + quote(url, safe=""), timeout=5)
        if r.status_code == 200:
            d = r.json()
            set_job(job_id, title=d.get("title"), author=d.get("author_name"),
                    thumbnail=d.get("thumbnail_url"))
    except Exception:  # noqa: BLE001 - metadata is decoration
        pass


def ytdlp_attempt(url: str, workdir: str, job_id: str, extra: list[str],
                  tag: str, timeout: int = 35) -> str | None:
    subdir = tempfile.mkdtemp(dir=workdir, prefix=f"dl-{tag}-")
    try:
        r = run([*ytdlp_base_args(), "--max-filesize", f"{MAX_UPLOAD_MB}M",
                 "-f", "bestaudio/best", "--write-info-json", *extra,
                 "-o", os.path.join(subdir, "media.%(ext)s"), url], timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    info_file = next((os.path.join(subdir, f) for f in os.listdir(subdir)
                      if f.endswith(".info.json")), None)
    if info_file:
        try:
            with open(info_file) as fh:
                info = json.load(fh)
            set_job(job_id, title=info.get("title"),
                    author=info.get("uploader") or info.get("channel"),
                    thumbnail=info.get("thumbnail"), duration=info.get("duration"))
        except Exception:  # noqa: BLE001
            pass
    media = next((os.path.join(subdir, f) for f in os.listdir(subdir)
                  if f.startswith("media.") and not f.endswith(".info.json")), None)
    if media and os.path.getsize(media) > 10_000:
        return media
    return None


def media_race(url: str, workdir: str, job_id: str, platform: str,
               stash: dict | None = None) -> str | None:
    """All media-fetch routes for the platform in parallel, short budgets."""
    stash = stash or {}
    tasks = {}
    if platform == "youtube":
        for i, entry in enumerate(stash.get("invidious") or []):
            tasks[f"inv-audio{i}"] = (lambda e=entry, i=i:
                                      _audio_from_invidious(e, workdir, i))
        for i, entry in enumerate(stash.get("piped") or []):
            tasks[f"piped-audio{i}"] = (lambda e=entry, i=i:
                                        _audio_from_piped(e, workdir, i))
        # instances that didn't answer during caption race may answer now
        video_id = youtube_video_id(url)
        if video_id and not stash.get("invidious"):
            for base in invidious_instances()[:5]:
                def inv_audio(b=base):
                    r = http_get(f"{b}/api/v1/videos/{video_id}", timeout=6)
                    if r.status_code != 200:
                        return None
                    data = r.json()
                    if not isinstance(data, dict) or not data.get("title"):
                        return None
                    set_job(job_id, **{k: v for k, v in
                                       _meta_from_invidious(data).items() if v})
                    return _audio_from_invidious((b, data), workdir, b.split("//")[1][:12])
                tasks[f"inv-fetch:{base}"] = inv_audio
        tasks["yt-dlp-tv"] = lambda: ytdlp_attempt(
            url, workdir, job_id,
            ["--extractor-args", "youtube:player_client=tv,android_vr,mweb"], "tv")
        tasks["yt-dlp-imp"] = lambda: ytdlp_attempt(
            url, workdir, job_id, ["--impersonate", "chrome"], "imp")
        budget = 40
    elif platform == "tiktok":
        tasks["tikwm"] = lambda: media_via_tikwm(url, workdir, job_id)
        tasks["yt-dlp-imp"] = lambda: ytdlp_attempt(
            url, workdir, job_id, ["--impersonate", "chrome"], "imp")
        tasks["yt-dlp-plain"] = lambda: ytdlp_attempt(url, workdir, job_id, [], "plain")
        budget = 40
    elif platform == "instagram":
        tasks["ig-embed"] = lambda: media_via_instagram_embed(url, workdir)
        tasks["yt-dlp-imp"] = lambda: ytdlp_attempt(
            url, workdir, job_id, ["--impersonate", "chrome"], "imp")
        tasks["yt-dlp-safari"] = lambda: ytdlp_attempt(
            url, workdir, job_id, ["--impersonate", "safari"], "safari")
        budget = 40
    else:  # facebook / other
        tasks["yt-dlp-imp"] = lambda: ytdlp_attempt(
            url, workdir, job_id, ["--impersonate", "chrome"], "imp")
        tasks["yt-dlp-plain"] = lambda: ytdlp_attempt(url, workdir, job_id, [], "plain")
        budget = 40
    return race_first(tasks, budget=budget, job_id=job_id,
                      stage="Fetching the video", pct_from=40, pct_to=58)


def process(job_id: str, kind: str, payload: str, language: str | None, filename: str | None = None):
    workdir = tempfile.mkdtemp(prefix="reeltotext-")
    started = time.time()
    try:
        set_job(job_id, status="working", stage="Fetching the video", percent=10)
        if kind == "url":
            platform = platform_of(payload)
            # metadata in background; never blocks the fetch race
            threading.Thread(target=oembed_metadata, args=(payload, job_id),
                             daemon=True).start()
            src = None
            stash: dict = {}

            if platform == "youtube":
                video_id = youtube_video_id(payload)
                if video_id:
                    # 1) Captions race: ~20 sources in parallel, 22s budget.
                    set_job(job_id, stage="Fetching captions", percent=18)
                    got = youtube_captions_race(payload, video_id, workdir,
                                                language, job_id, stash)
                    if got:
                        segments = got["segments"]
                        text = " ".join(seg["text"] for seg in segments)
                        meta = {k: v for k, v in (got.get("meta") or {}).items() if v}
                        if meta.get("duration") and meta["duration"] > MAX_DURATION_SEC:
                            raise RuntimeError(
                                f"This video is {int(meta['duration'] // 60)} minutes "
                                f"long. The free version handles up to "
                                f"{MAX_DURATION_SEC // 60} minutes per video.")
                        if text:
                            fields = {"status": "done", "stage": "Done", "percent": 100,
                                      "text": text, "segments": segments,
                                      "language": got["language"],
                                      "duration": meta.get("duration") or segments[-1]["end"],
                                      "thumbnail": meta.get("thumbnail") or
                                      f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"}
                            if meta.get("title"):
                                fields["title"] = meta["title"]
                            if meta.get("author"):
                                fields["author"] = meta["author"]
                            set_job(job_id, **fields)
                            return
            # 2) Media race (audio/video download routes in parallel).
            if time.time() - started > 70:
                raise RuntimeError(friendly_download_error("blocked"))
            set_job(job_id, stage="Fetching the video", percent=40)
            src = media_race(payload, workdir, job_id, platform, stash)
            if not src:
                raise RuntimeError(friendly_download_error("blocked"))
        else:
            src = payload  # uploaded file already saved in its own temp dir
            set_job(job_id, title=filename)

        set_job(job_id, stage="Extracting audio", percent=60)
        mp3 = extract_audio(src, workdir)
        duration = probe_duration(mp3)
        if duration and duration > MAX_DURATION_SEC:
            raise RuntimeError(
                f"This video is {int(duration // 60)} minutes long. The free version "
                f"handles up to {MAX_DURATION_SEC // 60} minutes per video.")
        set_job(job_id, duration=duration, stage="Transcribing", percent=65)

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
