FROM python:3.12-slim
# ffmpeg for audio extraction; deno is the JS runtime yt-dlp needs to solve
# YouTube player challenges (without it many formats/clients fail).
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl unzip \
    && curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
# Render/HF-style hosts inject $PORT; default 7860 for local/Oracle.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
