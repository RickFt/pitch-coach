FROM python:3.11-slim

# System deps needed for opencv-python-headless and mediapipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer-caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download Whisper model only when LOCAL_WHISPER_MODEL is explicitly set at build time.
# In production (Fly.io / Render with WHISPER_BACKEND=openai) skip this to save ~75-145 MB.
ARG PREBUILD_WHISPER_MODEL=""
RUN if [ -n "$PREBUILD_WHISPER_MODEL" ]; then \
      python -c "from faster_whisper import WhisperModel; WhisperModel('${PREBUILD_WHISPER_MODEL}', device='cpu', compute_type='int8')"; \
    fi

# Copy source
COPY . .

# Runtime env (overridden at deploy time)
ENV FLASK_ENV=production \
    PORT=5050 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOCAL_WHISPER_MODEL=tiny
# NOTE: WHISPER_BACKEND is intentionally NOT set here.
# On Render, api_clients.py auto-detects RENDER=true and uses OpenAI backend.
# For local dev, set WHISPER_BACKEND=local in your .env file.

EXPOSE 5050

# gunicorn with gevent worker for SocketIO support
# We use sh -c to expand the $PORT environment variable correctly
CMD ["sh", "-c", "gunicorn --worker-class geventwebsocket.gunicorn.workers.GeventWebSocketWorker --workers ${WEB_CONCURRENCY:-1} --worker-connections ${GUNICORN_WORKER_CONNECTIONS:-1000} --bind 0.0.0.0:${PORT:-5050} --timeout ${GUNICORN_TIMEOUT:-120} --keep-alive 5 src.dashboard.app_factory:app"]
