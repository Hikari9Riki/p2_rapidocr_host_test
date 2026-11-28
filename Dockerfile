FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user && mkdir -p /app && chown user:user /app
USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    FLASK_SKIP_DOTENV=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    MAX_IMAGE_SIDE=2000 \
    MAX_DET_SIDE=1440 \
    PORT=10000

WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake RapidOCR ONNX models into the image for fast cold start
RUN python -c "from rapidocr import RapidOCR; RapidOCR(params={'Global.use_cls': False})"

COPY --chown=user:user . /app

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 1 --timeout 180 --max-requests 50 --max-requests-jitter 10 app:app"]
