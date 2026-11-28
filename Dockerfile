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
    PORT=7860

WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake RapidOCR ONNX models into the image for fast cold start
RUN python -c "from rapidocr import RapidOCR; RapidOCR()"

COPY --chown=user:user . /app

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 1 --timeout 120 app:app"]
