---
title: PocketLedger AI RapidOCR
emoji: 🧾
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# PocketLedger AI · RapidOCR v2 (Hugging Face Spaces)

Standalone Docker deployment of PocketLedger AI Module 1 using **RapidOCR (ONNX Runtime)**, perspective dewarp + CLAHE preprocessing, layout-aware receipt parsing, integer-sen math verification, and SQLite ledger staging.

## Deploy to Hugging Face Spaces

### Option 1: Upload Files in the Web UI
1. Create a new Space on Hugging Face (`https://huggingface.co/new-space`).
2. Select **Docker** (Blank template) as the Space SDK.
3. Upload all files and folders in `p2_rapidocr_host_test/` (`Dockerfile`, `requirements.txt`, `README.md`, `app.py`, `pipeline.py`, `layout_parser.py`, `numbered_table.py`, `templates/`, `samples/`).
4. Hugging Face builds the Docker image and exposes the HTTPS app on port `7860`.

### Option 2: Git Push to a Space Repo
```sh
git clone https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
cp -r p2_rapidocr_host_test/* <YOUR_SPACE_NAME>/
cd <YOUR_SPACE_NAME>
git add .
git commit -m "Deploy PocketLedger AI RapidOCR"
git push
```

## Persistent Storage Note
By default, `ingestion.sqlite3` is stored inside `/app` and resets when the container restarts. If you attach Hugging Face persistent storage (`/data`), set the Space environment variable:
```
DB_PATH=/data/ingestion.sqlite3
```

## Local Run & Docker Test

Run locally with Python:
```sh
FLASK_SKIP_DOTENV=1 python app.py
```

Or build and run with Docker:
```sh
docker build -t pocketledger-rapidocr .
docker run --rm -p 7860:7860 pocketledger-rapidocr
```
# p2_rapidocr_host_test
