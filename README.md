# PocketLedger AI · RapidOCR v2 (Render Free Tier)

Standalone Docker deployment of PocketLedger AI Module 1 tuned for **Render's Free Web Service** (512 MB RAM, 0.1 vCPU, HTTPS out of the box) using **RapidOCR (ONNX Runtime)**, perspective dewarp + CLAHE preprocessing, layout-aware receipt parsing, integer-sen math verification, and SQLite ledger staging.

## Deploy on Render (Free, No Credit Card)

1. Push the contents of `p2_rapidocr_host_test/` to a GitHub repository (make sure `Dockerfile`, `requirements.txt`, `render.yaml`, `app.py`, `pipeline.py`, `layout_parser.py`, `numbered_table.py`, `templates/`, and `samples/` are at the repo root—or set Render's **Root Directory** to `p2_rapidocr_host_test` if pushing the whole `FYP1` repo).
2. In Render (`https://dashboard.render.com`), click **New + → Web Service** (or **Blueprint** to auto-read `render.yaml`).
3. Select **Docker** as the Language/Runtime and choose the **Free** plan.
4. Set **Health Check Path** to `/health` (configured automatically via `render.yaml`).
5. Click **Deploy Web Service**.

### Free-Tier Behavior Notes
- **Cold Starts:** Free services spin down after 15 minutes of inactivity and take ~30–60s to wake on the next visit.
- **512 MB RAM Tuning:** `pipeline.py` caps input images (`MAX_IMAGE_SIDE=2000`), detection side length (`MAX_DET_SIDE=1440`), disables the ONNX CPU memory arena, runs single-threaded recognition (`Rec.rec_batch_num=1`), and sets `MALLOC_ARENA_MAX=2`.
- **Ephemeral SQLite:** `ingestion.sqlite3` resets whenever the container restarts or redeploys unless `DB_PATH` points to a persistent disk or external database.

## Local Run & Docker Test

Run locally with Python:
```sh
FLASK_SKIP_DOTENV=1 python app.py
```

Or build and run with Docker:
```sh
docker build -t pocketledger-rapidocr .
docker run --rm -p 10000:10000 --memory=512m pocketledger-rapidocr
```
