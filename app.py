import base64
import os
import time
from pathlib import Path

os.environ['FLASK_SKIP_DOTENV'] = '1'

import cv2
from flask import Flask, jsonify, render_template, request
from pipeline import (
    compute_dedup_keys,
    extract,
    extract_with_previews,
    ingest,
    list_saved_scans,
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

BLUR_THRESHOLD = 60.0
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLE_RECEIPTS = {
    "darda": "darda.jpg",
    "cheffaez": "cheffaez.jpg",
    "marleys": "marleys.jpg",
    "ecoshop": "ecoshop.jpg",
    "giant": "giant.jpg",
}


def encode_b64(img, quality: int = 90):
    """Encode an OpenCV image array as a JPEG data URL."""
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


def _status_message(is_acceptable: bool, status: str, data: dict) -> str:
    blur_score = data.get("blur_score", 0.0)
    audit = data.get("audit", {})
    flags = audit.get("flags", [])
    if not is_acceptable:
        return f"Sharpness {blur_score:.1f} is below {BLUR_THRESHOLD:.0f} — retake recommended."
    if status == "Saved":
        return "Quality passed, math verified, and saved to local staging ledger."
    if status == "Receipt already exists":
        return "Duplicate receipt detected (matching invoice ID or merchant/date/total hash)."
    if status == "Review required":
        flag_text = ", ".join(flags) if flags else "low confidence"
        return f"Flagged for review ({flag_text}). Check extracted receipt details."
    audit_state = "math passed" if audit.get("passed") else "flagged for review"
    return f"Sample preview loaded · {audit_state}."


def build_response(image_bytes: bytes, save_to_db: bool = True) -> dict:
    """Run extraction, optional ledger ingestion, and return UI payload."""
    t0 = time.perf_counter()
    data, stages = extract_with_previews(image_bytes)
    latency_ms = round((time.perf_counter() - t0) * 1000)
    status = ingest(data) if save_to_db else "Sample preview"
    _, digest = compute_dedup_keys(data)
    blur_score = float(data["blur_score"])
    is_acceptable = blur_score >= BLUR_THRESHOLD

    return {
        "is_acceptable": is_acceptable,
        "blur_score": blur_score,
        "threshold": BLUR_THRESHOLD,
        "message": _status_message(is_acceptable, status, data),
        "dewarp_success": bool(stages["warped"]),
        "latency_ms": latency_ms,
        "original_base64": encode_b64(stages["original"], 85),
        "dewarped_base64": encode_b64(stages["dewarped"], 90),
        "enhanced_base64": encode_b64(stages["enhanced"], 92),
        "status": status,
        "digest": digest,
        "receipt": data,
    }


@app.route('/', methods=['GET', 'HEAD', 'POST'])
def index():
    if request.method in ('GET', 'HEAD'):
        return render_template('index.html')
    upload = request.files.get('receipt') or request.files.get('image')
    if upload is None:
        return {'error': 'Choose a receipt image'}, 400
    try:
        data = extract(upload.read())
    except ValueError as exc:
        return {'error': str(exc)}, 400
    except ModuleNotFoundError as exc:
        return {'error': f'OCR dependency missing: {exc.name}'}, 503
    return {'status': ingest(data), 'receipt': data}


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/process', methods=['POST'])
def process_upload():
    upload = request.files.get('image') or request.files.get('receipt')
    if upload is None:
        return jsonify({'error': 'Choose a receipt image'}), 400
    try:
        payload = build_response(upload.read(), save_to_db=True)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except ModuleNotFoundError as exc:
        return jsonify({'error': f'OCR dependency missing: {exc.name}'}), 503
    return jsonify(payload)


@app.route('/sample', methods=['GET'])
def sample():
    sample_id = request.args.get('id', 'darda')
    filename = SAMPLE_RECEIPTS.get(sample_id)
    if filename is None:
        return jsonify({'error': f'Unknown sample id: {sample_id}'}), 404
    sample_path = SAMPLES_DIR / filename
    if not sample_path.exists():
        return jsonify({'error': f'Sample file missing: {filename}'}), 404
    try:
        payload = build_response(sample_path.read_bytes(), save_to_db=False)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except ModuleNotFoundError as exc:
        return jsonify({'error': f'OCR dependency missing: {exc.name}'}), 503
    return jsonify(payload)


@app.route('/history', methods=['GET'])
def history():
    return jsonify({'scans': list_saved_scans()})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port, threaded=False, load_dotenv=False)
