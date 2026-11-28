"""Local receipt ingestion. Monetary audits use integer sen."""
import gc
import hashlib
import json
import os
import re
import sqlite3
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
from layout_parser import parse_receipt_rows

DB = Path(os.environ.get("DB_PATH", str(Path(__file__).with_name("ingestion.sqlite3"))))
MAX_IMAGE_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", "2000"))
MAX_DET_SIDE = int(os.environ.get("MAX_DET_SIDE", "1440"))
_ENGINE = None


def _get_engine():
    """Lazily initialize and reuse a low-memory RapidOCR engine within the process."""
    global _ENGINE
    if _ENGINE is None:
        from rapidocr import RapidOCR
        params = {
            "Global.use_cls": False,
            "Rec.rec_batch_num": 1,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
        }
        if MAX_DET_SIDE > 0:
            params["Det.limit_type"] = "max"
            params["Det.limit_side_len"] = MAX_DET_SIDE
        _ENGINE = RapidOCR(params=params)
    return _ENGINE


def prepare_with_stages(image):
    """Assess blur, optionally perspective-dewarp, and apply CLAHE contrast blend."""
    original = image
    h, w = image.shape[:2]
    scale = min(1, 1200 / max(h, w))
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    edges = cv2.Canny(cv2.GaussianBlur(small, (5, 5), 0), 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    warped = False
    dewarped = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:1]:
        quad = cv2.approxPolyDP(c, .015 * cv2.arcLength(c, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        area = cv2.contourArea(quad)
        if area < .64 * small.size or abs(cv2.contourArea(c) / area - 1) > .015:
            continue
        pts = quad[:, 0].astype('float32') / scale
        if np.any(pts < 4) or np.any(pts[:, 0] > w-5) or np.any(pts[:, 1] > h-5):
            continue
        sums, diffs = pts.sum(axis=1), pts[:, 0] - pts[:, 1]
        ids = [sums.argmin(), diffs.argmax(), sums.argmax(), diffs.argmin()]
        if len(set(ids)) != 4:
            continue
        pts = pts[ids]
        widths = np.linalg.norm(pts[[0, 3]] - pts[[1, 2]], axis=1)
        heights = np.linalg.norm(pts[[0, 1]] - pts[[3, 2]], axis=1)
        if min(widths)/max(widths) < .8 or min(heights)/max(heights) < .8:
            continue
        a, b = int(max(widths)), int(max(heights))
        dst = np.float32([[0, 0], [a-1, 0], [a-1, b-1], [0, b-1]])
        image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(pts, dst), (a, b))
        dewarped = image
        warped = True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(1.5, (8, 8)).apply(gray)
    blended = cv2.addWeighted(gray, .5, enhanced, .5, 0)
    return {
        "original": original,
        "dewarped": dewarped,
        "enhanced": blended,
        "blur": blur,
        "warped": warped,
    }


def prepare(image):
    stages = prepare_with_stages(image)
    return stages["enhanced"], stages["blur"], stages["warped"]


def rows_from_boxes(boxes):
    groups = []
    regions = []
    for quad, phrase, score in boxes:
        points = np.array(quad)
        x, y = points.min(axis=0)
        right, bottom = points.max(axis=0)
        regions.append(((y+bottom)/2, x, y, right, bottom, phrase, score))
    for mid, x, y, right, bottom, phrase, score in sorted(regions):
        height = max(1, bottom-y)
        if not groups or abs(mid-groups[-1][0]) > .52 * min(height, groups[-1][1]):
            groups.append((mid, height, []))
        for m in re.finditer(r'\S+', phrase):
            start = x+(right-x)*m.start()/len(phrase)
            end = x+(right-x)*m.end()/len(phrase)
            groups[-1][2].append(dict(text=m[0], left=start, right=end, top=y, bottom=bottom,
                                      height=height, width=end-start, conf=100*score))
    rows = []
    for _, _, words in groups:
        words.sort(key=lambda word: word["left"])
        rows.append(dict(words=words, text=" ".join(w["text"] for w in words),
                         mean_conf=float(np.mean([w["conf"] for w in words]))))
    return rows


def money(token, allow_negative=False, strict_decimal=True):
    token = re.sub(r'^(?:MYR|RM)', '', token, flags=re.I).replace(',', '.')
    if re.fullmatch(r'-?\d+\.\d{2}' if strict_decimal else r'-?\d+(?:\.\d{2})?', token):
        if allow_negative or not token.startswith('-'):
            return float(token)


def classify(boxes, blur):
    rows = rows_from_boxes(boxes)
    data = parse_receipt_rows(rows, money)
    s = data['summary']
    def sen(n):
        return int(Decimal(str(n or 0))*100)
    item_sum = sum(sen(i['total_price']) for i in data['items'])
    expected = item_sum + sum(sen(s[k]) for k in ('service','discount','tax','rounding'))
    passed = bool(data['items'] and s['total'] is not None and expected == sen(s['total']))
    flags = [k for k,v in data['header'].items() if not v]
    if s['subtotal'] is not None and sen(s['subtotal']) != item_sum:
        flags.append('subtotal')
    if not passed:
        flags.append('math')
    if blur < 60:
        flags.append('blur')
    scores = [float(b[2]) for b in boxes]
    if not scores or min(scores) < .65:
        flags.append('ocr')
    confidence = round((sum(scores)/len(scores) if scores else 0) * (1 if passed else .5), 3)
    data.update(audit=dict(passed=passed, expected_total=expected/100, confidence=confidence,
                           flags=flags), raw_rows=[r['text'] for r in rows])
    return data


def extract_with_previews(image_bytes):
    """Decode receipt bytes, run Stage 1/2 extraction, and return (data, stages)."""
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable image")
    if MAX_IMAGE_SIDE > 0:
        h, w = image.shape[:2]
        scale = min(1.0, MAX_IMAGE_SIDE / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    stages = prepare_with_stages(image)
    engine = _get_engine()
    result = engine(stages["enhanced"])
    boxes = [] if result.boxes is None else list(zip(result.boxes, result.txts, result.scores, strict=True))
    del result
    gc.collect()
    data = classify(boxes, stages["blur"])
    data.update(blur_score=round(stages["blur"], 2), dewarped=stages["warped"])
    return data, stages


def extract(image_bytes):
    data, _ = extract_with_previews(image_bytes)
    return data


def compute_dedup_keys(data):
    """Return normalized (invoice_id, sha256_digest) deduplication keys."""
    h, s = data['header'], data['summary']
    merchant = re.sub(r'[^a-z0-9]', '', (h['company_name'] or '').lower())
    invoice = (h['invoice_id'] or '').strip().upper() or None
    digest = None
    if merchant and h['date'] and s['total'] is not None:
        key = json.dumps([h['date'][:10], format(s['total'], '.2f'), merchant])
        digest = hashlib.sha256(key.encode()).hexdigest()
    return invoice, digest


def ingest(data, path=DB):
    invoice, digest = compute_dedup_keys(data)
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS scans(invoice TEXT UNIQUE, digest TEXT UNIQUE, payload TEXT)')
        conn.execute('BEGIN IMMEDIATE')
        if conn.execute('SELECT 1 FROM scans WHERE invoice=? OR digest=?', (invoice,digest)).fetchone():
            return 'Receipt already exists'
        if not (invoice or digest) or data['audit']['confidence'] < .8 or any(
            f in data['audit']['flags'] for f in ('math','blur','ocr','company_name','date','subtotal')
        ):
            return 'Review required'
        conn.execute('INSERT INTO scans VALUES(?,?,?)', (invoice,digest,json.dumps(data)))
    return 'Saved'


def list_saved_scans(path=DB, limit=20):
    """Return recently saved staging ledger scans from SQLite."""
    db_path = Path(path)
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                'SELECT rowid, invoice, digest, payload FROM scans ORDER BY rowid DESC LIMIT ?',
                (limit,),
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    scans = []
    for row_id, invoice, digest, payload in rows:
        try:
            receipt = json.loads(payload)
        except (TypeError, ValueError):
            continue
        scans.append({
            "id": row_id,
            "invoice": invoice,
            "digest": digest,
            "receipt": receipt,
        })
    return scans
