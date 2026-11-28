"""v3 Layout-Aware Receipt Parser.

Designed around the typical Malaysian receipt structure:

    MERCHANT NAME                      <- header: first strong text line (+ "SDN BHD" continuation)
    address line 1                     <- header: address lines (until invoice/date)
    address line 2
    INVOICE NO: INV-001                <- header: invoice number
    DATE: 27/11/2026 10:42             <- header: date / time
    ------------------------------
    VERY LONG ITEM NAME THAT TAKES     <- body: Layout A (name only, no price)
    THE WHOLE LINE
                              32.90    <-        price on the next line (right side)
    SN123 ITEM NAME   2 x 15.50  31.00 <- body: Layout B (3 columns: name/serial | qty x unit | total)
    LONG ITEM NAME ..........          <- body: Layout C (name line, then 'qty x unit   total' line)
           1 x 54.00          54.00
    ITEM NAME                  2.85    <- body: Layout D (single line)
    ------------------------------
    SUBTOTAL / SST / ROUNDING / TOTAL  <- summary (price may also sit on the next line)
    CASH / CHANGE / THANK YOU          <- footer (ignored)

Input rows come from spatial Tesseract TSV clustering:
    row = {"words": [{"text","left","right","top","bottom","height","width","conf"}...], "text": str, ...}
"""

from numbered_table import numbered_items
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------
SSM_NEW = re.compile(r"\b(19\d{2}|20\d{2})0[1-9]\d{6}\b")
SSM_OLD = re.compile(r"\b\d{5,7}-[A-Z]\b")
TIN_RE = re.compile(r"\b[A-Z]\d{2}-\d{4}-\d{8}\b")

TAX_FLAG = re.compile(r"^(?:SR|TX|ZR|OS|ES|SST|[SZTEN\*\#%+])$", re.I)
CURRENCY = re.compile(r"^(?:RM|MYR|\$)$", re.I)
NEG_TOK = {"-", "~", "—", "–"}
SEPARATOR = re.compile(r"^[\-=*_~\s.|/:]{3,}$")

TABLE_WORDS = re.compile(
    r"\b(?:NO|QTY|QUANTITY|ITEM|ITEMS|DESC|DESCRIPTION|PRODUCT|PARTICULARS|U/?PRICE|UNIT|PRICE|AMT|AMOUNT|TOTAL|RM|MYR|KUANTITI|HARGA|JUMLAH|BARANG)\b",
    re.I,
)

HEADER_META = re.compile(
    r"\b(?:TEL|TELEFON|PHONE|FAX|H/?P|EMAIL|E-MAIL|WWW|HTTP|CASHIER|JURUWANG|STAFF|SERVER|OPERATOR|POS|TERMINAL|"
    r"COUNTER|TABLE|MEJA|PAX|MEMBER|LOYALTY|GST\s*REG|SST\s*REG|SST\s*(?:ID|NO)|GST\s*(?:ID|NO)|CO\.?\s*(?:REG|NO)|"
    r"COMPANY\s*(?:REG|NO)|REG\.?\s*NO|ROC|TIME|MASA|TAX\s*INVOICE|OFFICIAL\s*RECEIPT|RESIT\s*RASMI|CASH\s*SALES?|"
    r"WELCOME|SELAMAT\s*DATANG)\b",
    re.I,
)

ADDRESS_HINT = re.compile(
    r"\b(?:JALAN|JLN|LORONG|LRG|TAMAN|TMN|LOT|BLOK|BLOCK|LEVEL|ARAS|TINGKAT|PERSIARAN|BANDAR|KAMPUNG|KG|SEKSYEN|"
    r"SECTION|PLAZA|MALL|CENTRE|CENTER|KOMPLEKS|WISMA|MENARA|KUALA\s*LUMPUR|SELANGOR|JOHOR|PENANG|PULAU\s*PINANG|"
    r"PERAK|KEDAH|KELANTAN|TERENGGANU|PAHANG|MELAKA|MALACCA|NEGERI\s*SEMBILAN|SABAH|SARAWAK|PERLIS|PUTRAJAYA|"
    r"LABUAN|MALAYSIA|PETALING\s*JAYA|SHAH\s*ALAM|SUBANG|KLANG|CHERAS|AMPANG|PUCHONG|KAJANG|SS\d+|USJ\s*\d+)\b"
    r"|\b\d{5}\b|\bNO\.?\s*\d+|,",
    re.I,
)

COMPANY_SUFFIX = re.compile(
    r"\b(?:SDN\.?\s*BHD\.?|BHD|BERHAD|ENTERPRISE|ENT|TRADING|PLT|\(M\)|\(MALAYSIA\))\b", re.I
)

INVOICE_RE = re.compile(
    r"(?:\b(?:[1Il]N[VYW](?:[O0][1Il][CG]E|[O0][1Il]S)?|RECEIPT|RESIT|BILL|BIL|REF|DOC|TRANS(?:ACTION)?|TRX|ORDER|CHECK|CHK|SLIP|RCPT|SO)"
    r"\s*(?:NO|NUM|NUMBER|#|ID)?\.?|\bNO\.?\s*(?:RESIT|INVOIS|BIL))\s*[:#.;\-]*\s*([A-Za-z0-9][A-Za-z0-9\-—–/]{2,})",
    re.I,
)

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "MEI": 5, "JUN": 6, "JUL": 7, "AUG": 8, "OGO": 8,
          "SEP": 9, "OCT": 10, "OKT": 10, "NOV": 11, "DEC": 12, "DIS": 12}
DATE_ISO = re.compile(r"(?<!\d)(20\d{2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{1,2})(?!\d)")
DATE_NUM = re.compile(r"(?<!\d)(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2,5})(?!\d)")
DATE_TXT = re.compile(
    r"(?<!\d)(\d{1,2})[\s\-/.]*(JAN|FEB|MAR|APR|MAY|MEI|JUN|JUL|AUG|OGO|SEP|OCT|OKT|NOV|DEC|DIS)[A-Z]*[\s\-/.,]*(\d{2,4})",
    re.I,
)
TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)(?:\s*[:.]\s*[0-5]\d)?\s*(AM|PM)?", re.I)

QTY_EXPR = re.compile(
    r"(?<![\d.])(\d{1,4}(?:\.\d{1,3})?)\s*(?:[xX×*@]|PCS?|UNITS?|EA)\s*(?:[xX@]\s*)?(?:RM|MYR)?\s*"
    r"([0-9oOsSlI]{1,6}[.,][0-9oOsSlI]{2})(?!\d)",
    re.I,
)

NON_MONEY_TOTAL = re.compile(
    r"\b(?:TOTAL\s*(?:[QO0A]T[YV]|QUANTITY|ITEMS?|UNITS?|PCS|SAVING|SAVED|POINTS?)|ITEM\s*COUNT|NO\.?\s*OF\s*ITEMS?|"
    r"QTY\s*TOTAL|BIL\.?\s*BARANG)\b",
    re.I,
)

# Order matters: more specific keys first.
SUMMARY_KEYS: List[Tuple[str, re.Pattern]] = [
    ("cash_paid", re.compile(r"^(?:CASH(?: PAID| TENDERED)?|TUNAI|TENDER)\b", re.I)),
    ("change", re.compile(r"^(?:CHANGE|CHARIGE|BAKI)\b", re.I)),
    ("subtotal", re.compile(r"\b(?:SUB[\s\-]*TOTAL|SUBTTL|SUBTAL|SUBLOTAL|SUBIETAL|SUB\s*TTL|JUMLAH\s*KECIL|TOTAL\s*EXCL\w*)\b", re.I)),
    ("discount", re.compile(r"\b(?:TOTAL\s*DISC(?:OUNT)?|BILL\s*DISC(?:OUNT)?|DISKAUN\s*BIL)\b", re.I)),
    ("service", re.compile(r"\b(?:SERVICE\s*CHARGE|SVC\s*CHG|SERV(?:ICE)?\s*CHG|CAJ\s*PERKHIDMATAN|S\.?\s*C\.?\s*\d+\s*%)", re.I)),
    ("rounding", re.compile(r"\b(?:ROUNDING|ROUND(?:ING)?\s*ADJ\w*|PELARASAN|GENAPAN|ADJUSTMENT)\b", re.I)),
    ("tax", re.compile(r"(?:\b[S5][S5][T7]\b|\bG[S5][T7]\b|\bSERVICE\s*TAX\b|\bSALES\s*TAX\b|\bTAX\b(?!\s*INVOICE)|\bCUKAI\b)", re.I)),
    ("total", re.compile(r"\b(?:GRAND\s*TOTAL|NETT?\s*TOTAL|TOTAL\s*(?:AMOUNT|PAYABLE|DUE|SALES?|INCL\w*)|AMOUNT\s*DUE|TOTAL|JUMLAH(?:\s*BESAR)?|TTL)\b", re.I)),
]

FOOTER = re.compile(
    r"\b(?:CASH|TUNAI|TENDER(?:ED)?|CHANGE|BAKI|PAID|PAYMENT|CREDIT\s*CARD|DEBIT\s*CARD|CARD|VISA|MASTER\s*CARD|"
    r"AMEX|DUITNOW|TOUCH\s*N\s*GO|TNG|E-?WALLET|GRABPAY|BOOST|SHOPEEPAY|APPROVAL|THANK\s*YOU|TERIMA\s*KASIH|"
    r"GOODS\s*SOLD|NO\s*REFUND|PLEASE\s*COME|CUSTOMER\s*COPY|BARANG\s*YANG\s*DIBELI)\b",
    re.I,
)

CleanFn = Callable[..., Optional[float]]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _alpha(s: str) -> int:
    return sum(c.isalpha() for c in s)


def _join(words: List[Dict[str, Any]]) -> str:
    return " ".join(w["text"] for w in words).strip()


def _words_before_char(words: List[Dict[str, Any]], char_pos: int) -> List[Dict[str, Any]]:
    """Return the words whose text starts before char_pos in ' '.join(words)."""
    out, pos = [], 0
    for w in words:
        if pos >= char_pos:
            break
        out.append(w)
        pos += len(w["text"]) + 1
    # Drop a trailing word that was only partially before the match
    while out and pos - 1 > char_pos and _alpha(out[-1]["text"]) == 0:
        pos -= len(out[-1]["text"]) + 1
        out.pop()
    return out


def _clean_name(text: str) -> Tuple[Optional[float], str]:
    """Strip index numbers / leading qty, tidy punctuation. Returns (leading_qty, name)."""
    s = text.strip()
    s = re.sub(r"^(?:#\d+|\d{1,3}[.)])\s+", "", s)  # '01. ', '1) ', '#12 '
    s = re.sub(r"[^A-Za-z0-9\s\-./()&'%+#,]", " ", s).strip()
    qty = None
    m = re.match(r"^(\d{1,2})\s*[xX*]?\s+([A-Za-z].*)$", s)
    if m and 1 <= int(m.group(1)) <= 99:
        qty = float(m.group(1))
        s = m.group(2)
    s = re.sub(r"\s{2,}", " ", s).strip(" .,-").upper()
    return qty, s


def _parse_date(text: str) -> Optional[str]:
    yr = mon = day = None
    m = DATE_ISO.search(text)
    if m:
        yr, mon, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = DATE_TXT.search(text)
        if m:
            day, mon = int(m.group(1)), MONTHS.get(m.group(2).upper()[:3], 1)
            y = m.group(3)
            yr = int(y) if len(y) == 4 else 2000 + int(y[-2:])
        else:
            m = DATE_NUM.search(text)
            if m:
                day, mon, y = int(m.group(1)), int(m.group(2)), m.group(3)
                if len(y) >= 4:
                    yr = int(y[:4])
                else:
                    yr = 2000 + int(y[-2:])
                if mon > 12 and day <= 12:  # US style mm/dd
                    day, mon = mon, day
    if yr is None or not (1 <= mon <= 12) or not (1 <= day <= 31):
        return None
    if yr < 2000 or yr > 2100:
        return None
    t = TIME_RE.search(text[m.end():]) if m else None
    hh, mm = 0, 0
    if t:
        hh, mm = int(t.group(1)), int(t.group(2))
        if t.group(3) and t.group(3).upper() == "PM" and hh < 12:
            hh += 12
    return f"{yr:04d}-{mon:02d}-{day:02d}T{hh:02d}:{mm:02d}:00"


# ----------------------------------------------------------------------------
# Row splitting:  [serial/name] [qty x unit] [total] [tax flag]
# ----------------------------------------------------------------------------
def split_row(row: Dict[str, Any], clean: CleanFn, med_h: float) -> Dict[str, Any]:
    words = row["words"]
    toks = [w["text"] for w in words]
    end = len(toks)
    while end > 1 and TAX_FLAG.match(toks[end - 1]):
        end -= 1

    price: Optional[float] = None
    pstart = end
    if end >= 1:
        v = clean(toks[end - 1], allow_negative=True, strict_decimal=True)
        if v is not None:
            price, pstart = v, end - 1
        elif end >= 2:
            a, b = words[end - 2], words[end - 1]
            if (re.fullmatch(r"\d{1,5}[.,]?", a["text"]) and re.fullmatch(r"\d{2}", b["text"])
                    and (b["left"] - a["right"]) < max(a["height"], 1) * 1.2):
                v = clean(a["text"].rstrip(".,") + "." + b["text"], strict_decimal=True)
                if v is not None:
                    price, pstart = v, end - 2

    bbox = None
    if price is not None:
        seg = words[pstart:end]
        bbox = (seg[0]["left"], min(w["top"] for w in seg), seg[-1]["right"], max(w["bottom"] for w in seg))
        if pstart > 0 and (CURRENCY.match(toks[pstart - 1]) or toks[pstart - 1] in NEG_TOK):
            if toks[pstart - 1] in NEG_TOK and price > 0:
                price = -price
            pstart -= 1

    left = list(words[:pstart])
    qty: Optional[float] = None
    unit: Optional[float] = None

    if price is not None and left:
        lt = [w["text"] for w in left]
        # Case A: rightmost money is the UNIT price: '... 2 x 12.90'  /  '... 2x 12.90'
        q = None
        if len(lt) >= 2 and re.fullmatch(r"[xX×*@]", lt[-1]) and re.fullmatch(r"\d{1,4}(?:\.\d{1,3})?", lt[-2]):
            q, cut = float(lt[-2]), len(lt) - 2
        elif re.fullmatch(r"\d{1,4}(?:\.\d{1,3})?[xX×*@]", lt[-1]):
            q, cut = float(lt[-1][:-1]), len(lt) - 1
        if q and q > 0:
            qty, unit, price = q, price, round(q * price, 2)
            left = left[:cut]

    if price is not None and qty is None and left:
        # Supermarket barcode column prints unit price first, then piece count.
        detail = re.fullmatch(r"(\d+[.,]\d{2})[*×x≠](\d+)", left[-1]["text"], re.I)
        if detail and int(detail[2]) > 0:
            unit, qty = float(detail[1].replace(",", ".")), float(detail[2])
            left = left[:-1]

    if price is not None and qty is None and left:
        # Case B: middle column 'qty x unit' before the total
        left_text = _join(left)
        last = None
        for last in QTY_EXPR.finditer(left_text):
            pass
        if last:
            q = float(last.group(1))
            u = clean(last.group(2), strict_decimal=True)
            if q > 0 and u:
                qty, unit = q, u
                left = _words_before_char(left, last.start())

    if price is not None and qty is None and len(left) >= 3:
        # Case C: 4 columns 'desc  qty  unit  total'
        u = clean(left[-1]["text"], strict_decimal=True)
        qs = left[-2]["text"].rstrip("xX*")
        if u is not None and re.fullmatch(r"\d{1,4}(?:\.\d{1,3})?", qs) and float(qs) > 0 \
                and abs(float(qs) * u - price) <= 0.06:
            qty, unit = float(qs), u
            left = left[:-2]

    if price is not None and qty is None and len(left) >= 2:
        # Case D: 'desc  unit  total' (qty implied by total / unit)
        u = clean(left[-1]["text"], strict_decimal=True)
        if u is not None and u > 0 and price > 0:
            q = price / u
            if abs(q - round(q)) < 0.02 and 1 <= round(q) <= 999:
                qty, unit = float(round(q)), u
                left = left[:-1]

    if price is not None and qty is None and len(left) >= 2:
        # Case E: 'desc      qty      total' (bare integer in its own column)
        last_w, prev_w = left[-1], left[-2]
        if re.fullmatch(r"\d{1,3}", last_w["text"]) and (last_w["left"] - prev_w["right"]) > 1.8 * med_h \
                and 1 <= int(last_w["text"]) <= 999:
            qty = float(last_w["text"])
            unit = round(price / qty, 2)
            left = left[:-1]

    # Serial / barcode / SKU tokens
    sku_parts: List[str] = []
    while left and (re.fullmatch(r"\d{5,14}", left[0]["text"])
                    or re.fullmatch(r"(?:SN|S/N|SKU|PLU|CODE|ART)[:#.]?\S*", left[0]["text"], re.I)):
        sku_parts.append(left[0]["text"])
        left = left[1:]
    while left and re.fullmatch(r"\d{7,14}", left[-1]["text"]):
        sku_parts.append(left[-1]["text"])
        left = left[:-1]

    left_text = _join(left)
    return {
        "price": price,
        "qty": qty,
        "unit": unit,
        "left": left_text,
        "alpha": _alpha(left_text),
        "sku": " ".join(sku_parts) or None,
        "bbox": bbox,
    }


# ----------------------------------------------------------------------------
# Main parser
# ----------------------------------------------------------------------------
def parse_receipt_rows(rows: List[Dict[str, Any]], clean: CleanFn) -> Dict[str, Any]:
    heights = [w["height"] for r in rows for w in r["words"] if _alpha(w["text"]) + sum(c.isdigit() for c in w["text"]) >= 2]
    heights.sort()
    med_h = float(heights[len(heights) // 2]) if heights else 24.0

    merchant: Optional[str] = None
    address: List[str] = []
    ssm = tin = invoice = date = None
    totals: Dict[str, Optional[float]] = {"subtotal": None, "tax": 0.0, "service": 0.0, "rounding": 0.0,
                                          "discount": 0.0, "total": None}

    items: List[Dict[str, Any]] = []
    boxes: List[Optional[Tuple[int, int, int, int]]] = []
    name_buf: List[str] = []
    sku_buf: Optional[str] = None
    pending_summary: Optional[str] = None
    state = "header"

    def add_item(name_text: str, a: Dict[str, Any], sku: Optional[str]) -> None:
        lead_qty, name = _clean_name(name_text)
        if _alpha(name) < 2 or a["price"] is None or a["price"] == 0:
            return
        qty = a["qty"] or lead_qty or 1.0
        unit = a["unit"] if a["unit"] is not None else round(a["price"] / qty, 2)
        items.append({
            "item_id": len(items) + 1,
            "raw_text": name,
            "sku": sku,
            "quantity": qty,
            "unit_price": unit,
            "total_price": round(a["price"], 2),
        })
        boxes.append(a["bbox"])

    for idx, row in enumerate(rows):
        t = row["text"].strip()
        if not t:
            continue

        if re.fullmatch(r"(?:Invoice|Receipt)", t, re.I) or re.match(r"^Payment type\s*:", t, re.I):
            continue
        if not items and not re.search(r"\d", t) and (
            re.match(r"^(?:item price|qty item|item qty)\b", t, re.I)
            or (state == "body" and re.fullmatch(r"(?:total|price)\s*\(MYR\)", t, re.I))
        ):
            state = "body"
            name_buf.clear()
            continue
        if SEPARATOR.match(t):
            name_buf, sku_buf = [], None
            if state == "header" and merchant:
                state = "body"
            continue

        # ---- Global metadata (any zone) ----
        is_meta = False
        date_text = re.sub(r"\b0ct\b", "Oct", t, flags=re.I)
        month_first = re.search(r"\b(" + "|".join(MONTHS) + r")[a-z]*\s+(\d{1,2})[,.]?\s*(20\d{2})", date_text, re.I)
        if month_first and not date:
            date = _parse_date(f"{month_first[2]} {month_first[1]} {month_first[3]} {t[month_first.end():]}")
            is_meta = bool(date)
        m = SSM_NEW.search(t) or SSM_OLD.search(t)
        if m and not ssm:
            ssm = m.group(0)
            before = t[:m.start()].rstrip(" ([-")
            if state == "header" and not merchant and _alpha(before) >= 3 and not HEADER_META.search(before):
                merchant = before
            is_meta = True
        m = TIN_RE.search(t)
        if m and not tin:
            tin = m.group(0)
            is_meta = True
        if not invoice:
            m = INVOICE_RE.search(t)
            if m and any(c.isdigit() for c in m.group(1)):
                invoice = re.sub(r"[—–]", "-", m.group(1)).strip("-").upper()
                is_meta = True
        if not date and (re.search(r"\b(?:DATE|TARIKH)\b", t, re.I) or DATE_NUM.search(t) or DATE_ISO.search(t) or DATE_TXT.search(t)):
            d = _parse_date(t)
            if d:
                date = d
                is_meta = True
        if date and date.endswith("T00:00:00") and re.search(r"\b(?:TIME|MASA)\b", t, re.I):
            tm = TIME_RE.search(t)
            if tm:
                hh, mm = int(tm.group(1)), int(tm.group(2))
                if tm.group(3) and tm.group(3).upper() == "PM" and hh < 12:
                    hh += 12
                date = f"{date[:10]}T{hh:02d}:{mm:02d}:00"
                is_meta = True
        if is_meta:
            if state == "header" and (invoice or date):
                pass  # still header until separator / first item
            continue

        if state == "header" and HEADER_META.search(t) and not merchant:
            continue
        if state == "body" and items:
            promo = re.match(r"^(?:PROMO|DISCOUNT|DISKAUN)\b.*?(-\s*\d+[.,]\d{2})(?:\s*[*×x]\s*(\d+))?\s*$", t, re.I)
            if promo:
                adjustment = round(float(promo[1].replace(" ", "").replace(",", ".")) * int(promo[2] or 1), 2)
                item = items[-1]
                item["discount"] = round(item.get("discount", 0) + adjustment, 2)
                gross = round(item["quantity"] * item["unit_price"], 2)
                if item["total_price"] == gross:
                    item["total_price"] = round(gross + adjustment, 2)
                continue
            if re.match(r"^PROMO\b", t, re.I) and "*" in t and not re.search(r"\s\d+[.,]\d{2}$", t):
                continue
        if state != "header" and FOOTER.search(t) and not any(rx.search(t) for _, rx in SUMMARY_KEYS):
            state = "footer"
            continue
        if state == "footer" and not any(rx.search(t) for _, rx in SUMMARY_KEYS) and not pending_summary:
            continue

        if NON_MONEY_TOTAL.search(t):
            # Side-by-side summaries can put an item count and a money label on one row.
            tail = t[NON_MONEY_TOTAL.search(t).end():]
            label = next((rx.search(tail) for _, rx in SUMMARY_KEYS if rx.search(tail)), None)
            if label:
                t = tail[label.start():]
            else:
                continue
        if re.match(r"^(?:lotal|fatal|jotal)\s+\d+[.,]\d{2}$", t, re.I) and state == "summary":
            t = "Total " + t.split()[-1]

        a = split_row(row, clean, med_h)

        # ---- Summary lines (price may be on the same or next line) ----
        key_hit = None
        for key, rx in SUMMARY_KEYS:
            if rx.search(t):
                key_hit = key
                break
        if key_hit and a["price"] is None and row["words"]:
            lv = clean(row["words"][-1]["text"], allow_negative=True, strict_decimal=False)
            if lv is not None:
                a["price"] = lv
        if key_hit and state != "header" or (key_hit in ("subtotal", "total") and state == "header" and a["price"] is not None):
            if key_hit == "tax" and a["price"] is not None and totals["total"] is not None and a["price"] >= totals["total"]:
                continue
            if a["price"] is None:
                pending_summary = key_hit
            else:
                val = a["price"]
                if key_hit == "rounding" and abs(val) > 0.10:
                    pass
                elif key_hit == "discount":
                    totals["discount"] = -abs(val)
                elif key_hit in ("subtotal", "total"):
                    totals[key_hit] = abs(val)
                else:
                    totals[key_hit] = val
                pending_summary = None
            state = "summary"
            name_buf = []
            continue

        if pending_summary and a["price"] is not None and a["alpha"] < 2:
            val = a["price"]
            totals[pending_summary] = abs(val) if pending_summary in ("subtotal", "total") else val
            pending_summary = None
            continue
        pending_summary = None

        if state == "summary":
            continue

        # ---- Header: merchant, address ----
        if state == "header":
            if a["price"] is None:
                if merchant is None:
                    if _alpha(t) >= 3 and not HEADER_META.search(t) and row.get("mean_conf", 80) >= 35:
                        merchant = re.sub(r"(?<=[A-Za-z])[!|](?=\s|$)", "I", t)
                        merchant = re.sub(r"[^A-Za-z0-9\s&.\-'()@]", "", merchant).strip()
                    continue
                if not address and COMPANY_SUFFIX.search(t) and not ADDRESS_HINT.search(t) and idx <= 4:
                    merchant = f"{merchant} {t}".strip()
                    continue
                if HEADER_META.search(t):
                    continue
                n_words = sum(1 for w in TABLE_WORDS.finditer(t))
                if n_words >= 2 and n_words * 2 >= len(t.split()):
                    state = "body"
                    continue
                if not (invoice or date) and (ADDRESS_HINT.search(t) or len(address) < 3):
                    address.append(t)
                    continue
                state = "body"  # text after invoice/date = first item's (long) name
            else:
                state = "body"

        # ---- Body: item assembly ----
        n_words = sum(1 for w in TABLE_WORDS.finditer(t))
        if a["price"] is None and n_words >= 2 and n_words * 2 >= len(t.split()):
            continue  # column header row
        if a["price"] is None:
            if HEADER_META.search(t):
                continue
            if a["alpha"] >= 2:
                name_buf.append(a["left"])
                name_buf = name_buf[-3:]
                if a["sku"]:
                    sku_buf = a["sku"]
            elif a["sku"]:
                sku_buf = a["sku"]
            continue

        sku = a["sku"] or sku_buf
        if a["alpha"] >= 2:
            add_item(" ".join(name_buf + [a["left"]]), a, sku)
        elif name_buf:
            add_item(" ".join(name_buf), a, sku)            # Layout A / C: name above, price below
        elif items and a["qty"] and abs(items[-1]["total_price"] - a["price"]) <= 0.06:
            items[-1]["quantity"], items[-1]["unit_price"] = a["qty"], a["unit"]  # breakdown under priced line
        elif items and a["price"] < 0:
            add_item("ITEM DISCOUNT", a, None)
        name_buf, sku_buf = [], None

    aligned_cash_summary(rows, totals)
    return {
        "header": {"company_name": merchant, "address": ", ".join(address) or None,
                   "ssm_no": ssm, "invoice_id": invoice, "date": date},
        "items": numbered_items(rows) or items,
        "summary": {**totals, "cash_paid": totals.get("cash_paid"), "change": totals.get("change")},
    }


def aligned_cash_summary(rows, totals):
    """Match ordered summary labels to their separate amount column on tilted paper."""
    labels = []
    values = []
    started = False
    for index, row in enumerate(rows):
        # Region boundaries matter: payment descriptions can also occur in the header.
        text = row['text']
        key = next((k for k, rx in SUMMARY_KEYS if rx.search(text)), None)
        if not started:
            if key != 'subtotal':
                continue
            started = True
            if index and re.match(r'^\d+\s+Q\w+', rows[index-1]['text'], re.I):
                values.extend(summary_amounts(rows[index-1]))
        if key:
            if key in labels:
                return
            labels.append(key)
        elif not re.fullmatch(r'[-\d.,\s]+', text):
            break
        values.extend(summary_amounts(row))
        if labels[-1] == 'change' and len(values) >= len(labels):
            break
    if len(values) != len(labels) or not {'subtotal','total','cash_paid','change'}.issubset(labels):
        return
    matched = dict(zip(labels, values))
    adjustment = sum(matched.get(k, 0) for k in ('rounding', 'tax', 'service', 'discount'))
    if abs(matched['subtotal'] + adjustment - matched['total']) > .005:
        return
    if abs(matched['cash_paid'] - abs(matched['change']) - matched['total']) > .005:
        return
    totals.update(matched)


def summary_amounts(row):
    return [float(w['text'].replace(',', '.')) for w in row['words']
            if re.fullmatch(r'-?\d+[.,]\d{2}', w['text'])]
