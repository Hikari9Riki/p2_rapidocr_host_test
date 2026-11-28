"""Read the separate columns of a numbered Item Price / Qty / Total table."""
import re
from decimal import Decimal


def numbered_items(rows):
    heading = None
    for i, row in enumerate(rows):
        if re.fullmatch(r'Item\s+Price\s+Qty(?:\s+Total\s*\(MYR\))?', row['text'], re.I):
            heading = i
            break
    if heading is None:
        return None
    header_words = rows[heading]['words'] + rows[heading+1]['words'] if heading+1 < len(rows) else []
    qty_header = next((w for w in header_words if w['text'].lower() == 'qty'), None)
    total_header = next((w for w in header_words if w['text'].lower().startswith('total')), None)
    if not qty_header or not total_header:
        return None
    right_boundary = (qty_header['right'] + total_header['left']) / 2
    left_boundary = qty_header['left'] - qty_header['height']
    items, prices = [], []
    for row in rows[heading+1:]:
        if re.search(r'\b(?:sub\s*total|subtal|grand\s+total)\b', row['text'], re.I):
            break
        left = ' '.join(w['text'] for w in row['words'] if w['left'] < left_boundary)
        name_column = ' '.join(w['text'] for w in row['words'] if w['left'] < right_boundary)
        m = re.fullmatch(r'(\d+)[.)]\s+(.+)', name_column)
        if m:
            if int(m[1]) != len(items)+1:
                return None
            items.append(dict(item_id=int(m[1]), raw_text=m[2], sku=None))
        elif items and re.fullmatch(r'\d+[.,]\d{2}', left):
            items[-1]['unit_price'] = float(left.replace(',', '.'))
        for w in row['words']:
            if w['left'] > right_boundary and re.fullmatch(r'\d+[.,]\d{2}', w['text']):
                prices.append(Decimal(w['text'].replace(',', '.')))
            if items and left_boundary <= w['left'] <= right_boundary and w['text'].isdigit():
                items[-1]['quantity'] = int(w['text'])
    if not items or len(prices) != len(items):
        return None
    for item, total in zip(items, prices):
        unit = Decimal(str(item.get('unit_price', 0)))
        qty = item.get('quantity', 1)
        if unit <= 0 or unit*qty != total:
            return None
        item.update(quantity=qty, total_price=float(total))
    return items
