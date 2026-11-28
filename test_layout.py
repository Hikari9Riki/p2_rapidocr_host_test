import unittest

from layout_parser import aligned_cash_summary
from numbered_table import numbered_items


def row(*cells):
    words = [dict(text=t, left=x, right=x+len(t)*5, height=10) for x, t in cells]
    return dict(words=words, text=' '.join(w['text'] for w in words))


class ReceiptLayoutTests(unittest.TestCase):
    def test_total_from_previous_item_alongside_next_name(self):
        rows = [
            row((0, 'Item'), (24, 'Price'), (130, 'Qty')),
            row((250, 'Total(MYR)')),
            row((0, '1.'), (12, 'Milk')),
            row((0, '2.50'), (130, '2')),
            row((0, '2.'), (12, 'Hot'), (125, 'chocolate'), (250, '5.00')),
            row((0, '3.00'), (130, '1')),
            row((250, '3.00')),
            row((0, 'Subtotal'), (250, '8.00')),
        ]
        items = numbered_items(rows)
        self.assertEqual([(i['raw_text'], i['quantity'], i['total_price']) for i in items],
                         [('Milk', 2, 5.0), ('Hot chocolate', 1, 3.0)])
        # Missing evidence must leave the generic parser in charge.
        self.assertIsNone(numbered_items(rows[:6] + rows[7:]))

    def test_cash_shift_requires_independent_agreement(self):
        rows = [row((0, 'Subtotal'), (250, '10.00')), row((0, 'Total')),
                row((0, 'Cash'), (250, '10.00')), row((0, 'Change'), (250, '20.00'))]
        totals = {}
        aligned_cash_summary(rows + [row((250, '-9.00'))], totals)
        self.assertEqual(totals, {})
        aligned_cash_summary(rows + [row((250, '-10.00'))], totals)
        self.assertEqual(totals, dict(subtotal=10, total=10, cash_paid=20, change=-10))


if __name__ == '__main__':
    unittest.main()
