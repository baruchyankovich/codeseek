"""Tests for the sample store's pricing logic.

`test_apply_discount` fails on purpose -- it documents the known bug in
`store.pricing.apply_discount`. The CodeSeek agent is expected to find it.
"""

from store.pricing import apply_discount, calculate_subtotal, calculate_tax


def test_subtotal():
    items = [
        {"name": "Book", "price": 10.0, "quantity": 2},
        {"name": "Pen", "price": 5.0, "quantity": 1},
    ]
    assert calculate_subtotal(items) == 25.0


def test_tax():
    assert calculate_tax(100.0, 0.17) == 117.0


def test_apply_discount():
    # 20% off 100 should leave you paying 80. This FAILS today because of the bug:
    # apply_discount returns the discount amount (20) instead of the price after
    # discount (80).
    assert apply_discount(100.0, 20) == 80.0
