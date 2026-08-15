"""Pricing logic: subtotal, discount, tax, and the final order total.

Prices are plain floats for simplicity (a real system would use integer cents / Decimal).
"""

from __future__ import annotations

DEFAULT_TAX_RATE = 0.17  # Israeli VAT


def calculate_subtotal(items: list[dict]) -> float:
    """Sum ``price * quantity`` over all line items.

    Each item is a dict like ``{"name": "Book", "price": 40, "quantity": 2}``.
    """
    return sum(item["price"] * item["quantity"] for item in items)


def apply_discount(price: float, percent: float) -> float:
    """Return ``price`` after applying a ``percent`` discount (e.g. 20 -> 20% off).

    KNOWN BUG: this returns the discount *amount* instead of the discounted *price*.
    For a 20% discount on 100 it returns 20 (the saving) rather than 80 (what you pay).
    The fix is ``return price - discount``. The failing test in tests/test_pricing.py
    documents this.
    """
    discount = price * percent / 100
    return discount


def calculate_tax(price: float, rate: float = DEFAULT_TAX_RATE) -> float:
    """Return ``price`` with tax added at ``rate`` (default 17% VAT)."""
    return price * (1 + rate)


def calculate_total(
    items: list[dict],
    discount_percent: float = 0,
    tax_rate: float = DEFAULT_TAX_RATE,
) -> float:
    """Compute the grand total: subtotal, optional discount, then tax. Rounded to cents."""
    subtotal = calculate_subtotal(items)
    discounted = apply_discount(subtotal, discount_percent) if discount_percent else subtotal
    return round(calculate_tax(discounted, tax_rate), 2)

