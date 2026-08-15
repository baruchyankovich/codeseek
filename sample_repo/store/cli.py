"""A tiny command-line receipt printer for the sample store."""

from __future__ import annotations

import argparse

from .pricing import calculate_subtotal, calculate_total

# A fixed demo cart so the CLI runs with no arguments.
DEMO_CART = [
    {"name": "Notebook", "price": 12.0, "quantity": 3},
    {"name": "Pen", "price": 2.5, "quantity": 4},
    {"name": "Backpack", "price": 89.0, "quantity": 1},
]


def print_receipt(items: list[dict], discount_percent: float = 0) -> None:
    """Print each line item, the subtotal, and the taxed total."""
    for item in items:
        line_total = item["price"] * item["quantity"]
        print(f"{item['name']:<12} {item['quantity']} x {item['price']:>6.2f} = {line_total:>7.2f}")
    print("-" * 32)
    print(f"{'Subtotal':<12} {calculate_subtotal(items):>19.2f}")
    print(f"{'Total (incl. tax)':<12} {calculate_total(items, discount_percent):>14.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a receipt for the demo cart.")
    parser.add_argument("--discount", type=float, default=0, help="discount percent, e.g. 10")
    args = parser.parse_args()
    print_receipt(DEMO_CART, args.discount)


if __name__ == "__main__":
    main()
