"""A minimal in-memory inventory with stock tracking."""

from __future__ import annotations


class OutOfStockError(Exception):
    """Raised when trying to remove more units than are in stock."""


class Inventory:
    """Tracks how many units of each SKU are available."""

    def __init__(self) -> None:
        self._stock: dict[str, int] = {}

    def add_item(self, sku: str, quantity: int) -> None:
        """Add ``quantity`` units of ``sku`` to stock."""
        if quantity < 0:
            raise ValueError("quantity must be non-negative")
        self._stock[sku] = self._stock.get(sku, 0) + quantity

    def remove_item(self, sku: str, quantity: int) -> None:
        """Remove ``quantity`` units of ``sku``; raise if there aren't enough."""
        current = self._stock.get(sku, 0)
        if quantity > current:
            raise OutOfStockError(f"cannot remove {quantity} of {sku!r}; only {current} in stock")
        self._stock[sku] = current - quantity

    def in_stock(self, sku: str) -> bool:
        """Return True if at least one unit of ``sku`` is available."""
        return self._stock.get(sku, 0) > 0

    def quantity(self, sku: str) -> int:
        """Return the number of units of ``sku`` in stock (0 if unknown)."""
        return self._stock.get(sku, 0)

    def low_stock(self, threshold: int = 5) -> list[str]:
        """Return the SKUs whose stock is at or below ``threshold``."""
        return [sku for sku, qty in self._stock.items() if qty <= threshold]
