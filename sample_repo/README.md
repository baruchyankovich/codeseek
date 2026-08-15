# Sample Store (CodeSeek demo target)

A deliberately tiny Python project used as the **default codebase** that the CodeSeek
agent answers questions about. It is self-contained so anyone can reproduce the demos and
evals without cloning a real repo.

## Layout
- `store/pricing.py` — subtotal, discount, VAT/tax, and order total.
- `store/inventory.py` — an in-memory `Inventory` with stock tracking.
- `store/cli.py` — a small command-line receipt printer.
- `tests/test_pricing.py` — unit tests. **One test fails on purpose**: there is a known
  bug in `apply_discount`, which makes this repo a realistic "find the bug" target.

Run its tests with:

```bash
python -m pytest        # from inside sample_repo/
```
