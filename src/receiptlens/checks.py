"""Check that the numbers on a receipt add up."""

from receiptlens.schema import Receipt


def _close(a: float, b: float) -> bool:
    # Allow rounding differences of 1 unit or 1 %.
    return abs(a - b) <= max(1.0, 0.01 * abs(b))


def find_problems(receipt: Receipt) -> list[str]:
    """Return a list of problems. An empty list means the receipt looks fine."""
    problems: list[str] = []
    if not receipt.items:
        problems.append("No items were found.")
    if receipt.total is None:
        problems.append("No total was found.")

    prices = [i.price for i in receipt.items if i.price is not None]
    if len(prices) < len(receipt.items):
        problems.append(f"{len(receipt.items) - len(prices)} item(s) have no price.")

    if prices:
        items_sum = sum(prices)
        if receipt.subtotal is not None:
            if not _close(items_sum, receipt.subtotal):
                problems.append(f"Items add up to {items_sum:,.2f}, but the subtotal is {receipt.subtotal:,.2f}.")
        elif receipt.total is not None:
            extras = (receipt.tax or 0) + (receipt.service or 0) - (receipt.discount or 0)
            if not (_close(items_sum, receipt.total) or _close(items_sum + extras, receipt.total)):
                problems.append(f"Items add up to {items_sum:,.2f}, but the total is {receipt.total:,.2f}.")

    if receipt.subtotal is not None and receipt.total is not None:
        expected = receipt.subtotal + (receipt.tax or 0) + (receipt.service or 0) - (receipt.discount or 0)
        # Some receipts print a subtotal that already includes tax, so accept that too.
        if not (_close(expected, receipt.total) or _close(receipt.subtotal, receipt.total)):
            problems.append(
                f"Subtotal + tax + service - discount = {expected:,.2f}, but the total is {receipt.total:,.2f}."
            )
    return problems
