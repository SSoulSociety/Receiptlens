"""Convert CORD ground truth labels into our Receipt schema."""

from receiptlens.schema import RawItem, RawReceipt, Receipt


def _first(value) -> str | None:
    """CORD sometimes stores a field as a list (e.g. a name on two lines)."""
    if value is None:
        return None
    if isinstance(value, list):
        return " ".join(str(v) for v in value) if value else None
    return str(value)


def gt_to_receipt(gt_parse: dict) -> Receipt:
    menu = gt_parse.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    items = [
        RawItem(name=_first(m.get("nm")) or "", quantity=_first(m.get("cnt")), price=_first(m.get("price")))
        for m in menu
        if isinstance(m, dict) and m.get("nm")
    ]
    sub = gt_parse.get("sub_total") or {}
    total = gt_parse.get("total") or {}
    if isinstance(sub, list):
        sub = sub[0] if sub else {}
    if isinstance(total, list):
        total = total[0] if total else {}
    raw = RawReceipt(
        items=items,
        subtotal=_first(sub.get("subtotal_price")),
        tax=_first(sub.get("tax_price")),
        service=_first(sub.get("service_price")),
        discount=_first(sub.get("discount_price")),
        total=_first(total.get("total_price")),
    )
    return Receipt.from_raw(raw, split_quantity=False)
