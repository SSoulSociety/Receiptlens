"""Data models.

The LLM fills `RawReceipt`: it copies numbers exactly as printed (as text).
Our own code then turns the text into numbers (`Receipt`). Small models are
bad at number formats like "75,000" vs "75.000", so we do not let them do it.
"""

import re

from pydantic import BaseModel, Field

from receiptlens.normalize import parse_count, parse_price


class RawItem(BaseModel):
    name: str = Field(description="Item name as printed on the receipt")
    quantity: str | None = Field(None, description="Quantity as printed, e.g. '2', '1 x', 'x1'")
    price: str | None = Field(None, description="Line total for this item, exactly as printed, e.g. '75,000'")


class RawReceipt(BaseModel):
    items: list[RawItem] = Field(default_factory=list, description="Bought items, in order. No payment lines.")
    subtotal: str | None = Field(None, description="Subtotal exactly as printed, or null")
    tax: str | None = Field(None, description="Tax amount exactly as printed, or null")
    service: str | None = Field(None, description="Service charge exactly as printed, or null")
    discount: str | None = Field(None, description="Discount on the whole receipt exactly as printed, or null")
    total: str | None = Field(None, description="Final total to pay exactly as printed, or null")


class Item(BaseModel):
    name: str
    quantity: float | None = None
    price: float | None = None


class Receipt(BaseModel):
    items: list[Item] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float | None = None
    service: float | None = None
    discount: float | None = None
    total: float | None = None

    @classmethod
    def from_raw(cls, raw: RawReceipt, split_quantity: bool = True) -> "Receipt":
        """split_quantity: move a number at the start of a predicted name into quantity.
        Turned off for ground truth labels, which are already clean."""
        items = []
        for i in raw.items:
            name, quantity = (i.name or "").strip(), parse_count(i.quantity)
            # "2 Choco Bread" or "2x Choco Bread": the number at the start is the quantity.
            m = re.match(r"^(\d{1,3})\s*[xX]?\s+(\S.*)$", name) if split_quantity else None
            if m:
                name = m.group(2).strip()
                quantity = quantity if quantity is not None else float(m.group(1))
            if name:
                items.append(Item(name=name, quantity=quantity, price=parse_price(i.price)))
        return cls(
            items=items,
            subtotal=parse_price(raw.subtotal),
            tax=parse_price(raw.tax),
            service=parse_price(raw.service),
            discount=abs(d) if (d := parse_price(raw.discount)) is not None else None,
            total=parse_price(raw.total),
        )
