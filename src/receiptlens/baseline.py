"""Baseline without an LLM: Tesseract OCR + regular expressions.

It reads the receipt line by line. A line that ends with a number is an item,
unless a keyword says it is a subtotal, tax, total or payment line.
"""

import re
from pathlib import Path

from receiptlens.schema import RawItem, RawReceipt

# A number at the end of the line. Allows OCR letters inside ("60,O00") and a space after a separator ("40. 000").
_PRICE_AT_END = re.compile(r"(-?\d(?:[.,]\s?|[\dOoQ])*)\s*$")
_QTY_AT_START = re.compile(r"^\s*(\d+)\s*[xX]?\s+")
_SKIP = re.compile(r"cash|change|kembali|tunai|card|debit|credit|bayar|payment|visa|master", re.I)
_SUBTOTAL = re.compile(r"sub\s*-?\s*total", re.I)
_TOTAL = re.compile(r"\btotal\b|\bjumlah\b|\bgrand\b", re.I)
_TAX = re.compile(r"\btax\b|\bpb1\b|\bppn\b|\bpajak\b|\bvat\b", re.I)
_SERVICE = re.compile(r"service|\bsvc\b|\bsc\b", re.I)
_DISCOUNT = re.compile(r"disc|diskon|potongan", re.I)


def read_text(path: Path, tesseract_cmd: str | None = None) -> str:
    import pytesseract
    from PIL import Image

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    try:
        return pytesseract.image_to_string(Image.open(path))
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError(
            "Tesseract is not installed. On Windows: winget install UB-Mannheim.TesseractOCR"
        ) from e


def parse_text(text: str) -> RawReceipt:
    receipt = RawReceipt()
    for line in text.splitlines():
        line = line.strip()
        m = _PRICE_AT_END.search(line)
        if not m or not any(c.isdigit() for c in m.group(1)):
            continue
        price, label = m.group(1), line[: m.start()].strip(" |")
        if _SKIP.search(label):
            continue
        if _SUBTOTAL.search(label):
            receipt.subtotal = price
        elif _TAX.search(label):
            receipt.tax = price
        elif _SERVICE.search(label):
            receipt.service = price
        elif _DISCOUNT.search(label):
            receipt.discount = price
        elif _TOTAL.search(label):
            receipt.total = receipt.total or price  # the first "total" line is usually the real one
        elif re.search(r"[A-Za-z]{2,}", label):
            q = _QTY_AT_START.match(label)
            name = label[q.end():] if q else label
            receipt.items.append(RawItem(name=name, quantity=q.group(1) if q else None, price=price))
    return receipt
