"""Turn printed prices and quantities into numbers.

Receipts write numbers in many ways: "75,000", "75.000", "Rp 43.636",
"1 290 Ft", "12,50", "-19,000". The rules below are shared by the system and
by the evaluation, so both sides compare numbers in the same way.
"""

import re

_NUMBER_CHARS = re.compile(r"[^0-9.,\-]")
_CURRENCY = re.compile(r"\b(rp|idr|huf|ft|tl|try|eur|usd)\b\.?", re.I)
# Letters that OCR often reads instead of digits. "j" is a common speck of noise.
_OCR_DIGITS = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "l": "1", "I": "1", "i": "1",
                             "|": "1", "B": "8", "j": "", "J": ""})
_OCR_TOKEN = re.compile(r"[0-9OoQDlIiB|jJ.,]+")


def _fix_ocr_digits(s: str) -> str:
    """'52,0Q0' -> '52,000'. Only touches groups that already contain a digit."""
    return _OCR_TOKEN.sub(lambda m: m.group(0).translate(_OCR_DIGITS) if any(c.isdigit() for c in m.group(0))
                          else m.group(0), s)


def parse_price(text: str | float | int | None) -> float | None:
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip()
    if not s:
        return None
    s = _fix_ocr_digits(_CURRENCY.sub(" ", s)).strip()
    negative = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    # "1 290" -> "1290": a space between digits is a thousands separator.
    s = re.sub(r"(?<=\d)[  '](?=\d{3}\b)", "", s)
    s = _NUMBER_CHARS.sub("", s).replace("-", "")
    s = s.strip(".,")
    if not s or not any(c.isdigit() for c in s):
        return None

    has_dot, has_comma = "." in s, "," in s
    if has_dot and has_comma:
        # The separator that comes last is the decimal one.
        decimal = "." if s.rfind(".") > s.rfind(",") else ","
        thousands = "," if decimal == "." else "."
        s = s.replace(thousands, "").replace(decimal, ".")
    elif has_dot or has_comma:
        sep = "." if has_dot else ","
        parts = s.split(sep)
        # "75.000" or "1,234,567": groups of three digits mean thousands.
        if len(parts) > 2 or all(len(p) == 3 for p in parts[1:]):
            s = s.replace(sep, "")
        else:
            s = s.replace(sep, ".")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def parse_count(text: str | float | int | None) -> float | None:
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    match = re.search(r"\d+(?:[.,]\d+)?", str(text))
    if not match:
        return None
    return float(match.group(0).replace(",", "."))


def normalize_name(text: str) -> str:
    """Lowercase and collapse spaces, used when comparing item names."""
    return re.sub(r"\s+", " ", text).strip().lower()
