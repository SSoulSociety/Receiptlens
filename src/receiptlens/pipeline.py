"""The full pipeline: check the input, read the receipt, extract data, check the numbers."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

from receiptlens import baseline, extract, ocr
from receiptlens.checks import find_problems
from receiptlens.config import Settings, get_settings
from receiptlens.normalize import parse_price
from receiptlens.schema import RawReceipt, Receipt

Method = Literal["docling", "vlm", "hybrid", "baseline"]
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}


class InputError(ValueError):
    """The input file cannot be used."""


@dataclass
class Result:
    receipt: Receipt
    problems: list[str]
    method: Method
    ocr_text: str | None
    timings: dict[str, float] = field(default_factory=dict)
    repaired: bool = False

    @property
    def needs_review(self) -> bool:
        return bool(self.problems)


def check_input(path: Path, settings: Settings) -> None:
    if not path.exists():
        raise InputError(f"File not found: {path}")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise InputError(f"Unsupported file type '{path.suffix}'. Use JPG or PNG.")
    size_mb = path.stat().st_size / 1_000_000
    if size_mb == 0:
        raise InputError("The file is empty.")
    if size_mb > settings.max_image_mb:
        raise InputError(f"The file is too large ({size_mb:.1f} MB, limit {settings.max_image_mb:.0f} MB).")
    try:
        with Image.open(path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as e:
        raise InputError("The file is not a valid image.") from e


def _fill_from_rules(raw: RawReceipt, ocr_text: str | None) -> RawReceipt:
    """If the LLM left a summary field empty, take it from the OCR text with simple rules."""
    if not ocr_text:
        return raw
    rules = baseline.parse_text(ocr_text)
    updates = {
        key: getattr(rules, key)
        for key in ("subtotal", "tax", "service", "discount", "total")
        if getattr(raw, key) is None and getattr(rules, key) is not None
    }
    # Small models often copy the total into the subtotal. If the receipt has no subtotal line, drop it.
    if raw.subtotal is not None and rules.subtotal is None and parse_price(raw.subtotal) == parse_price(raw.total):
        updates["subtotal"] = None
    return raw.model_copy(update=updates)


def process(path: Path | str, method: Method = "hybrid", settings: Settings | None = None) -> Result:
    settings = settings or get_settings()
    path = Path(path)
    timings: dict[str, float] = {}
    start = time.perf_counter()
    check_input(path, settings)

    if method == "baseline":
        t = time.perf_counter()
        ocr_text = baseline.read_text(path, settings.tesseract_cmd)
        timings["ocr_s"] = time.perf_counter() - t
        if not ocr_text.strip():
            raise InputError("No text was found in the image.")
        receipt = Receipt.from_raw(baseline.parse_text(ocr_text))
        timings["total_s"] = time.perf_counter() - start
        return Result(receipt, find_problems(receipt), method, ocr_text, timings)

    if method in ("docling", "hybrid"):
        t = time.perf_counter()
        ocr_text = ocr.image_to_text(path, settings.ocr_lang)
        timings["ocr_s"] = time.perf_counter() - t
        if not ocr_text:
            raise InputError("No text was found in the image.")
        if method == "docling":
            model, messages, num_ctx = settings.llm_model, extract.text_messages(ocr_text), 4096
        else:
            model, messages, num_ctx = settings.vlm_model, extract.hybrid_messages(path, ocr_text), 8192
    elif method == "vlm":
        ocr_text = None
        model, messages, num_ctx = settings.vlm_model, extract.image_messages(path), 8192
    else:
        raise ValueError(f"Unknown method: {method}")

    t = time.perf_counter()
    raw = _fill_from_rules(extract.run(settings, model, messages, num_ctx), ocr_text)
    timings["llm_s"] = time.perf_counter() - t
    receipt = Receipt.from_raw(raw)
    problems = find_problems(receipt)

    # Self-check: if the numbers do not add up, show the problems to the LLM once.
    # Keep the new answer only if it has fewer problems.
    repaired = False
    if problems and settings.repair:
        t = time.perf_counter()
        try:
            raw2 = _fill_from_rules(
                extract.run(settings, model, extract.repair_messages(messages, raw, problems), num_ctx), ocr_text
            )
            receipt2 = Receipt.from_raw(raw2)
            problems2 = find_problems(receipt2)
            if len(problems2) < len(problems):
                receipt, problems, repaired = receipt2, problems2, True
        except extract.ExtractionError:
            pass  # keep the first answer
        timings["repair_s"] = time.perf_counter() - t

    timings["total_s"] = time.perf_counter() - start
    return Result(receipt, problems, method, ocr_text, timings, repaired)
