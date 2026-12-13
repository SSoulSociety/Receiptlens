"""Error cases that must fail early, before any model is loaded."""

import pytest
from PIL import Image

from receiptlens.baseline import parse_text
from receiptlens.config import get_settings
from receiptlens.pipeline import InputError, process
from receiptlens.schema import Receipt


def test_missing_file(tmp_path):
    with pytest.raises(InputError, match="not found"):
        process(tmp_path / "nope.png")


def test_empty_file(tmp_path):
    f = tmp_path / "empty.png"
    f.write_bytes(b"")
    with pytest.raises(InputError, match="empty"):
        process(f)


def test_wrong_type(tmp_path):
    f = tmp_path / "receipt.pdf"
    f.write_bytes(b"%PDF-1.4")
    with pytest.raises(InputError, match="Unsupported"):
        process(f)


def test_broken_image(tmp_path):
    f = tmp_path / "broken.png"
    f.write_bytes(b"this is not an image")
    with pytest.raises(InputError, match="not a valid image"):
        process(f)


def test_valid_image_passes_input_check(tmp_path):
    from receiptlens.pipeline import check_input

    f = tmp_path / "ok.png"
    Image.new("RGB", (50, 50), "white").save(f)
    check_input(f, get_settings())


def test_ocr_cells_become_lines():
    from receiptlens.ocr import cells_to_lines

    cells = [
        ("16,500", 577, 550, 660, 580),
        ("REAL", 205, 553, 260, 581),
        ("GANACHE", 270, 552, 370, 582),
        ("13,000", 576, 582, 660, 612),
        ("EGG TART", 205, 587, 320, 615),
    ]
    assert cells_to_lines(cells) == ["REAL GANACHE | 16,500", "EGG TART | 13,000"]


def test_repair_step_is_used_only_when_it_helps(tmp_path, monkeypatch):
    """Fake the OCR and the LLM: the first answer has a wrong total, the repair fixes it."""
    from receiptlens import extract, ocr
    from receiptlens.schema import RawItem, RawReceipt

    img = tmp_path / "r.png"
    Image.new("RGB", (50, 50), "white").save(img)
    monkeypatch.setattr(ocr, "image_to_text", lambda path, langs: "TEA | 10,000\nTOTAL | 10,000")
    answers = [
        RawReceipt(items=[RawItem(name="TEA", price="10,000")], total="100,000"),
        RawReceipt(items=[RawItem(name="TEA", price="10,000")], total="10,000"),
    ]
    monkeypatch.setattr(extract, "run", lambda settings, model, messages, num_ctx: answers.pop(0))

    result = process(img)
    assert result.repaired and result.receipt.total == 10000 and result.problems == []


def test_baseline_parser():
    text = "2 NASI GORENG 50,000\nES TEH 8.000\nSUBTOTAL 58,000\nTAX 5,800\nTOTAL 63,800\nCASH 100,000"
    r = Receipt.from_raw(parse_text(text))
    assert [(i.name, i.quantity, i.price) for i in r.items] == [("NASI GORENG", 2, 50000), ("ES TEH", None, 8000)]
    assert (r.subtotal, r.tax, r.total) == (58000, 5800, 63800)


def test_baseline_parser_reads_docling_lines():
    text = "2 Serbu 1 | 40. 000\nTOTAL | 60,O00\nCASH | 60, 000"
    r = Receipt.from_raw(parse_text(text))
    assert [(i.name, i.price) for i in r.items] == [("Serbu 1", 40000)]
    assert r.total == 60000


def test_quantity_is_split_from_predicted_name_only():
    from receiptlens.cord import gt_to_receipt
    from receiptlens.schema import RawItem, RawReceipt

    pred = Receipt.from_raw(RawReceipt(items=[RawItem(name="2 Choco Bread", price="20.000")]))
    assert (pred.items[0].name, pred.items[0].quantity) == ("Choco Bread", 2)
    gt = gt_to_receipt({"menu": [{"nm": "1 TICKET", "price": "5,000"}]})
    assert gt.items[0].name == "1 TICKET"
