import pytest

from receiptlens.normalize import parse_count, parse_price


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("75,000", 75000),
        ("75.000", 75000),
        ("Rp 43.636", 43636),
        ("@20.000", 20000),
        ("1,234,567", 1234567),
        ("1 290 Ft", 1290),
        ("12,50", 12.5),
        ("12.50", 12.5),
        ("1.234,56", 1234.56),
        ("1,234.56", 1234.56),
        ("-19,000", -19000),
        ("(5,000)", -5000),
        ("0", 0),
        ("'52,0Q0", 52000),
        ("123,0j00", 123000),
        ("123 0Joo", 123000),
        ("1O,5OO", 10500),
        ("IDR 25.000", 25000),
        ("Rp. 50.000", 50000),
        ("", None),
        ("abc", None),
        (None, None),
    ],
)
def test_parse_price(text, expected):
    assert parse_price(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1 x", 1), ("x2", 2), ("3", 3), ("1.00xITEMS", 1), ("", None), (None, None)],
)
def test_parse_count(text, expected):
    assert parse_count(text) == expected
