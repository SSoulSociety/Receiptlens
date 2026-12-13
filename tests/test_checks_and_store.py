from receiptlens import store
from receiptlens.checks import find_problems
from receiptlens.cord import gt_to_receipt
from receiptlens.schema import Item, Receipt

CORD_EXAMPLE = {
    "menu": [
        {"nm": "BASO TAHU", "unitprice": "43,181", "cnt": "1", "price": "43,181"},
        {"nm": "ES JERUK", "unitprice": "13.000", "cnt": "1", "price": "13,000"},
    ],
    "sub_total": {"subtotal_price": "56,181", "tax_price": "5,618"},
    "total": {"total_price": "61,799", "cashprice": "62,000", "changeprice": "201"},
}


def test_cord_label_is_converted():
    r = gt_to_receipt(CORD_EXAMPLE)
    assert [i.name for i in r.items] == ["BASO TAHU", "ES JERUK"]
    assert [i.price for i in r.items] == [43181, 13000]
    assert (r.subtotal, r.tax, r.total) == (56181, 5618, 61799)


def test_cord_single_item_dict():
    r = gt_to_receipt({"menu": {"nm": "PKT AYAM", "price": "33,000"}, "total": {"total_price": "36,300"}})
    assert len(r.items) == 1 and r.items[0].price == 33000


def test_correct_receipt_has_no_problems():
    assert find_problems(gt_to_receipt(CORD_EXAMPLE)) == []


def test_wrong_subtotal_is_flagged():
    r = Receipt(items=[Item(name="A", price=10), Item(name="B", price=20)], subtotal=50, total=50)
    problems = find_problems(r)
    assert any("subtotal" in p for p in problems)


def test_missing_total_is_flagged():
    r = Receipt(items=[Item(name="A", price=10)])
    assert "No total was found." in find_problems(r)


def test_store_roundtrip(tmp_path):
    db = tmp_path / "test.db"
    r = gt_to_receipt(CORD_EXAMPLE)
    rid = store.save_receipt(db, "x.png", "docling", r, [])
    rows = store.list_receipts(db)
    assert rows[0]["id"] == rid and rows[0]["total"] == 61799 and rows[0]["needs_review"] == 0
    assert len(store.list_items(db)) == 2
    store.delete_receipt(db, rid)
    assert store.list_receipts(db) == [] and store.list_items(db) == []
