"""Group the receipts with a wrong total by the most likely cause.

    python scripts/error_report.py results/docling_test_qwen2.5-3b_final.json

The groups are a first, automatic sort. The failure cases in EVALUATION.md
were then checked by hand.
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from receiptlens.normalize import parse_price  # noqa: E402

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
split = data["summary"]["split"]
labels = ROOT / "data" / "cord" / split / "labels"


def digits(x: float) -> str:
    return str(int(round(x)))


groups: dict[str, list[str]] = {}
for r in data["receipts"]:
    if r["total_ok"]:
        continue
    pred, gt = r["pred"]["total"], r["gt"]["total"]
    cord = json.loads((labels / f"{r['id']}.json").read_text(encoding="utf-8"))["cord_gt_parse"]
    total_block = cord.get("total") or {}
    if isinstance(total_block, list):
        total_block = total_block[0] if total_block else {}
    payments = {parse_price(total_block.get(k)) for k in ("cashprice", "changeprice", "creditcardprice", "emoneyprice")}
    if r["error"]:
        cause = "pipeline error"
    elif gt is None:
        cause = "no total in the label"
    elif pred is None:
        cause = "total not found"
    elif pred in payments:
        cause = "payment line taken as total"
    elif r["pred"]["subtotal"] is not None and abs(pred - r["gt"]["subtotal"] if r["gt"]["subtotal"] else 1) < 1:
        cause = "subtotal taken as total"
    elif len(digits(pred)) != len(digits(gt)):
        cause = "digit added or dropped (OCR)"
    elif sum(a != b for a, b in zip(digits(pred), digits(gt))) == 1:
        cause = "one digit misread (OCR)"
    else:
        cause = "other"
    groups.setdefault(cause, []).append(r["id"])

wrong = sum(len(v) for v in groups.values())
print(f"Receipts with a wrong total: {wrong} of {len(data['receipts'])}")
for cause, ids in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"  {len(ids):3d}  {cause:32s} {', '.join(ids[:8])}{' ...' if len(ids) > 8 else ''}")
