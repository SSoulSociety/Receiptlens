"""Per-field precision / recall for one evaluation run (results/<run>.json).

    python scripts/field_report.py results/docling_validation_qwen2.5-3b_v2.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from evaluate import fields  # noqa: E402

from receiptlens.schema import Receipt  # noqa: E402

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tp, n_pred, n_gt = defaultdict(int), defaultdict(int), defaultdict(int)
for r in data["receipts"]:
    fp, fg = fields(Receipt.model_validate(r["pred"])), fields(Receipt.model_validate(r["gt"]))
    for (key, _), n in fp.items():
        n_pred[key] += n
    for (key, _), n in fg.items():
        n_gt[key] += n
    for (key, _), n in (fp & fg).items():
        tp[key] += n

print(f"{'field':10} {'gt':>5} {'pred':>5} {'prec':>6} {'recall':>6}")
for key in ["name", "quantity", "price", "subtotal", "tax", "service", "discount", "total"]:
    p = tp[key] / n_pred[key] if n_pred[key] else 0
    rc = tp[key] / n_gt[key] if n_gt[key] else 0
    print(f"{key:10} {n_gt[key]:5d} {n_pred[key]:5d} {p:6.2f} {rc:6.2f}")
