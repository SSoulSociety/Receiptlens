"""Evaluate one method on a CORD split.

    python scripts/evaluate.py --method docling --split validation --limit 10
    python scripts/evaluate.py --method baseline --split test
    python scripts/evaluate.py --method docling --split test --llm qwen2.5:3b

Metrics
- field F1: micro F1 over (field, value) pairs. Fields are item name, item quantity,
  item price, subtotal, tax, service, discount and total. Names are compared in
  lower case with spaces collapsed; numbers after normalisation.
- item F1: the same, but only item fields.
- total accuracy: share of receipts where the total is exactly right.
- valid output rate: share of receipts where the pipeline returned a result.
- review flag precision / recall: does "needs review" catch receipts that really
  have a wrong total or wrong item prices?
- latency: median and p95 seconds per receipt.

Results are written to results/<run>.json (per receipt) and appended to results/summary.csv.
"""

import argparse
import csv
import dataclasses
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from receiptlens.config import get_settings  # noqa: E402
from receiptlens.cord import gt_to_receipt  # noqa: E402
from receiptlens.normalize import normalize_name  # noqa: E402
from receiptlens.pipeline import process  # noqa: E402
from receiptlens.schema import Receipt  # noqa: E402


def fields(r: Receipt, items_only: bool = False) -> Counter:
    c: Counter = Counter()
    for i in r.items:
        c[("name", normalize_name(i.name))] += 1
        if i.quantity is not None:
            c[("quantity", round(i.quantity, 2))] += 1
        if i.price is not None:
            c[("price", round(i.price, 2))] += 1
    if not items_only:
        for key in ("subtotal", "tax", "service", "discount", "total"):
            value = getattr(r, key)
            if value is not None:
                c[(key, round(value, 2))] += 1
    return c


def prf(tp: int, n_pred: int, n_gt: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def has_real_error(pred: Receipt, gt: Receipt) -> bool:
    wrong_total = pred.total is None or gt.total is None or abs(pred.total - gt.total) > 0.5
    prices = lambda r: sorted(round(i.price, 2) for i in r.items if i.price is not None)  # noqa: E731
    return wrong_total or prices(pred) != prices(gt)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["docling", "vlm", "hybrid", "baseline"], required=True)
    ap.add_argument("--split", default="validation", help="validation, test or sample")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--llm", default=None, help="override the LLM model for this run")
    ap.add_argument("--vlm", default=None, help="override the vision model for this run")
    ap.add_argument("--tag", default="", help="extra name for the run, e.g. prompt-v2")
    ap.add_argument("--no-repair", action="store_true", help="turn off the self-check repair step")
    args = ap.parse_args()

    settings = get_settings()
    if args.no_repair:
        settings = dataclasses.replace(settings, repair=False)
    if args.llm:
        settings = dataclasses.replace(settings, llm_model=args.llm)
    if args.vlm:
        settings = dataclasses.replace(settings, vlm_model=args.vlm)
    model = {"docling": settings.llm_model, "vlm": settings.vlm_model, "hybrid": settings.vlm_model, "baseline": "tesseract"}[args.method]

    data_dir = ROOT / "data" / ("sample" if args.split == "sample" else f"cord/{args.split}")
    labels = sorted((data_dir / "labels").glob("*.json"))[: args.limit]
    if not labels:
        raise SystemExit(f"No labels in {data_dir}. Run scripts/download_cord.py first.")

    rows, tp_all, np_all, ng_all, tp_it, np_it, ng_it = [], 0, 0, 0, 0, 0, 0
    for n, label_file in enumerate(labels, 1):
        label = json.loads(label_file.read_text(encoding="utf-8"))
        # Convert the original label again, so the ground truth always uses the current number rules.
        gt = gt_to_receipt(label["cord_gt_parse"]) if "cord_gt_parse" in label else Receipt.model_validate(label["receipt"])
        image = data_dir / "images" / label["image"]
        t = time.perf_counter()
        try:
            res = process(image, method=args.method, settings=settings)
            pred, problems, timings, error, repaired = res.receipt, res.problems, res.timings, None, res.repaired
        except Exception as e:  # count as a failed receipt, keep going
            pred, problems, timings, error, repaired = Receipt(), ["pipeline error"], {}, f"{type(e).__name__}: {e}", False
        timings.setdefault("total_s", time.perf_counter() - t)

        fp, fg = fields(pred), fields(gt)
        ip, ig = fields(pred, True), fields(gt, True)
        tp, ti = sum((fp & fg).values()), sum((ip & ig).values())
        tp_all, np_all, ng_all = tp_all + tp, np_all + sum(fp.values()), ng_all + sum(fg.values())
        tp_it, np_it, ng_it = tp_it + ti, np_it + sum(ip.values()), ng_it + sum(ig.values())
        total_ok = pred.total is not None and gt.total is not None and abs(pred.total - gt.total) <= 0.5
        rows.append(
            {
                "id": label_file.stem,
                "error": error,
                "field_f1": prf(tp, sum(fp.values()), sum(fg.values()))[2],
                "total_ok": total_ok,
                "flagged": bool(problems),
                "repaired": repaired,
                "real_error": has_real_error(pred, gt),
                "problems": problems,
                "timings": timings,
                "pred": pred.model_dump(),
                "gt": gt.model_dump(),
            }
        )
        print(f"[{n}/{len(labels)}] {label_file.stem}  F1={rows[-1]['field_f1']:.2f}  total_ok={total_ok}"
              f"  {timings['total_s']:.1f}s" + (f"  ERROR {error}" if error else ""))

    flagged = [r for r in rows if r["flagged"]]
    real = [r for r in rows if r["real_error"]]
    both = [r for r in rows if r["flagged"] and r["real_error"]]
    lat = [r["timings"]["total_s"] for r in rows if not r["error"]]
    summary = {
        "run": f"{args.method}_{args.split}_{model.replace(':', '-')}" + (f"_{args.tag}" if args.tag else ""),
        "method": args.method,
        "model": model,
        "split": args.split,
        "n": len(rows),
        "field_f1": round(prf(tp_all, np_all, ng_all)[2], 4),
        "field_precision": round(prf(tp_all, np_all, ng_all)[0], 4),
        "field_recall": round(prf(tp_all, np_all, ng_all)[1], 4),
        "item_f1": round(prf(tp_it, np_it, ng_it)[2], 4),
        "total_accuracy": round(sum(r["total_ok"] for r in rows) / len(rows), 4),
        "valid_output_rate": round(sum(not r["error"] for r in rows) / len(rows), 4),
        "repair": settings.repair and args.method != "baseline",
        "repaired_receipts": sum(r["repaired"] for r in rows),
        "flag_precision": round(len(both) / len(flagged), 4) if flagged else None,
        "flag_recall": round(len(both) / len(real), 4) if real else None,
        "latency_median_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(percentile(lat, 0.95), 2) if lat else None,
    }

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{summary['run']}.json").write_text(
        json.dumps({"summary": summary, "receipts": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Rebuild the summary table from all result files, so the columns always match.
    summaries = [json.loads(p.read_text(encoding="utf-8"))["summary"] for p in sorted(out.glob("*.json"))]
    columns = list(dict.fromkeys(k for s in summaries for k in s))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(summaries)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
