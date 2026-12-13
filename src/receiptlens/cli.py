"""Command line entry point.

    python -m receiptlens.cli process data/sample/images/000.png
    python -m receiptlens.cli process my_receipt.jpg --method vlm --save
    python -m receiptlens.cli list
"""

import argparse
import json
import sys

from receiptlens import store
from receiptlens.config import get_settings
from receiptlens.extract import ExtractionError
from receiptlens.pipeline import InputError, process


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="receiptlens", description="Read receipts and track spending.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("process", help="Read one receipt image")
    p.add_argument("image")
    p.add_argument("--method", choices=["hybrid", "vlm", "docling", "baseline"], default="hybrid")
    p.add_argument("--save", action="store_true", help="Save the result in the database")
    p.add_argument("--show-text", action="store_true", help="Also print the OCR text")
    sub.add_parser("list", help="List saved receipts")
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "list":
        for r in store.list_receipts(settings.db_path):
            flag = "REVIEW" if r["needs_review"] else "ok"
            print(f"#{r['id']:<4} {r['created_at']}  total={r['total']}  [{flag}]  {r['file_name']}")
        return 0

    try:
        result = process(args.image, method=args.method, settings=settings)
    except (InputError, ExtractionError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.show_text and result.ocr_text:
        print("--- OCR text ---\n" + result.ocr_text + "\n----------------")
    print(json.dumps(result.receipt.model_dump(), indent=2, ensure_ascii=False))
    print("Problems:", *(result.problems or ["none"]), sep="\n  - ")
    print("Timings:", {k: round(v, 2) for k, v in result.timings.items()})
    if args.save:
        rid = store.save_receipt(settings.db_path, args.image, result.method, result.receipt, result.problems)
        print(f"Saved as receipt #{rid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
