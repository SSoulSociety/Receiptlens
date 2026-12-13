"""Download the CORD v2 validation and test splits from Hugging Face.

    python scripts/download_cord.py                 # validation + test (~470 MB)
    python scripts/download_cord.py --splits test
    python scripts/download_cord.py --make-sample   # also refresh data/sample (10 validation receipts)

Output:
    data/cord/<split>/images/000.png ...
    data/cord/<split>/labels/000.json   (original CORD label + our converted label)

Source: https://huggingface.co/datasets/naver-clova-ix/cord-v2 (CC BY 4.0)
"""

import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from receiptlens.cord import gt_to_receipt  # noqa: E402

REPO = "naver-clova-ix/cord-v2"


def download_split(split: str, out_dir: Path) -> int:
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith(f"data/{split}-")]
    if not files:
        raise SystemExit(f"No files found for split '{split}'")
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    index = 0
    for f in sorted(files):
        print(f"Downloading {f} ...")
        local = hf_hub_download(REPO, f, repo_type="dataset")
        df = pd.read_parquet(local)
        for _, row in df.iterrows():
            name = f"{index:03d}"
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(out_dir / "images" / f"{name}.png")
            gt = json.loads(row["ground_truth"])
            label = {
                "image": f"{name}.png",
                "cord_gt_parse": gt["gt_parse"],
                "receipt": gt_to_receipt(gt["gt_parse"]).model_dump(),
            }
            (out_dir / "labels" / f"{name}.json").write_text(json.dumps(label, indent=2, ensure_ascii=False))
            index += 1
    print(f"{split}: saved {index} receipts to {out_dir}")
    return index


def make_sample(src: Path, dst: Path, n: int = 10) -> None:
    for sub in ("images", "labels"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for label in sorted((src / "labels").glob("*.json"))[:n]:
        shutil.copy(label, dst / "labels" / label.name)
        shutil.copy(src / "images" / f"{label.stem}.png", dst / "images" / f"{label.stem}.png")
    print(f"Sample: copied {n} receipts to {dst}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["validation", "test"], choices=["train", "validation", "test"])
    parser.add_argument("--make-sample", action="store_true")
    args = parser.parse_args()
    for split in args.splits:
        download_split(split, ROOT / "data" / "cord" / split)
    if args.make_sample:
        make_sample(ROOT / "data" / "cord" / "validation", ROOT / "data" / "sample")


if __name__ == "__main__":
    main()
