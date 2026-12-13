"""Run every system on the CORD test split, one after the other.

    python scripts/run_test_suite.py

This is the final evaluation. Run it only once the system is frozen:
all design choices were made on the validation split.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    ["--method", "docling", "--tag", "final"],                           # main system (qwen2.5:3b + repair)
    ["--method", "docling", "--no-repair", "--tag", "final-norepair"],   # ablation: no self-check repair
    ["--method", "baseline", "--tag", "final"],                          # baseline: Tesseract + regex
    ["--method", "vlm", "--tag", "final"],                               # ablation: vision model only, no Docling
    ["--method", "docling", "--llm", "qwen2.5:7b", "--tag", "final"],    # larger LLM
]

for args in RUNS:
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--split", "test", *args]
    print(">>>", " ".join(args), flush=True)
    subprocess.run(cmd, check=False)
