"""Log evaluation runs (results/*.json) to MLflow, so all runs can be compared in one place.

    python scripts/log_to_mlflow.py              # log every results/*.json that is not logged yet
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000

Each run gets its settings as parameters, the summary numbers as metrics, per-step
latency as metrics, and the full per-receipt JSON as an artifact.
"""

import json
import statistics
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("receiptlens")

logged = {r.data.tags.get("results_file") for r in mlflow.search_runs(output_format="list")}

for path in sorted((ROOT / "results").glob("*.json")):
    if path.name in logged:
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    s, receipts = data["summary"], data["receipts"]
    with mlflow.start_run(run_name=s["run"]):
        mlflow.set_tag("results_file", path.name)
        mlflow.log_params({k: s.get(k) for k in ("method", "model", "split", "n", "repair")})
        mlflow.log_metrics({k: v for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for step in ("ocr_s", "llm_s", "repair_s"):
            values = [r["timings"][step] for r in receipts if step in r.get("timings", {})]
            if values:
                mlflow.log_metric(f"{step}_median", statistics.median(values))
        mlflow.log_artifact(str(path))
    print(f"logged {path.name}")
