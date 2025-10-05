
from __future__ import annotations
import os, json
from typing import Optional
from ..analysis.failure import _load_jsonl

def log_run_to_mlflow(runs_dir: str, experiment: Optional[str] = None):
    try:
        import mlflow  # type: ignore
    except Exception:
        raise RuntimeError("mlflow not installed")
    if experiment:
        mlflow.set_experiment(experiment)
    with mlflow.start_run():
        metrics = _load_jsonl(os.path.join(runs_dir, "metrics.jsonl"))
        for step, row in enumerate(metrics):
            for k, v in row.items():
                if isinstance(v, (int,float)):
                    mlflow.log_metric(k, v, step=step)
        if os.path.exists(os.path.join(runs_dir, "analysis")):
            mlflow.log_artifacts(os.path.join(runs_dir, "analysis"), artifact_path="analysis")
        for fn in ("run_manifest.json","trace_budget_report.json","compression_metrics.jsonl"):
            p = os.path.join(runs_dir, fn)
            if os.path.exists(p):
                mlflow.log_artifact(p)
        mlflow.log_params({"runs_dir": runs_dir})
        return {"ok": True}
