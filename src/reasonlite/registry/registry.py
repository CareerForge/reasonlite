
from __future__ import annotations
import os, json, csv, time
from typing import Dict, Any, List

FIELDS = ["timestamp","name","runs_dir","recipe","code_hash","config_hash","final_loss","final_answer_acc"]

def _read_manifest(runs_dir: str):
    p = os.path.join(runs_dir, "run_manifest.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _read_final_metrics(runs_dir: str):
    p = os.path.join(runs_dir, "metrics.jsonl")
    if not os.path.exists(p):
        return {}
    try:
        last = None
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)
        if not last:
            return {}
        out = {}
        for k, v in last.items():
            if isinstance(v, (int, float)):
                out[k] = v
        return out
    except Exception:
        return {}

def register_run(runs_dir: str, registry_csv: str):
    os.makedirs(os.path.dirname(registry_csv) or ".", exist_ok=True)
    man = _read_manifest(runs_dir)
    cfg = man.get("config", {})
    metrics = _read_final_metrics(runs_dir)
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name": cfg.get("name") or os.path.basename(runs_dir),
        "runs_dir": runs_dir,
        "recipe": cfg.get("recipe", "unknown"),
        "code_hash": man.get("code_hash"),
        "config_hash": man.get("config_hash"),
        "final_loss": metrics.get("loss"),
        "final_answer_acc": metrics.get("answer_acc") or metrics.get("acc") or metrics.get("accuracy"),
    }
    write_header = not os.path.exists(registry_csv)
    with open(registry_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    return {"ok": True, "row": row, "registry": registry_csv}

def list_registry(registry_csv: str) -> Dict[str, Any]:
    if not os.path.exists(registry_csv):
        return {"rows": []}
    rows = []
    with open(registry_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return {"rows": rows}
