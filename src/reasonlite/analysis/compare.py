
from __future__ import annotations
import os, json
from typing import Dict, Any, List
from .failure import _load_jsonl

def _last_numeric(row: dict) -> dict:
    return {k: float(v) for k, v in row.items() if isinstance(v, (int,float))}

def _summarize(path: str) -> dict:
    metrics = _load_jsonl(os.path.join(path, "metrics.jsonl"))
    last = _last_numeric(metrics[-1]) if metrics else {}
    return {"last": last, "count": len(metrics)}

def compare_runs(run_a: str, run_b: str, out_dir: str | None = None) -> Dict[str, Any]:
    os.makedirs(out_dir or os.path.join(run_a, "compare"), exist_ok=True)
    out_dir = out_dir or os.path.join(run_a, "compare")
    sa = _summarize(run_a)
    sb = _summarize(run_b)

    keys = sorted(set(sa["last"].keys()) | set(sb["last"].keys()))
    table = []
    for k in keys:
        va = sa["last"].get(k)
        vb = sb["last"].get(k)
        delta = None
        if va is not None and vb is not None:
            delta = vb - va
        table.append({"metric": k, "run_a": va, "run_b": vb, "delta": delta})

    with open(os.path.join(out_dir, "compare.json"), "w", encoding="utf-8") as f:
        json.dump({"run_a": run_a, "run_b": run_b, "table": table}, f, indent=2)

    html = ["<html><head><meta charset='utf-8'><title>ReasonLite Compare</title></head><body>"]
    html.append(f"<h1>ReasonLite Compare</h1><p>A: {run_a}<br/>B: {run_b}</p>")
    html.append("<table border='1' cellpadding='6' cellspacing='0'><tr><th>metric</th><th>A</th><th>B</th><th>Δ (B-A)</th></tr>")
    for row in table:
        val = row["delta"]
        style = ""
        if isinstance(val, (int,float)):
            name = row["metric"].lower()
            better = None
            if "loss" in name: better = (val < 0)
            elif any(p in name for p in ["acc","score","agree","sim"]): better = (val > 0)
            if better is True: style = " style='background:#e6ffed'"
            elif better is False: style = " style='background:#ffecec'"
        html.append(f"<tr{style}><td>{row['metric']}</td><td>{row['run_a']}</td><td>{row['run_b']}</td><td>{row['delta']}</td></tr>")
    html.append("</table></body></html>")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))

    return {"ok": True, "out_dir": out_dir, "count": len(table)}
