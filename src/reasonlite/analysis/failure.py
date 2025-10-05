
from __future__ import annotations
import os, json
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class RunSummary:
    steps: int = 0
    last: Dict[str, float] = field(default_factory=dict)
    metrics: List[Dict[str, float]] = field(default_factory=list)
    keys: List[str] = field(default_factory=list)

def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out

def load_run(runs_dir: str) -> RunSummary:
    mpath = os.path.join(runs_dir, "metrics.jsonl")
    rows = _load_jsonl(mpath)
    keys = sorted({k for r in rows for k in r.keys()})
    last = rows[-1] if rows else {}
    # keep only numeric fields for plotting summaries
    last_num = {k: v for k, v in last.items() if isinstance(v, (int, float))}
    return RunSummary(steps=len(rows), last=last_num, metrics=rows, keys=keys)

def extract_series(summary: RunSummary, prefix_filters: List[str] | None = None) -> Dict[str, List[float]]:
    series: Dict[str, List[float]] = {}
    if not summary.metrics:
        return series
    for k in summary.keys:
        if k in ("epoch","iter"):  # skip structural
            continue
        if prefix_filters and not any(k.startswith(p) for p in prefix_filters):
            continue
        vals = []
        ok = True
        for r in summary.metrics:
            v = r.get(k, None)
            if v is None:
                v = float('nan')
            elif not isinstance(v, (int, float)):
                ok = False
                break
            vals.append(float(v))
        if ok:
            series[k] = vals
    return series

def top_fail_signals(summary: RunSummary) -> List[Tuple[str, float]]:
    """Return keys whose last value looks 'bad' based on name conventions."""
    if not summary.last:
        return []
    scores = []
    for k, v in summary.last.items():
        name = k.lower()
        if any(x in name for x in ["loss"]):
            scores.append((k, v))  # lower is better, we show raw
        elif any(x in name for x in ["acc","score","agree","sim"]):
            scores.append((k, 1.0 - v))  # invert to treat as 'failure'
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:10]

def aggregate(summary: RunSummary) -> Dict[str, Any]:
    last = summary.last
    tf = top_fail_signals(summary)
    return {
        "steps": summary.steps,
        "last": last,
        "top_failure_signals": tf,
    }
