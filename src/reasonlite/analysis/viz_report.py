
from __future__ import annotations
import os, json
from typing import Dict, List, Any
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .failure import load_run, extract_series, aggregate

PREFERRED_PREFIX_GROUPS = [
    ["loss"],
    ["answer_", "trace_", "solver_", "consistency_", "contrastive_"],
    ["probe_"],
    ["verify_"],
]

def _plot_series(outdir: str, name: str, ys: List[float]):
    fig = plt.figure()
    xs = list(range(len(ys)))
    plt.plot(xs, ys)
    plt.title(name)
    plt.xlabel("step")
    plt.ylabel(name)
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

def build_report(runs_dir: str, out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.join(runs_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    summary = load_run(runs_dir)
    groups = []

    # Plot key groups to keep clutter down
    for prefixes in PREFERRED_PREFIX_GROUPS:
        ser = extract_series(summary, prefix_filters=prefixes)
        if not ser:
            continue
        # keep small group
        for name, ys in ser.items():
            if len(ys) == 0:
                continue
            _plot_series(out_dir, name, ys)
        groups.append({"prefixes": prefixes, "count": len(ser)})

    agg = aggregate(summary)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    # simple HTML
    imgs = [fn for fn in os.listdir(out_dir) if fn.endswith(".png")]
    imgs.sort()
    html = ["<html><head><meta charset='utf-8'><title>ReasonLite Analysis</title></head><body>"]
    html.append("<h1>ReasonLite Failure Analysis</h1>")
    html.append("<h2>Run summary</h2>")
    html.append(f"<pre>{json.dumps(agg, indent=2)}</pre>")
    html.append("<h2>Metrics over time</h2>")
    for im in imgs:
        html.append(f"<div><img src='{im}' alt='{im}' style='max-width: 960px;'></div><hr/>")
    html.append("</body></html>")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))

    return {"out_dir": out_dir, "images": imgs, "summary": agg}
