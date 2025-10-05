
from __future__ import annotations
import itertools, random, os, json, time
from typing import Dict, Any, List, Iterable
from ..config.io import load_config
from ..recipes.math_slm.run import run_math_slm_with_cfg

def _product_grid(params: Dict[str, List[Any]]):
    keys = list(params.keys())
    for combo in itertools.product(*[params[k] for k in keys]):
        yield dict(zip(keys, combo))

def _random_grid(params: Dict[str, List[Any]], n: int, seed: int = 0):
    rng = random.Random(seed)
    items = list(params.items())
    for _ in range(n):
        conf = {}
        for k, vals in items:
            conf[k] = rng.choice(vals)
        yield conf

def sweep(config_path: str, runs_root: str, method: str = "grid", params: Dict[str, List[Any]] = None, samples: int = 10, seed: int = 0):
    base_cfg, _ = load_config(config_path)
    os.makedirs(runs_root, exist_ok=True)
    combos = list(_product_grid(params or {})) if method == "grid" else list(_random_grid(params or {}, n=samples, seed=seed))
    results = []
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    for i, overrides in enumerate(combos, 1):
        cfg = dict(base_cfg)
        cfg.update(overrides)
        name = cfg.get("name", f"exp_{i}")
        cfg["name"] = name
        cfg["runs_dir"] = os.path.join(runs_root, name)
        res = run_math_slm_with_cfg(cfg)
        final = res.get("train", {}).get("final", {})
        results.append({"name": name, "overrides": overrides, "final": final})
    out = {"started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "method": method, "results": results}
    with open(os.path.join(runs_root, "sweep_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
