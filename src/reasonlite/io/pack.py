
from __future__ import annotations
import os, json, hashlib, time, shutil, zipfile
from typing import Dict, Any, List, Optional
from ..policy.cot_policy import get_policy
from ..policy.guards import redact_pack_sample

PACK_VERSION = "0.1.0"

_DEFAULT_COLLECT = [
    "run_manifest.json",
    "metrics.jsonl",
    "examples_debug.jsonl",
    "trace_budget_report.json",
    "compression_metrics.jsonl",
    "backend_warning.txt",
    ("analysis/index.html", "analysis/index.html"),
]

README_MD = """# ReasonLite Pack

This archive contains everything needed to inspect and reuse a ReasonLite run.

## Contents
- `pack.json` — metadata (schema, version, checksums)
- `manifest/` — `run_manifest.json`, `policy.json`, `CONFIG_SNAPSHOT.json`
- `artifacts/` — metrics, analysis, reports
- `docs/` — `MODEL_CARD.md`, `PACK_README.md`

## Quick view
Open `artifacts/analysis/index.html` in a browser for charts.
"""

MODEL_CARD = """# Model/Run Card (ReasonLite)

- **Task**: Reasoning distillation and evaluation
- **Recipe**: See `pack.json:recipe` and `manifest/CONFIG_SNAPSHOT.json`
- **Policy**: See `manifest/policy.json`
- **Datasets**: See `pack.json:datasets`
- **Licensing**: See `manifest/CONFIG_SNAPSHOT.json:project_license` and `dataset_licenses`

## Intended use
- Reproduce metrics, inspect failure modes, and fine-tune further.

## Limitations
- Student behavior depends on chosen backend/model; this pack snapshots metrics, not weights.
"""

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def _safe_copy(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)

def build_pack(runs_dir: str, out_zip: Optional[str] = None, include_analysis: bool = True) -> Dict[str, Any]:
    """Collects run artifacts and writes a portable ReasonLite Pack zip."""
    runs_dir = os.path.abspath(runs_dir)
    assert os.path.isdir(runs_dir), f"runs_dir not found: {runs_dir}"
    policy = get_policy()

    # Prepare staging dir
    stage = os.path.join(runs_dir, "pack_stage")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(stage, exist_ok=True)

    manifest_dir = os.path.join(stage, "manifest")
    art_dir = os.path.join(stage, "artifacts")
    docs_dir = os.path.join(stage, "docs")
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(art_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    # Copy manifest + config
    man_src = os.path.join(runs_dir, "run_manifest.json")
    config_snapshot = {}
    if os.path.exists(man_src):
        _safe_copy(man_src, os.path.join(manifest_dir, "run_manifest.json"))
        try:
            with open(man_src, "r", encoding="utf-8") as f:
                config_snapshot = json.load(f).get("config", {})
        except Exception:
            config_snapshot = {}
    with open(os.path.join(manifest_dir, "policy.json"), "w", encoding="utf-8") as f:
        json.dump(policy.to_dict(), f, indent=2)
    with open(os.path.join(manifest_dir, "CONFIG_SNAPSHOT.json"), "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    # Copy artifacts
    collected: List[Dict[str, Any]] = []
    for item in _DEFAULT_COLLECT:
        rel, dst_rel = (item if isinstance(item, tuple) else (item, item))
        src = os.path.join(runs_dir, rel)
        if not os.path.exists(src):
            continue
        dst = os.path.join(art_dir, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        _safe_copy(src, dst)
        collected.append({"rel": dst_rel, "sha256": _sha256_file(dst)})

    # Include analysis dir assets if requested
    if include_analysis:
        src_dir = os.path.join(runs_dir, "analysis")
        if os.path.isdir(src_dir):
            # copy all files under analysis/
            for root, _, files in os.walk(src_dir):
                for fn in files:
                    src = os.path.join(root, fn)
                    dst_rel = os.path.relpath(src, runs_dir)
                    dst = os.path.join(art_dir, dst_rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    _safe_copy(src, dst)
                    collected.append({"rel": dst_rel, "sha256": _sha256_file(dst)})

    # Docs
    with open(os.path.join(docs_dir, "PACK_README.md"), "w", encoding="utf-8") as f:
        f.write(README_MD)
    with open(os.path.join(docs_dir, "MODEL_CARD.md"), "w", encoding="utf-8") as f:
        f.write(MODEL_CARD)

    # Pack metadata
    pack_meta = {
        "schema": "reasonlite.pack",
        "version": PACK_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir_basename": os.path.basename(runs_dir),
        "recipe": config_snapshot.get("recipe", "unknown"),
        "datasets": config_snapshot.get("dataset_licenses", []),
        "policy": policy.to_dict(),
        "artifacts": collected,
    }
    with open(os.path.join(stage, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(pack_meta, f, indent=2)

    # Create zip
    out_zip = out_zip or os.path.join(runs_dir, "pack", "reasonlite_pack.zip")
    os.makedirs(os.path.dirname(out_zip), exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(stage):
            for fn in files:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, stage)
                z.write(full, arc)

    return {"ok": True, "zip_path": out_zip, "meta": pack_meta}

def import_pack(zip_path: str, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Unzips a ReasonLite Pack into out_dir (default: alongside zip) and returns pack.json data."""
    assert os.path.exists(zip_path), f"zip not found: {zip_path}"
    out_dir = out_dir or os.path.join(os.path.dirname(zip_path), os.path.splitext(os.path.basename(zip_path))[0])
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    # load pack.json
    import json, os
    p = os.path.join(out_dir, "pack.json")
    meta = {}
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return {"ok": True, "out_dir": out_dir, "meta": meta}
