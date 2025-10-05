import os, json, shutil

def export_pack(run_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "run_dir": run_dir,
        "artifacts": ["metrics.jsonl"],
        "version": "0.1.0",
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    # copy metrics if exists
    src = os.path.join(run_dir, "metrics.jsonl")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(out_dir, "metrics.jsonl"))
