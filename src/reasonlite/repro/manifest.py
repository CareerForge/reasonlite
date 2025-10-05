
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
import os, sys, hashlib, json, platform, time, subprocess, pathlib

@dataclass
class RunManifest:
    created_at: str
    config: Dict[str, Any]
    config_hash: str
    code_hash: str
    data_hash: Optional[str]
    python: str
    platform: str
    packages: List[str]
    git: Dict[str, Any]
    seeds: Dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

def _hash_dir(root: str, suffixes=(".py", ".toml", ".md")) -> str:
    h = hashlib.sha256()
    root = os.path.abspath(root)
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.endswith(suffixes):
                p = os.path.join(dirpath, fn)
                try:
                    with open(p, "rb") as f:
                        h.update(f.read())
                except Exception:
                    pass
    return h.hexdigest()

def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()

def _hash_json(obj: Dict[str, Any]) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(s).hexdigest()

def _pip_freeze() -> List[str]:
    try:
        import pkg_resources  # type: ignore
        return sorted([str(d.as_requirement()) for d in pkg_resources.working_set])
    except Exception:
        try:
            out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=30)
            return [l.strip() for l in out.splitlines() if l.strip()]
        except Exception:
            return []

def _git_info() -> Dict[str, Any]:
    info = {"commit": None, "branch": None, "status": None, "is_repo": False}
    try:
        out = subprocess.check_output(["git", "rev-parse", "--is-inside-work-tree"], text=True, stderr=subprocess.STDOUT, timeout=2).strip()
        info["is_repo"] = (out == "true")
        if not info["is_repo"]:
            return info
        info["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=2).strip()
        try:
            info["branch"] = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, timeout=2).strip()
        except Exception:
            info["branch"] = None
        try:
            info["status"] = subprocess.check_output(["git", "status", "--porcelain"], text=True, timeout=2).strip()
        except Exception:
            info["status"] = None
    except Exception:
        pass
    return info

def build_manifest(runs_dir: str, config: Dict[str, Any], data_paths: Optional[List[str]] = None, seeds: Optional[Dict[str, Any]] = None) -> RunManifest:
    code_root = pathlib.Path(__file__).resolve().parents[2]  # repo root: /src/reasonlite/..
    code_hash = _hash_dir(str(code_root))
    config_hash = _hash_json(config)
    data_hash = None
    if data_paths:
        hh = hashlib.sha256()
        for p in data_paths:
            p = os.path.abspath(p)
            if os.path.isdir(p):
                for dirpath, _, filenames in os.walk(p):
                    for fn in sorted(filenames):
                        fp = os.path.join(dirpath, fn)
                        try:
                            hh.update(_hash_file(fp).encode("utf-8"))
                        except Exception:
                            pass
            elif os.path.exists(p):
                try:
                    hh.update(_hash_file(p).encode("utf-8"))
                except Exception:
                    pass
        data_hash = hh.hexdigest()
    man = RunManifest(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        config=config,
        config_hash=config_hash,
        code_hash=code_hash,
        data_hash=data_hash,
        python=sys.version.replace("\n"," "),
        platform=f"{platform.platform()} ({platform.machine()})",
        packages=_pip_freeze(),
        git=_git_info(),
        seeds=seeds or {},
    )
    os.makedirs(runs_dir, exist_ok=True)
    with open(os.path.join(runs_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        f.write(man.to_json())
    return man
