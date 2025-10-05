
from __future__ import annotations
from typing import Dict, Any, Tuple
import json, os

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

def load_config(path: str) -> Tuple[Dict[str, Any], str]:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    kind = "json"
    if path.endswith((".yml", ".yaml")):
        if yaml is None:
            raise RuntimeError("pyyaml is not installed; install to read YAML configs.")
        obj = yaml.safe_load(txt) or {}
        kind = "yaml"
    elif path.endswith(".json"):
        obj = json.loads(txt or "{}")
    elif path.endswith(".toml"):
        try:
            import tomllib  # py3.11+
            obj = tomllib.loads(txt)
            kind = "toml"
        except Exception as e:
            raise RuntimeError(f"toml parsing failed: {e}")
    else:
        # try json first, then yaml
        try:
            obj = json.loads(txt or "{}")
            kind = "json"
        except Exception:
            if yaml is None:
                raise RuntimeError("Unknown config format and PyYAML not installed.")
            obj = yaml.safe_load(txt) or {}
            kind = "yaml"
    if not isinstance(obj, dict):
        raise ValueError("Config root must be an object/dict.")
    return obj, kind

def save_config(obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith((".yml", ".yaml")):
        try:
            import yaml  # type: ignore
        except Exception:
            raise RuntimeError("pyyaml not installed; use .json or install pyyaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
