
from __future__ import annotations
from typing import List, Dict, Any

PERMISSIVE = {
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc-by 4.0", "cc-by",
}
COPYLEFT_OR_RESTRICTIVE = {
    "gpl", "gpl-3.0", "agpl", "agpl-3.0", "lgpl", "cc-by-sa", "cc-by-sa-4.0", "cc-by-nc", "cc-by-nc-sa",
}

def normalize(s: str) -> str:
    return s.strip().lower().replace("license:", "").replace(" ", "").replace("_", "-")

def check_dataset_licenses(dataset_licenses: List[str], strict: bool = True) -> Dict[str, Any]:
    """Very simple heuristic checker. Returns {ok: bool, flags: [...]}"""
    flags: List[str] = []
    if not dataset_licenses:
        if strict:
            flags.append("No dataset_licenses specified under strict mode.")
        return {"ok": len(flags) == 0, "flags": flags}

    for entry in dataset_licenses:
        # accept forms like "GSM8K: MIT" or "MIT"
        parts = entry.split(":")
        lic = parts[-1].strip()
        n = normalize(lic)
        if n in COPYLEFT_OR_RESTRICTIVE and strict:
            flags.append(f"Copyleft/restrictive license under strict policy: {entry}")
        elif n not in PERMISSIVE and strict:
            flags.append(f"Unknown/unspecified license treated as restrictive under strict policy: {entry}")
    return {"ok": len(flags) == 0, "flags": flags}
