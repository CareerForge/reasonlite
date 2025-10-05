
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

@dataclass
class PolicyConfig:
    # CoT storage/emit controls
    allow_store_traces: bool = True         # write traces to disk (cache, debug, exports)
    allow_emit_traces: bool = True          # allow students to emit rationales
    allow_eval_with_traces: bool = True     # eval harness may read/compare traces
    redact_in_exports: bool = False         # if true, exported packs scrub traces
    # Provenance/licensing
    license_mode: str = "strict"            # strict|permissive
    project_license: str = "Apache-2.0"
    dataset_licenses: List[str] = None      # e.g., ["GSM8K: MIT", "HotpotQA: CC BY-SA 4.0"]
    allowed_trace_sources: List[str] = None # e.g., ["synthetic","human"] (omit "third_party" by default)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# Global policy state (simple module-level singleton)
_CURRENT: PolicyConfig = PolicyConfig(
    dataset_licenses=[],
    allowed_trace_sources=["synthetic","human"],
)

def set_policy(cfg: PolicyConfig | Dict[str, Any] | None):
    global _CURRENT
    if cfg is None:
        _CURRENT = PolicyConfig(dataset_licenses=[], allowed_trace_sources=["synthetic","human"])
        return _CURRENT
    if isinstance(cfg, dict):
        # Merge with defaults
        base = PolicyConfig(dataset_licenses=[], allowed_trace_sources=["synthetic","human"])
        for k, v in cfg.items():
            if hasattr(base, k):
                setattr(base, k, v)
        _CURRENT = base
    else:
        _CURRENT = cfg
    return _CURRENT

def get_policy() -> PolicyConfig:
    return _CURRENT
