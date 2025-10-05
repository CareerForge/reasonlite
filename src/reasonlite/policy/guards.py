
from __future__ import annotations
from typing import Dict, Any, List
from .cot_policy import get_policy

def maybe_redact_trace_list(trace: List[str] | None) -> List[str] | None:
    pol = get_policy()
    if not pol.allow_store_traces:
        return None
    return trace

def redact_row_for_debug(row: Dict[str, Any]) -> Dict[str, Any]:
    pol = get_policy()
    if not pol.allow_store_traces:
        row = dict(row)
        row["teacher_trace"] = None
        row["pred_trace"] = None
    return row

def redact_pack_sample(obj: Dict[str, Any]) -> Dict[str, Any]:
    pol = get_policy()
    if pol.redact_in_exports:
        o = dict(obj)
        if "teacher_trace" in o:
            o["teacher_trace"] = None
        return o
    return obj
