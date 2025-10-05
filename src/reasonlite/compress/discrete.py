from __future__ import annotations
from typing import List, Tuple
from .api import CompressionReport
from .metrics import token_len, token_set, jaccard

KEY_TOKENS = {"add","plus","+","sum","subtract","minus","-","difference","multiply","times","*","product","divide","/","equals","=","result"}

class PruneByHeuristics:
    """Keep salient steps (first step + any step containing key tokens/digits)."""
    def __init__(self, max_steps: int = 1):
        self.max_steps = max_steps

    def __call__(self, steps: List[str]) -> Tuple[List[str], CompressionReport]:
        if not steps:
            return [], CompressionReport(0, 0, 1.0, 1.0, {"kept": []})
        original = steps
        kept = []
        # always keep first step
        if original:
            kept.append(original[0])
        # include more salient steps up to max_steps
        for s in original[1:]:
            low = s.lower()
            if any(t in low for t in KEY_TOKENS) or any(ch.isdigit() for ch in low):
                kept.append(s)
            if len(kept) >= self.max_steps:
                break
        o_len = token_len(original)
        c_len = token_len(kept)
        ratio = (c_len / o_len) if o_len > 0 else 1.0
        fid = jaccard(token_set(kept), token_set(original))
        rep = CompressionReport(original_len=o_len, compressed_len=c_len, compression_ratio=ratio, step_fidelity=fid, details={"kept": kept})
        return kept, rep
