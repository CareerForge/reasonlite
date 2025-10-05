from __future__ import annotations
from typing import List, Tuple
from .api import CompressionReport
from .metrics import token_len, token_set, jaccard

class SummarizeCoT:
    """Collapse multiple steps into a single concise sentence (rule-based stub)."""
    def __init__(self, max_chars: int = 120):
        self.max_chars = max_chars

    def _summarize(self, steps: List[str]) -> str:
        # naive heuristic: keep numbers & operation words, compose one sentence
        text = " ".join(steps)
        words = text.split()
        salient = []
        keep = {"add","plus","sum","subtract","minus","difference","multiply","times","product","divide","quotient","equals","result","get"}
        for w in words:
            lw = w.lower().strip(".,;!")
            if lw.isdigit() or lw in keep:
                salient.append(lw)
        sent = " ".join(salient) or (steps[0] if steps else "")
        sent = sent[: self.max_chars]
        if not sent.endswith("."): sent += "."
        return sent

    def __call__(self, steps: List[str]) -> Tuple[List[str], CompressionReport]:
        if not steps:
            return [], CompressionReport(0,0,1.0,1.0,{"summary": ""})
        summary = self._summarize(steps)
        original = steps
        compressed = [summary]
        o_len = token_len(original)
        c_len = token_len(compressed)
        ratio = (c_len / o_len) if o_len > 0 else 1.0
        fid = jaccard(token_set(compressed), token_set(original))
        rep = CompressionReport(o_len, c_len, ratio, fid, {"summary": summary})
        return compressed, rep
