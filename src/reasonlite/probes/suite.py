
from __future__ import annotations
from typing import List, Dict, Tuple
from ..core.datamodels import TraceSample, ProbeResult
from .utils import parse_arith, needs_carry, needs_borrow, normalize

def _get_first_trace_line(lines: List[str]) -> str:
    if not lines: return ""
    return lines[0]

def probe_carry_borrow(sample: TraceSample, pred_answer: str, pred_trace: List[str]) -> ProbeResult:
    a, op, b = parse_arith(sample.input_text)
    if a is None: 
        return ProbeResult("carry_borrow", {"score": 1.0}, {"skipped": True})
    needs = None
    if op == "+":
        needs = needs_carry(a,b)
    elif op == "-":
        needs = needs_borrow(a,b)
    else:
        return ProbeResult("carry_borrow", {"score": 1.0}, {"irrelevant_op": op})
    # if no carry/borrow needed, consider trivially correct
    if not needs:
        return ProbeResult("carry_borrow", {"score": 1.0}, {"needed": False})
    # if needed, score = 1 if predicted answer equals target; else 0
    target = normalize(sample.target_answer or "")
    pred   = normalize(pred_answer or "")
    score = 1.0 if target == pred else 0.0
    return ProbeResult("carry_borrow", {"score": score}, {"needed": True})

def probe_op_alignment(sample: TraceSample, pred_trace: List[str]) -> ProbeResult:
    a, op, b = parse_arith(sample.input_text)
    if a is None: 
        return ProbeResult("op_alignment", {"score": 1.0}, {"skipped": True})
    op_word = {"+":"add","-":"subtract","*":"multiply","/":"divide"}.get(op, "")
    trace_text = normalize(" ".join(pred_trace))
    score = 1.0 if (op_word and op_word in trace_text) else 0.0
    return ProbeResult("op_alignment", {"score": score}, {"op_word": op_word})

def probe_redundancy(sample: TraceSample, pred_trace: List[str]) -> ProbeResult:
    txt = normalize(" ".join(pred_trace))
    toks = txt.split()
    if not toks:
        return ProbeResult("redundancy", {"score": 1.0}, {"empty": True})
    uniq = len(set(toks))
    ratio_unique = uniq / max(1, len(toks))
    # higher is better; consider >0.7 as good
    score = 1.0 if ratio_unique >= 0.7 else ratio_unique / 0.7
    return ProbeResult("redundancy", {"score": score}, {"unique_ratio": ratio_unique})

class ProbeRunner:
    def __init__(self, enabled: List[str] = None):
        self.enabled = enabled or ["carry_borrow", "op_alignment", "redundancy"]

    def run_batch(self, batch: List[TraceSample], answers: List[str], traces: List[List[str]]) -> Dict:
        agg: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for s, a, t in zip(batch, answers, traces):
            for name in self.enabled:
                if name == "carry_borrow":
                    res = probe_carry_borrow(s, a, t)
                elif name == "op_alignment":
                    res = probe_op_alignment(s, t)
                elif name == "redundancy":
                    res = probe_redundancy(s, t)
                else:
                    continue
                agg[name] = agg.get(name, 0.0) + float(res.scores.get("score", 0.0))
                counts[name] = counts.get(name, 0) + 1
        # average
        for k in list(agg.keys()):
            agg[k] = agg[k] / max(1, counts.get(k, 1))
        return agg
