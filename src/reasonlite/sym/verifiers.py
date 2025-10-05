
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import re
import sympy as sp

@dataclass
class VerifyResult:
    name: str
    score: float
    details: Dict[str, Any]

def _parse_arith(prompt: str):
    text = prompt.lower().replace("what is", "").replace("?", "").strip()
    m = re.search(r"(-?\d+)\s*([+\-*/x])\s*(-?\d+)", text)
    if not m:
        return None, None, None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == 'x':
        op = '*'
    return a, op, b

class EquationVerifier:
    """Symbolically check simple arithmetic prompts vs predicted answer."""
    def verify(self, prompt: str, pred_answer: Optional[str], pred_trace: List[str]) -> VerifyResult:
        a, op, b = _parse_arith(prompt)
        if a is None:
            return VerifyResult("equation", 0.0, {"skipped": True})
        try:
            if op == '+': val = a + b
            elif op == '-': val = a - b
            elif op == '*': val = a * b
            elif op == '/': val = sp.Rational(a, b)
            else: return VerifyResult("equation", 0.0, {"error": "op"})
            ok = str(val) == str(pred_answer)
            return VerifyResult("equation", 1.0 if ok else 0.0, {"gold": str(val), "pred": str(pred_answer)})
        except Exception as e:
            return VerifyResult("equation", 0.0, {"error": str(e)})

class TraceMathConsistency:
    """Sanity-check that the trace mentions the right operation and numbers."""
    def verify(self, prompt: str, pred_answer: Optional[str], pred_trace: List[str]) -> VerifyResult:
        a, op, b = _parse_arith(prompt)
        if a is None:
            return VerifyResult("trace_math_consistency", 0.0, {"skipped": True})
        txt = " ".join(pred_trace).lower()
        op_word = {"+":"add","-":"subtract","*":"multiply","/":"divide"}.get(op, "")
        has_nums = (str(a) in txt) and (str(b) in txt)
        has_op   = (op_word in txt) if op_word else True
        score = 1.0 if (has_nums and has_op) else 0.0
        return VerifyResult("trace_math_consistency", score, {"has_nums": has_nums, "has_op": has_op})

class Z3LogicVerifierStub:
    """Placeholder: attempts to import z3 and verify tautologies/consistency if present."""
    def __init__(self):
        try:
            import z3  # type: ignore
            self.z3 = z3
        except Exception:
            self.z3 = None

    def verify(self, prompt: str, pred_answer: Optional[str], pred_trace: List[str]) -> VerifyResult:
        if self.z3 is None:
            return VerifyResult("z3_logic", 0.0, {"error": "z3_not_available"})
        # For skeleton, just report availability
        return VerifyResult("z3_logic", 1.0, {"available": True})
