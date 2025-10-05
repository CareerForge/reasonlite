
from __future__ import annotations
from typing import List, Dict
from .verifiers import EquationVerifier, TraceMathConsistency, Z3LogicVerifierStub, VerifyResult
from ..core.datamodels import TraceSample

class VerifierRunner:
    def __init__(self, enabled: List[str] | None = None, mode: str = "online"):
        self.enabled = enabled or ["equation", "trace_math_consistency"]
        self.mode = mode
        self.eq = EquationVerifier() if "equation" in self.enabled else None
        self.tr = TraceMathConsistency() if "trace_math_consistency" in self.enabled else None
        self.z3 = Z3LogicVerifierStub() if "z3_logic" in self.enabled else None

    def run_batch(self, batch: List[TraceSample], answers: List[str], traces: List[List[str]]) -> Dict[str, float]:
        agg: Dict[str, float] = {}
        count: Dict[str, int] = {}
        for s, a, t in zip(batch, answers, traces):
            for name in self.enabled:
                if name == "equation" and self.eq:
                    r: VerifyResult = self.eq.verify(s.input_text, a, t)
                elif name == "trace_math_consistency" and self.tr:
                    r = self.tr.verify(s.input_text, a, t)
                elif name == "z3_logic" and self.z3:
                    r = self.z3.verify(s.input_text, a, t)
                else:
                    continue
                agg[name] = agg.get(name, 0.0) + float(r.score)
                count[name] = count.get(name, 0) + 1
        for k in list(agg.keys()):
            agg[k] = agg[k] / max(1, count.get(k, 1))
        return agg
