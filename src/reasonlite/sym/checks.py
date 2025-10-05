from ..core.datamodels import TraceSample, ProbeResult
import sympy as sp

def equation_verifier(sample: TraceSample) -> ProbeResult:
    # toy: parse "What is A + B?" etc.
    txt = sample.input_text
    try:
        parts = txt.replace("What is", "").replace("?", "").strip().split()
        a, op, b = int(parts[0]), parts[1], int(parts[2])
        expr = None
        if op == '+': expr = a + b
        elif op == '-': expr = a - b
        elif op == '*': expr = a * b
        else: raise ValueError("op")
        ok = str(expr) == (sample.target_answer or "")
        return ProbeResult("equation_verifier", {"verified": 1.0 if ok else 0.0}, {})
    except Exception:
        return ProbeResult("equation_verifier", {"verified": 0.0}, {"error": "parse"})
