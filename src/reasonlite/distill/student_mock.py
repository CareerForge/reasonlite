
from __future__ import annotations
from typing import List
from .api import Student

class MockStudent(Student):
    """A trivial student producing deterministic answers and traces.
    Multi-sample interfaces simply repeat the same prediction.
    """
    def predict_answer(self, inputs: List[str]) -> List[str]:
        outs = []
        for s in inputs:
            try:
                parts = s.replace("What is", "").replace("?", "").strip().split()
                a, op, b = int(parts[0]), parts[1], int(parts[2])
                if op == '+': outs.append(str(a + b))
                elif op == '-': outs.append(str(a - b))
                elif op == '*': outs.append(str(a * b))
                elif op == '/' and b != 0: outs.append(str(a / b))
                else: outs.append("0")
            except Exception:
                outs.append("0")
        return outs

    def predict_trace(self, inputs: List[str]) -> List[List[str]]:
        traces = []
        for s in inputs:
            try:
                parts = s.replace("What is", "").replace("?", "").strip().split()
                a, op, b = int(parts[0]), parts[1], int(parts[2])
                if op == '+': traces.append([f"Add {a} and {b} to get {a+b}."])
                elif op == '-': traces.append([f"Subtract {b} from {a} to get {a-b}."])
                elif op == '*': traces.append([f"Multiply {a} by {b} to get {a*b}."])
                else: traces.append(["Compute result."])
            except Exception:
                traces.append(["Compute result."])
        return traces

    # Multi-sample: repeat outputs (placeholder for stochastic sampling)
    def predict_answer_n(self, inputs: List[str], k: int) -> List[List[str]]:
        pred = self.predict_answer(inputs)
        return [pred for _ in range(k)]

    def predict_trace_n(self, inputs: List[str], k: int) -> List[List[List[str]]]:
        pred = self.predict_trace(inputs)
        return [pred for _ in range(k)]
