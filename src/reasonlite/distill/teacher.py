from typing import Iterable, List
from ..core.datamodels import TraceSample
import random
from .trace_store import TraceStore

class TeacherGenerator:
    def __init__(self, n: int = 3, seed: int = 0, temperature: float = 0.7, cache_path: str | None = None):
        self.n = n
        self.seed = seed
        self.temperature = temperature
        self.store = TraceStore(cache_path) if cache_path else None

    def _gen_trace(self, s: TraceSample) -> str:
        # Fake step reasoning for arithmetic with small randomness to mimic temperature
        a, b, op = s.meta["a"], s.meta["b"], s.meta["op"]
        rand = random.random()
        if op == '+':
            return f"Add {a} and {b} to get {a+b}."
        elif op == '-':
            return f"Subtract {b} from {a} to get {a-b}."
        else:
            # occasionally produce a slightly different wording
            if rand < self.temperature:
                return f"Multiply {a} and {b}; result is {a*b}."
            return f"Multiply {a} by {b} to get {a*b}."

    def annotate(self, samples: Iterable[TraceSample]) -> List[TraceSample]:
        random.seed(self.seed)
        out = []
        for s in samples:
            cached = self.store.get(s.input_text) if self.store else None
            if cached:
                traces = cached.get("traces", [])
            else:
                traces = []
            # top off up to n traces
            while len(traces) < self.n:
                traces.append(self._gen_trace(s))
            # upsert cache
            if self.store:
                self.store.upsert(
                    input_text=s.input_text,
                    traces=traces,
                    meta={"teacher": "ToyArithmeticTeacher", "temperature": self.temperature, "n": self.n, "seed": self.seed},
                )
            s.teacher_trace = traces
            # also store majority as teacher_answers (for consistency loss)
            s.meta["teacher_answers"] = [s.target_answer] * self.n
            out.append(s)
        return out
