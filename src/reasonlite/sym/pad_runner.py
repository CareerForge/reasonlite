
from __future__ import annotations
from typing import Iterable, List
from ..core.datamodels import TraceSample
from .solvers import SympyArithmeticSolver, PythonSandboxStub, SolverOutput

class SolverRunner:
    """Runs solvers to produce verified intermediate signals for each sample.
    The first successful solver output is recorded."""
    def __init__(self, use_sympy: bool = True, use_python: bool = True):
        self.use_sympy = use_sympy
        self.use_python = use_python
        self.sym = SympyArithmeticSolver() if use_sympy else None
        self.py = PythonSandboxStub() if use_python else None

    def annotate(self, samples: Iterable[TraceSample]) -> List[TraceSample]:
        out: List[TraceSample] = []
        for s in samples:
            solver_ans = None
            solver_steps = None
            if self.sym:
                r = self.sym.solve(s.input_text)
                if r.ok:
                    solver_ans = r.answer
                    solver_steps = r.steps
            if solver_ans is None and self.py:
                expr = s.input_text.lower().replace("what is", "").replace("?", "").strip()
                r = self.py.eval(expr)
                if r.ok:
                    solver_ans = r.answer
                    solver_steps = r.steps
            if solver_ans is not None:
                s.meta["solver_answer"] = solver_ans
                s.meta["solver_steps"] = solver_steps
            out.append(s)
        return out
