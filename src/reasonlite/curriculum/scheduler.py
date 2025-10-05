
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Callable, Tuple
import math

from ..core.datamodels import TraceSample

def _tok_len(s: str) -> int:
    return len((s or "").strip().split())

def _trace_len(trace: List[str] | None) -> int:
    if not trace: return 0
    return sum(_tok_len(t) for t in trace)

def _difficulty_heuristic(s: TraceSample) -> float:
    """Heuristic difficulty score in [0, 1], higher = harder.
    Components:
      - numbers magnitude (bigger -> harder)
      - carry/borrow need (if detectable)
      - teacher trace length (longer -> harder)
    """
    txt = (s.input_text or "").lower()
    # numeric magnitude proxy
    import re
    nums = [abs(int(x)) for x in re.findall(r"-?\d+", txt)]
    mag = 0.0
    if nums:
        m = max(nums)
        mag = min(1.0, math.log10(max(1, m)) / 3.0)  # log scale, cap ~1 around 1e3
    # carry/borrow
    carry = 0.0
    m = re.search(r"(-?\d+)\s*([+\-x*/])\s*(-?\d+)", txt)
    if m:
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        if op == '+':
            carry = 1.0 if (a % 10) + (b % 10) >= 10 else 0.0
        elif op == '-':
            carry = 1.0 if (a % 10) < (b % 10) else 0.0
        else:
            carry = 0.5 if op in ('*','x','/') else 0.0
    # trace length
    tlen = _trace_len(s.teacher_trace)
    tlen_norm = min(1.0, tlen / 30.0)  # 30 content tokens ~ hard
    # combine
    return 0.5 * mag + 0.3 * carry + 0.2 * tlen_norm

def _length_heuristic(s: TraceSample) -> float:
    """Length difficulty in [0,1]."""
    Lq = _tok_len(s.input_text)
    Lt = _trace_len(s.teacher_trace)
    L = Lq + 0.5 * Lt
    return min(1.0, L / 80.0)

def _solver_present(s: TraceSample) -> bool:
    return "solver_answer" in (s.meta or {})

@dataclass
class CurriculumConfig:
    mode: str = "none"   # none|easy2hard|short2long|solver_first|hybrid
    stages: int = 3      # number of curriculum phases
    shuffle_within: bool = True
    seed: int = 0
    frac_per_stage: float | None = None  # if set, take this fraction per stage, else auto-split

class CurriculumPlanner:
    """Determines an ordering of samples for curriculum learning."""
    def __init__(self, cfg: CurriculumConfig):
        self.cfg = cfg
        self._rng = __import__("random").Random(cfg.seed)

    def order(self, data: List[TraceSample]) -> List[TraceSample]:
        mode = self.cfg.mode
        if mode == "none" or not data:
            return data[:]

        if mode == "easy2hard":
            scored = [(1.0 - _difficulty_heuristic(s), i, s) for i, s in enumerate(data)]
            scored.sort(key=lambda x: (x[0], x[1]))
            ordered = [s for _,__,s in scored]

        elif mode == "short2long":
            scored = [((1.0 - _length_heuristic(s)), i, s) for i, s in enumerate(data)]
            scored.sort(key=lambda x: (x[0], x[1]))
            ordered = [s for _,__,s in scored]

        elif mode == "solver_first":
            with_solver = [s for s in data if _solver_present(s)]
            without = [s for s in data if not _solver_present(s)]
            # inside buckets: easy->hard
            with_solver.sort(key=lambda s: _difficulty_heuristic(s))
            without.sort(key=lambda s: _difficulty_heuristic(s))
            ordered = with_solver + without

        elif mode == "hybrid":
            # Start with solver_first, then within each bucket apply short2long
            with_solver = [s for s in data if _solver_present(s)]
            without = [s for s in data if not _solver_present(s)]
            with_solver.sort(key=lambda s: _length_heuristic(s))
            without.sort(key=lambda s: _length_heuristic(s))
            ordered = with_solver + without
        else:
            ordered = data[:]

        # stage slicing
        n = len(ordered)
        k = max(1, int(self.cfg.stages))
        chunks = []
        if self.cfg.frac_per_stage:
            taken = 0
            for _ in range(k):
                cnt = min(n - taken, int(n * float(self.cfg.frac_per_stage)))
                chunks.append(ordered[taken:taken+cnt])
                taken += cnt
            if taken < n:
                chunks.append(ordered[taken:])
        else:
            # equal split
            per = math.ceil(n / k)
            for i in range(0, n, per):
                chunks.append(ordered[i:i+per])

        out = []
        for ch in chunks:
            if self.cfg.shuffle_within:
                self._rng.shuffle(ch)
            out.extend(ch)
        return out
