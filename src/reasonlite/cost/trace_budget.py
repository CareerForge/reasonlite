
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import math

from ..core.datamodels import TraceSample

def _simple_tok_len(text: str) -> int:
    return len((text or "").strip().split())

def _sum_trace_tokens(trace: List[str] | None, tokenizer: str = "simple") -> int:
    if not trace:
        return 0
    if tokenizer == "simple":
        return sum(_simple_tok_len(t) for t in trace)
    elif tokenizer == "tiktoken":
        try:
            import tiktoken  # type: ignore
            enc = tiktoken.get_encoding("cl100k_base")
            return sum(len(enc.encode(t)) for t in trace)
        except Exception:
            return sum(_simple_tok_len(t) for t in trace)
    else:
        return sum(_simple_tok_len(t) for t in trace)

@dataclass
class BudgetReport:
    tokenizer: str
    per_sample_max: int
    batch_max: int
    run_max: int
    token_rate_per_1k: float
    totals: Dict[str, float] = field(default_factory=dict)
    details: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self):
        return {
            "tokenizer": self.tokenizer,
            "per_sample_max": self.per_sample_max,
            "batch_max": self.batch_max,
            "run_max": self.run_max,
            "token_rate_per_1k": self.token_rate_per_1k,
            "totals": self.totals,
            "details": self.details,
        }

@dataclass
class TraceBudgetConfig:
    tokenizer: str = "simple"        # simple|tiktoken
    per_sample_max: int = 128        # max trace tokens kept per sample
    batch_max: int = 4096            # cap for sum of traces in one batch (pre-train)
    run_max: int = 200_000           # overall budget across dataset
    token_rate_per_1k: float = 0.0   # USD per 1k tokens (to log est. cost)
    strategy: str = "truncate"       # truncate|drop
    apply_to_eval: bool = False      # apply to eval set as well

class TraceBudgetController:
    """Controls total trace tokens via per-sample, per-batch, and run-level budgets.
    Strategy:
      - Per-sample cap: keep leading steps until cap.
      - Per-batch cap: greedily keep samples until cap; if exceeded, either truncate last sample or drop (strategy).
      - Run cap: greedily process samples until cap; then truncate/drop remaining according to strategy.
    Note: Only modifies teacher_trace (teacher-side rationale)."""
    def __init__(self, cfg: TraceBudgetConfig):
        self.cfg = cfg
        self.remaining = max(0, int(cfg.run_max))
        self.report = BudgetReport(
            tokenizer=cfg.tokenizer,
            per_sample_max=cfg.per_sample_max,
            batch_max=cfg.batch_max,
            run_max=cfg.run_max,
            token_rate_per_1k=cfg.token_rate_per_1k,
            totals={"train_trace_tokens": 0, "eval_trace_tokens": 0, "train_cost_est_usd": 0.0, "eval_cost_est_usd": 0.0},
            details=[],
        )

    def _cap_trace_steps(self, steps: List[str]) -> List[str]:
        cap = self.cfg.per_sample_max
        if cap <= 0:
            return []
        kept = []
        total = 0
        for st in steps:
            tl = _sum_trace_tokens([st], tokenizer=self.cfg.tokenizer)
            if total + tl <= cap:
                kept.append(st)
                total += tl
            else:
                if self.cfg.strategy == "truncate":
                    budget = max(0, cap - total)
                    if budget > 0:
                        words = (st or "").split()
                        kept.append(" ".join(words[:budget]))
                        total += min(budget, len(words))
                break
        return kept

    def _apply_run_cap(self, samples: List[TraceSample], split: str) -> List[TraceSample]:
        out: List[TraceSample] = []
        for s in samples:
            steps = s.teacher_trace or []
            steps = self._cap_trace_steps(steps)
            tokens = _sum_trace_tokens(steps, tokenizer=self.cfg.tokenizer)
            if self.remaining - tokens >= 0:
                s.teacher_trace = steps
                self.remaining -= tokens
                out.append(s)
                self._accumulate(tokens, split)
            else:
                if self.cfg.strategy == "truncate" and self.remaining > 0:
                    flat = " ".join(steps).split()[: self.remaining]
                    if flat:
                        s.teacher_trace = [" ".join(flat)]
                        tokens = len(flat)
                        self.remaining -= tokens
                        out.append(s)
                        self._accumulate(tokens, split)
                if self.remaining <= 0:
                    break
        return out

    def _accumulate(self, tokens: int, split: str):
        key = "train_trace_tokens" if split == "train" else "eval_trace_tokens"
        self.report.totals[key] += tokens
        rate = float(self.cfg.token_rate_per_1k or 0.0)
        if rate > 0.0:
            usd = (tokens / 1000.0) * rate
            cost_key = "train_cost_est_usd" if split == "train" else "eval_cost_est_usd"
            self.report.totals[cost_key] += usd

    def apply(self, samples: List[TraceSample], split: str = "train") -> List[TraceSample]:
        capped = self._apply_run_cap(samples, split=split)
        # Note: batch-level advisory recorded as an average per 32-sample pseudo-batch
        if self.cfg.batch_max > 0 and capped:
            batch_tokens = 0
            batch_size = 0
            for s in capped:
                tks = _sum_trace_tokens(s.teacher_trace or [], tokenizer=self.cfg.tokenizer)
                if batch_tokens + tks <= self.cfg.batch_max and batch_size < 32:
                    batch_tokens += tks
                    batch_size += 1
                else:
                    self.report.details.append({"split": split, "batch_trace_tokens": batch_tokens, "batch_size": batch_size})
                    batch_tokens = tks
                    batch_size = 1
            if batch_size > 0:
                self.report.details.append({"split": split, "batch_trace_tokens": batch_tokens, "batch_size": batch_size})
        return capped
