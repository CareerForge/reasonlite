
from __future__ import annotations
from typing import List, Optional
from ..distill.api import Student
from ..backends import make_textgen
from ..backends.base import BackendUnavailable
from ..policy.cot_policy import get_policy

ANSWER_PROMPT = "Answer the question concisely. Final answer only.\nQ: {q}\nA:"
TRACE_PROMPT  = "Show step-by-step reasoning for the question. Use short steps.\nQ: {q}\nReasoning:"

class TransformersStudent(Student):
    """A Student that uses a backend-agnostic text generator (HF by default)."""
    def __init__(self, model_name: str, backend: str = "hf", dtype: str = "auto", device: Optional[str] = None, max_new_tokens: int = 64, temperature: float = 0.7):
        self.runner = make_textgen(backend, model_name=model_name, dtype=dtype, device=device)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

    def predict_answer(self, inputs: List[str]) -> List[str]:
        prompts = [ANSWER_PROMPT.format(q=x) for x in inputs]
        return self.runner.generate(prompts, max_new_tokens=self.max_new_tokens, temperature=self.temperature, do_sample=False)

    def predict_trace(self, inputs: List[str]) -> List[List[str]]:
        pol = get_policy()
        if not pol.allow_emit_traces:
            return [[] for _ in inputs]
        prompts = [TRACE_PROMPT.format(q=x) for x in inputs]
        texts = self.runner.generate(prompts, max_new_tokens=self.max_new_tokens, temperature=self.temperature, do_sample=True)
        return [t.splitlines() if isinstance(t, str) else [] for t in texts]

    def predict_answer_n(self, inputs: List[str], k: int) -> List[List[str]]:
        prompts = [ANSWER_PROMPT.format(q=x) for x in inputs]
        return self.runner.generate_n(prompts, n=int(k), max_new_tokens=self.max_new_tokens, temperature=self.temperature)
