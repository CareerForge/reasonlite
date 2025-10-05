
from __future__ import annotations
from typing import List, Optional
from .base import TextGenRunner, BackendUnavailable

class VLLMRunner(TextGenRunner):
    def __init__(self, model_name: str, tensor_parallel_size: int = 1):
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except Exception as e:
            raise BackendUnavailable(f"vllm not available: {e}")
        self.SamplingParams = SamplingParams
        self.llm = LLM(model=model_name, tensor_parallel_size=tensor_parallel_size)

    def generate(self, prompts: List[str], max_new_tokens: int = 64, temperature: float = 0.7, top_p: float = 1.0, do_sample: bool = True) -> List[str]:
        sp = self.SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        outs = self.llm.generate(prompts, sp)
        return [o.outputs[0].text.strip() for o in outs]

    def generate_n(self, prompts: List[str], n: int, max_new_tokens: int = 64, temperature: float = 0.7, top_p: float = 1.0) -> List[List[str]]:
        sp = self.SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, n=n)
        outs = self.llm.generate(prompts, sp)
        grouped = []
        for o in outs:
            grouped.append([cand.text.strip() for cand in o.outputs[:n]])
        return grouped
