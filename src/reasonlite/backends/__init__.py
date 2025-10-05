
from __future__ import annotations
from typing import Dict, Any
from .base import BackendUnavailable
from .hf_transformers import HFRunner

def make_textgen(backend: str, **kw):
    b = (backend or "hf").lower()
    if b in ("hf","transformers","huggingface"):
        return HFRunner(model_name=kw.get("model_name"), dtype=kw.get("dtype","auto"), device=kw.get("device"))
    elif b in ("openai","openai_compat","oasst"):
        from .openai_compat import OpenAICompatRunner
        return OpenAICompatRunner(model_name=kw.get("model_name"), base_url=kw.get("base_url"))
    elif b in ("vllm",):
        from .vllm_runner import VLLMRunner
        return VLLMRunner(model_name=kw.get("model_name"), tensor_parallel_size=int(kw.get("tensor_parallel_size",1)))
    else:
        raise BackendUnavailable(f"Unknown backend: {backend}")
