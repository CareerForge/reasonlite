
from __future__ import annotations
from typing import List, Optional, Dict, Any
from .base import TextGenRunner, BackendUnavailable

class HFRunner(TextGenRunner):
    def __init__(self, model_name: str, dtype: str = "auto", device: Optional[str] = None):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch  # type: ignore
        except Exception as e:
            raise BackendUnavailable(f"transformers/torch not available: {e}")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=self._map_dtype(dtype))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _map_dtype(self, dtype: str):
        t = dtype.lower() if isinstance(dtype, str) else "auto"
        try:
            import torch  # type: ignore
            if t in ("auto","auto_dtype"): return None
            if t in ("fp16","float16"): return torch.float16
            if t in ("bf16","bfloat16"): return torch.bfloat16
            if t in ("fp32","float32"): return torch.float32
        except Exception:
            return None
        return None

    def generate(self, prompts: List[str], max_new_tokens: int = 64, temperature: float = 0.7, top_p: float = 1.0, do_sample: bool = True) -> List[str]:
        toks = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **toks,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        texts = self.tokenizer.batch_decode(out[:, toks["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.strip() for t in texts]

    def generate_n(self, prompts: List[str], n: int, max_new_tokens: int = 64, temperature: float = 0.7, top_p: float = 1.0) -> List[List[str]]:
        toks = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **toks,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            num_return_sequences=int(n),
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        # group back per prompt
        seq_len = toks["input_ids"].shape[1]
        dec = self.tokenizer.batch_decode(out[:, seq_len:], skip_special_tokens=True)
        grouped: List[List[str]] = []
        for i in range(len(prompts)):
            grouped.append([dec[i * n + j].strip() for j in range(n)])
        return grouped
