
from __future__ import annotations
from typing import List, Optional, Dict, Any
import json, os, random

from .ingest import from_generic_jsonl, from_hf_dataset, save_samples_jsonl
from ..core.datamodels import TraceSample

def load_jsonl_as_samples(path: str, input_key="input_text", target_key="target_answer", trace_key="teacher_trace") -> List[TraceSample]:
    # Accepts ReasonLite-normalized JSONL or maps arbitrary JSONL via keys
    # Try RL schema first
    samples: List[TraceSample] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                if "input_text" in obj:
                    samples.append(TraceSample(
                        input_text=obj.get("input_text"),
                        target_answer=obj.get("target_answer"),
                        teacher_trace=obj.get("teacher_trace"),
                        meta=obj.get("meta", {})
                    ))
                else:
                    raise ValueError("not_rl_schema")
        return samples
    except Exception:
        # Fallback to mapping
        return from_generic_jsonl(path, input_key=input_key, target_key=target_key, trace_key=trace_key)

def load_hf_dataset(dataset: str, split: str = "train", input_key="question", target_key="answer",
                    cot_key: Optional[str] = None, sample: Optional[int] = None, seed: int = 0) -> List[TraceSample]:
    return from_hf_dataset(dataset, split=split, input_key=input_key, target_key=target_key, cot_key=cot_key, sample=sample, seed=seed)
