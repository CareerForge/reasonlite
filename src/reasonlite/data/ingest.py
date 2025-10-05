
from __future__ import annotations
from typing import Iterable, Iterator, Dict, Any, List, Optional
import json, os, random

from ..core.datamodels import TraceSample

# === Core helpers ===

def _norm(s: str) -> str:
    return (" ".join((s or "").strip().split()))

def _ensure_list(x):
    if x is None:
        return None
    if isinstance(x, list):
        return x
    return [x]

def _make_sample(input_text: str, target_answer: Optional[str] = None, trace: Optional[List[str]] = None, meta: Optional[Dict[str, Any]] = None) -> TraceSample:
    ts = TraceSample(input_text=input_text, target_answer=target_answer, teacher_trace=trace, meta=meta or {})
    return ts

def _dump_jsonl(path: str, rows: Iterable[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# === Generic JSONL schema adapters ===

def from_generic_jsonl(path: str,
                       input_key: str = "input",
                       target_key: Optional[str] = "target",
                       trace_key: Optional[str] = None,
                       meta_keys: Optional[List[str]] = None) -> List[TraceSample]:
    """Load a JSONL where keys map to input/target/trace/meta.
    - trace_key can be a string that maps to either a str or list[str]."""
    out: List[TraceSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            inp = obj.get(input_key)
            tgt = obj.get(target_key) if target_key else None
            trc = obj.get(trace_key) if trace_key else None
            trc = _ensure_list(trc) if trace_key else None
            meta = {}
            for k in (meta_keys or []):
                if k in obj:
                    meta[k] = obj[k]
            out.append(_make_sample(inp, tgt, trc, meta))
    return out

# === GSM8K style (json) ===
# Many dumps store list[{"question":..., "answer": "..."}] or JSONL with keys.

def from_gsm8k_json(path: str, question_key="question", answer_key="answer") -> List[TraceSample]:
    data = None
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
        if txt.startswith("["):
            data = json.loads(txt)
        else:
            # try JSONL
            data = [json.loads(l) for l in txt.splitlines() if l.strip()]
    out = []
    for ex in data:
        q = ex.get(question_key, "")
        a = ex.get(answer_key, "")
        out.append(_make_sample(q, a, None, {"source": "gsm8k"}))
    return out

# === CoT JSONL formats ===
# Common fields encountered: "question"/"prompt", "answer", "cot"/"rationale"/"chain_of_thought"

def from_cot_jsonl(path: str,
                   q_keys=("question","prompt","input"),
                   a_keys=("answer","target","label"),
                   cot_keys=("cot","rationale","chain_of_thought","trace")) -> List[TraceSample]:
    out: List[TraceSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            def pick(keys):
                for k in keys:
                    if k in obj and obj[k] not in (None, ""):
                        return obj[k]
                return None
            q = pick(q_keys)
            a = pick(a_keys)
            cot = pick(cot_keys)
            cot = _ensure_list(cot)
            out.append(_make_sample(q, a, cot, {"source": "cot_jsonl"}))
    return out

# === HF datasets (optional) ===

def from_hf_dataset(dataset: str, split: str = "train", input_key="question", target_key="answer",
                    cot_key: Optional[str] = None, sample: Optional[int] = None, seed: int = 0) -> List[TraceSample]:
    """Load via HuggingFace datasets if installed.
    dataset example: "openai/gsm8k", split: "train" or "test" or subset string."""
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:
        raise RuntimeError(f"HuggingFace datasets not available: {e}")
    ds = load_dataset(dataset, split=split)
    items = list(ds)
    if sample is not None:
        random.Random(seed).shuffle(items)
        items = items[:sample]
    out: List[TraceSample] = []
    for ex in items:
        inp = ex.get(input_key) if isinstance(ex, dict) else ex[input_key]
        tgt = ex.get(target_key) if isinstance(ex, dict) else ex[target_key]
        cot = ex.get(cot_key) if (cot_key and (cot_key in ex)) else None
        cot = _ensure_list(cot)
        out.append(_make_sample(inp, tgt, cot, {"source": f"hf::{dataset}/{split}"}))
    return out

# === Writers ===

def save_samples_jsonl(samples: List[TraceSample], path: str) -> str:
    rows = [s.to_json() if hasattr(s, "to_json") else {
        "input_text": s.input_text,
        "target_answer": s.target_answer,
        "teacher_trace": s.teacher_trace,
        "meta": s.meta,
    } for s in samples]
    _dump_jsonl(path, rows)
    return path

# === One-liner helpers ===

def ingest_generic_jsonl_to(path_in: str, path_out: str, input_key="input", target_key="target", trace_key=None, meta_keys=None) -> str:
    samples = from_generic_jsonl(path_in, input_key, target_key, trace_key, meta_keys)
    return save_samples_jsonl(samples, path_out)

def ingest_gsm8k_to(path_in: str, path_out: str, q="question", a="answer") -> str:
    samples = from_gsm8k_json(path_in, q, a)
    return save_samples_jsonl(samples, path_out)

def ingest_cot_jsonl_to(path_in: str, path_out: str) -> str:
    samples = from_cot_jsonl(path_in)
    return save_samples_jsonl(samples, path_out)

def ingest_hf_to(path_out: str, dataset: str, split="train", input_key="question", target_key="answer", cot_key=None, sample: Optional[int] = None, seed: int = 0) -> str:
    samples = from_hf_dataset(dataset, split=split, input_key=input_key, target_key=target_key, cot_key=cot_key, sample=sample, seed=seed)
    return save_samples_jsonl(samples, path_out)
