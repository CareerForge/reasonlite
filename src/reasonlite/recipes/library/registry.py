
from __future__ import annotations
from typing import Dict, Any, Callable, Tuple
import os
from ...core.datamodels import TraceSample
from ...data.synthetic_math import gen_samples
from ...data.loaders import load_hf_dataset, load_jsonl_as_samples
from ..generic.run_generic import run_generic_reasoning

RecipeFn = Callable[..., dict]

def _split(samples, n_train, n_eval):
    return samples[:n_train], samples[n_train:n_train+n_eval]

def recipe_math_synthetic(n_train=256, n_eval=64, seed=123, **kw):
    train = list(gen_samples(n_train, seed))
    evals = list(gen_samples(n_eval, seed+1))
    return run_generic_reasoning(train_samples=train, eval_samples=evals, **kw)

def recipe_gsm8k_hf_small(hf_dataset="openai/gsm8k", split_train="train", split_eval="test", sample=512, seed=7, **kw):
    train = load_hf_dataset(hf_dataset, split=split_train, input_key="question", target_key="answer", sample=sample, seed=seed)
    evals = load_hf_dataset(hf_dataset, split=split_eval, input_key="question", target_key="answer", sample=min(200, sample//4), seed=seed+1)
    return run_generic_reasoning(train_samples=train, eval_samples=evals, **kw)

def recipe_hotpotqa_hf_small(hf_dataset="hotpot_qa", split_train="train", split_eval="validation", sample=512, seed=7, **kw):
    # hotpot default fields: 'question' and 'answer'
    train = load_hf_dataset(hf_dataset, split=split_train, input_key="question", target_key="answer", sample=sample, seed=seed)
    evals = load_hf_dataset(hf_dataset, split=split_eval, input_key="question", target_key="answer", sample=min(200, sample//4), seed=seed+1)
    return run_generic_reasoning(train_samples=train, eval_samples=evals, **kw)

def recipe_jsonl_local(path_train: str, path_eval: str, **kw):
    train = load_jsonl_as_samples(path_train)
    evals = load_jsonl_as_samples(path_eval)
    return run_generic_reasoning(train_samples=train, eval_samples=evals, **kw)

REGISTRY: Dict[str, Tuple[RecipeFn, str]] = {
    "math_synthetic": (recipe_math_synthetic, "Toy math reasoning with synthetic generator. Great smoke test."),
    "gsm8k_hf_small": (recipe_gsm8k_hf_small, "HF: GSM8K subset (question/answer). Easy math CoT distillation."),
    "hotpotqa_hf_small": (recipe_hotpotqa_hf_small, "HF: HotpotQA subset (multi-hop QA). Tests long reasoning."),
    "jsonl_local": (recipe_jsonl_local, "Run on your normalized JSONL pairs (input_text/target_answer)."),
}
