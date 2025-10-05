
from __future__ import annotations
from typing import Dict, Any, Optional, List
import json
import time

def _datetime_slug():
    return time.strftime("%Y%m%d_%H%M%S")

def run_lm_eval(
    model: str,
    tasks: List[str],
    limit: Optional[int] = None,
    batch_size: Optional[int] = None,
    dtype: str = "auto",
    output_path: Optional[str] = None,
    model_args: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the EleutherAI LM-Evaluation-Harness if installed.
    Returns a dict of results. If package is missing, returns a clear error structure."""
    try:
        from lm_eval import evaluator
        from lm_eval.models import get_model
    except Exception as e:
        return {"ok": False, "runner": "lm_eval", "error": f"lm_eval not available: {e}"}

    # Prepare model
    try:
        # model string example: 'hf-causal'
        # model_args example: 'pretrained=meta-llama/Llama-2-7b-hf,dtype=float16'
        m = get_model(model)(model_args or "")
    except Exception as e:
        return {"ok": False, "runner": "lm_eval", "error": f"model init failed: {e}"}

    # Build kwargs
    eval_kwargs = {"tasks": tasks, "model": m, "batch_size": batch_size, "limit": limit}
    try:
        results = evaluator.simple_evaluate(**eval_kwargs)
    except Exception as e:
        return {"ok": False, "runner": "lm_eval", "error": f"evaluation failed: {e}"}

    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    return {"ok": True, "runner": "lm_eval", "results": results}

def run_lighteval(
    model: str,
    tasks: List[str],
    limit: Optional[int] = None,
    batch_size: Optional[int] = None,
    dtype: str = "auto",
    output_path: Optional[str] = None,
    model_args: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Lighteval if installed. Mirrors `run_lm_eval` API.
    Returns a dict of results or a clear error structure."""
    try:
        import lighteval
        from lighteval import evaluate as le_evaluate
    except Exception as e:
        return {"ok": False, "runner": "lighteval", "error": f"lighteval not available: {e}"}

    try:
        # Many lighteval configs are YAML-based; provide a simple path using programmatic call.
        results = le_evaluate(model_name_or_path=model, tasks=tasks, max_samples=limit, batch_size=batch_size)
    except Exception as e:
        return {"ok": False, "runner": "lighteval", "error": f"evaluation failed: {e}"}

    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    return {"ok": True, "runner": "lighteval", "results": results}
