
from __future__ import annotations
from typing import Dict, Any

def get_profile(name: str) -> Dict[str, Any]:
    n = (name or 'standard').lower()
    if n == 'fast':
        return {
            'n_train': 64, 'n_eval': 32,
            'n_traces': 2, 'consistency_k': 1,
            'compressor': 'prune', 'max_steps': 1,
            'student_max_new_tokens': 48,
            'curriculum_mode': 'none',
        }
    if n == 'thorough':
        return {
            'n_train': 1024, 'n_eval': 256,
            'n_traces': 5, 'consistency_k': 5,
            'compressor': 'summarize', 'max_chars': 220,
            'student_max_new_tokens': 128,
            'curriculum_mode': 'hybrid',
            'tb_run_max': 600000,
        }
    return {}  # standard
