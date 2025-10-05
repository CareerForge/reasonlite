
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List

@dataclass
class ExperimentConfig:
    name: str = "exp_default"
    runs_dir: str = "./runs/exp_default"
    seed: int = 123
    recipe: str = "math_slm"

    # Student backend
    student_backend: str = "mock"
    student_model: str = "sshleifer/tiny-gpt2"
    student_dtype: str = "auto"
    student_device: Optional[str] = None
    student_max_new_tokens: int = 64
    student_temperature: float = 0.7

    # Distillation & loss
    mode: str = "mixed"
    cache_traces: bool = True
    temperature: float = 0.7
    n_traces: int = 3
    trace_mask_stopwords: bool = True
    length_penalty_lambda: float = 0.0
    n_train: int = 128
    n_eval: int = 64

    # Compression
    compressor: str = "prune"
    max_steps: int = 1
    max_chars: int = 120
    latent_size: int = 8

    # PaD
    enable_pad: bool = True
    pad_use_sympy: bool = True
    pad_use_python: bool = True
    solver_aux_weight: float = 0.2

    # Consistency/contrastive
    consistency_k: int = 3
    contrastive_weight: float = 0.1
    contrastive_temp: float = 0.5
    num_negatives: int = 8

    # Probes/verifiers
    probe_aux_weight: float = 0.0
    probe_list: str = "carry_borrow,op_alignment,redundancy"
    verifier_aux_weight: float = 0.0
    verifier_list: str = "equation,trace_math_consistency"

    # Curriculum
    curriculum_mode: str = "none"
    curriculum_stages: int = 3
    curriculum_frac_per_stage: Optional[float] = None
    curriculum_shuffle_within: bool = True

    # Trace budget
    tb_tokenizer: str = "simple"
    tb_per_sample_max: int = 128
    tb_batch_max: int = 4096
    tb_run_max: int = 200000
    tb_token_rate_per_1k: float = 0.0
    tb_strategy: str = "truncate"
    tb_apply_to_eval: bool = False

    # Policy & licensing
    policy_allow_store_traces: bool = True
    policy_allow_emit_traces: bool = True
    policy_allow_eval_with_traces: bool = True
    policy_redact_in_exports: bool = False
    policy_license_mode: str = "strict"
    project_license: str = "Apache-2.0"
    dataset_licenses: List[str] = None
    policy_allowed_trace_sources: str = "synthetic,human"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d.get("dataset_licenses") is None:
            d["dataset_licenses"] = []
        return d
