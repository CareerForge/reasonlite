
from __future__ import annotations
from typing import List, Optional, Dict, Any
import os, json
from ...distill.teacher import TeacherGenerator
from ...distill.trainer import Distiller
from ...distill.api import LossConfig, TrainConfig
from ...students.hf_student import TransformersStudent
from ...distill.student_mock import MockStudent
from ...compress.discrete import PruneByHeuristics
from ...compress.summarize import SummarizeCoT
from ...compress.latent import LatentBottleneckStub
from ...curriculum.scheduler import CurriculumPlanner, CurriculumConfig
from ...cost.trace_budget import TraceBudgetController, TraceBudgetConfig
from ...sym.pad_runner import SolverRunner
from ...eval.runner import simple_eval
from ...io.export import export_pack
from ...core.datamodels import TraceSample
from ...backends.base import BackendUnavailable

def _get_compressor(name: str, **kw):
    if name == "prune": return PruneByHeuristics(max_steps=kw.get("max_steps", 1))
    if name == "summarize": return SummarizeCoT(max_chars=kw.get("max_chars", 120))
    if name == "latent": return LatentBottleneckStub(latent_size=kw.get("latent_size", 8))
    if name == "none": return None
    raise ValueError(f"Unknown compressor: {name}")

def run_generic_reasoning(
    runs_dir: str,
    train_samples: List[TraceSample],
    eval_samples: List[TraceSample],
    # teacher / traces
    cache_traces: bool = True, temperature: float = 0.7, n_traces: int = 3,
    # compressors & budgets
    compressor: str = "prune", max_steps: int = 1, max_chars: int = 120, latent_size: int = 8,
    tb_tokenizer: str = "simple", tb_per_sample_max: int = 128, tb_batch_max: int = 4096, tb_run_max: int = 200000,
    tb_token_rate_per_1k: float = 0.0, tb_strategy: str = "truncate", tb_apply_to_eval: bool = False,
    # PaD & curriculum
    enable_pad: bool = True, pad_use_sympy: bool = True, pad_use_python: bool = True,
    curriculum_mode: str = "none", curriculum_stages: int = 3, curriculum_frac_per_stage = None, curriculum_shuffle_within: bool = True,
    # losses
    mode: str = "mixed", trace_mask_stopwords: bool = True, length_penalty_lambda: float = 0.0,
    consistency_k: int = 3, solver_aux_weight: float = 0.2,
    contrastive_weight: float = 0.1, contrastive_temp: float = 0.5, num_negatives: int = 8,
    probe_aux_weight: float = 0.0, probe_list = "carry_borrow,op_alignment,redundancy",
    verifier_aux_weight: float = 0.0, verifier_list = "equation,trace_math_consistency",
    # student backend
    student_backend: str = "mock", student_model: str = "sshleifer/tiny-gpt2", student_dtype: str = "auto", student_device: str = None,
    student_max_new_tokens: int = 64, student_temperature: float = 0.7,
    # train config
    epochs: int = 2, batch_size: int = 32, seed: int = 123
):
    os.makedirs(runs_dir, exist_ok=True)
    cache_path = f"{runs_dir}/trace_cache.jsonl" if cache_traces else None

    # Teacher traces
    teacher = TeacherGenerator(n=n_traces, seed=seed, temperature=temperature, cache_path=cache_path)
    train_traced = teacher.annotate(train_samples)
    eval_traced  = teacher.annotate(eval_samples)

    # Compress
    comp = _get_compressor(compressor, max_steps=max_steps, max_chars=max_chars, latent_size=latent_size)
    def _apply(samples):
        if comp is None: return samples
        out = []
        for s in samples:
            steps = s.teacher_trace or []
            compressed, rep = comp(steps)
            s.teacher_trace = compressed
            out.append(s)
        return out
    train_traced = _apply(train_traced)
    eval_traced  = _apply(eval_traced)

    # PaD
    if enable_pad:
        runner = SolverRunner(use_sympy=pad_use_sympy, use_python=pad_use_python)
        train_traced = runner.annotate(train_traced)
        eval_traced  = runner.annotate(eval_traced)

    # Budgets
    tb_cfg = TraceBudgetConfig(
        tokenizer=tb_tokenizer, per_sample_max=tb_per_sample_max, batch_max=tb_batch_max, run_max=tb_run_max,
        token_rate_per_1k=tb_token_rate_per_1k, strategy=tb_strategy, apply_to_eval=tb_apply_to_eval
    )
    tb = TraceBudgetController(tb_cfg)
    train_traced = tb.apply(train_traced, split="train")
    if tb_apply_to_eval: eval_traced = tb.apply(eval_traced, split="eval")

    # Curriculum
    planner = CurriculumPlanner(CurriculumConfig(
        mode=curriculum_mode, stages=curriculum_stages, shuffle_within=curriculum_shuffle_within, seed=seed,
        frac_per_stage=curriculum_frac_per_stage
    ))
    train_traced = planner.order(train_traced)

    # Student
    if (student_backend or "mock").lower() == "mock":
        student = MockStudent()
    else:
        try:
            student = TransformersStudent(
                model_name=student_model, backend=student_backend, dtype=student_dtype, device=student_device,
                max_new_tokens=student_max_new_tokens, temperature=student_temperature
            )
        except BackendUnavailable:
            student = MockStudent()

    # Losses & train
    loss = LossConfig(
        mode=mode, alpha_trace=0.6, alpha_answer=0.4, consistency_k=consistency_k,
        trace_mask_stopwords=trace_mask_stopwords, length_penalty_lambda=length_penalty_lambda,
        solver_aux_weight=solver_aux_weight, contrastive_weight=contrastive_weight, contrastive_temp=contrastive_temp,
        num_negatives=num_negatives, probe_aux_weight=probe_aux_weight,
        probe_list=[p.strip() for p in (probe_list or '').split(',') if p.strip()],
        verifier_aux_weight=verifier_aux_weight, verifier_list=[p.strip() for p in (verifier_list or '').split(',') if p.strip()],
    )
    train_cfg = TrainConfig(epochs=epochs, batch_size=batch_size, seed=seed)

    distill = Distiller(runs_dir=runs_dir, student=student, loss_cfg=loss, train_cfg=train_cfg)
    train_metrics = distill.train(train_traced)
    eval_metrics = simple_eval(eval_traced)

    export_pack(runs_dir, out_dir=f"{runs_dir}/pack")
    return {"train": train_metrics, "eval": eval_metrics}
