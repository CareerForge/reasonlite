
from ...data.synthetic_math import gen_samples
from ...distill.teacher import TeacherGenerator
from ...distill.trainer import Distiller
from ...distill.student_mock import MockStudent
from ...students.hf_student import TransformersStudent
from ...distill.api import LossConfig, TrainConfig
from ...eval.runner import simple_eval
from ...io.export import export_pack
from ...compress.discrete import PruneByHeuristics
from ...compress.summarize import SummarizeCoT
from ...compress.latent import LatentBottleneckStub
from ...core.utils import dump_jsonl
from ...sym.pad_runner import SolverRunner
from ...curriculum.scheduler import CurriculumPlanner, CurriculumConfig
from ...cost.trace_budget import TraceBudgetController, TraceBudgetConfig
from ...backends.base import BackendUnavailable
import os, json

def _get_compressor(name: str, **kw):
    if name == "prune":
        return PruneByHeuristics(max_steps=kw.get("max_steps", 1))
    if name == "summarize":
        return SummarizeCoT(max_chars=kw.get("max_chars", 120))
    if name == "latent":
        return LatentBottleneckStub(latent_size=kw.get("latent_size", 8))
    if name == "none":
        return None
    raise ValueError(f"Unknown compressor: {name}")

def _apply_compression(samples, compressor, runs_dir):
    if compressor is None:
        return samples
    metrics = []
    for s in samples:
        steps = s.teacher_trace or []
        compressed, rep = compressor(steps)
        s.teacher_trace = compressed
        metrics.append({
            "input": s.input_text,
            "original_len": rep.original_len,
            "compressed_len": rep.compressed_len,
            "compression_ratio": rep.compression_ratio,
            "step_fidelity": rep.step_fidelity,
            **rep.details
        })
    os.makedirs(runs_dir, exist_ok=True)
    dump_jsonl(os.path.join(runs_dir, "compression_metrics.jsonl"), metrics)
    return samples

def _apply_pad(samples, use_sympy: bool, use_python: bool):
    runner = SolverRunner(use_sympy=use_sympy, use_python=use_python)
    return runner.annotate(samples)

def run_math_slm(
    runs_dir: str,
    n_train: int = 128,
    n_eval: int = 64,
    seed: int = 123,
    mode: str = "mixed",
    cache_traces: bool = True,
    temperature: float = 0.7,
    n_traces: int = 3,
    trace_mask_stopwords: bool = True,
    length_penalty_lambda: float = 0.0,
    compressor: str = "prune",
    max_steps: int = 1,
    max_chars: int = 120,
    latent_size: int = 8,
    enable_pad: bool = True,
    pad_use_sympy: bool = True,
    pad_use_python: bool = True,
    solver_aux_weight: float = 0.2,
    consistency_k: int = 3,
    contrastive_weight: float = 0.1,
    contrastive_temp: float = 0.5,
    num_negatives: int = 8,
    probe_aux_weight: float = 0.0,
    probe_list: str = "carry_borrow,op_alignment,redundancy",
    verifier_aux_weight: float = 0.0,
    verifier_list: str = "equation,trace_math_consistency",
    curriculum_mode: str = "none",
    curriculum_stages: int = 3,
    curriculum_frac_per_stage: float = None,
    curriculum_shuffle_within: bool = True,
    tb_tokenizer: str = "simple",
    tb_per_sample_max: int = 128,
    tb_batch_max: int = 4096,
    tb_run_max: int = 200000,
    tb_token_rate_per_1k: float = 0.0,
    tb_strategy: str = "truncate",
    tb_apply_to_eval: bool = False,
    # New: backend student options
    student_backend: str = "mock",          # mock|hf
    student_model: str = "sshleifer/tiny-gpt2",
    student_dtype: str = "auto",
    student_device: str = None,
    student_max_new_tokens: int = 64,
    student_temperature: float = 0.7,
):
    train = list(gen_samples(n_train, seed))
    evalset = list(gen_samples(n_eval, seed+1))

    cache_path = f"{runs_dir}/trace_cache.jsonl" if cache_traces else None

    teacher = TeacherGenerator(n=n_traces, seed=seed, temperature=temperature, cache_path=cache_path)
    train_traced = teacher.annotate(train)
    eval_traced = teacher.annotate(evalset)

    comp = _get_compressor(compressor, max_steps=max_steps, max_chars=max_chars, latent_size=latent_size)
    train_traced = _apply_compression(train_traced, comp, runs_dir)
    eval_traced  = _apply_compression(eval_traced,  comp, runs_dir)

    if enable_pad:
        train_traced = _apply_pad(train_traced, use_sympy=pad_use_sympy, use_python=pad_use_python)
        eval_traced  = _apply_pad(eval_traced,  use_sympy=pad_use_sympy, use_python=pad_use_python)

    tb_cfg = TraceBudgetConfig(
        tokenizer=tb_tokenizer,
        per_sample_max=tb_per_sample_max,
        batch_max=tb_batch_max,
        run_max=tb_run_max,
        token_rate_per_1k=tb_token_rate_per_1k,
        strategy=tb_strategy,
        apply_to_eval=tb_apply_to_eval,
    )
    tb = TraceBudgetController(tb_cfg)
    train_traced = tb.apply(train_traced, split="train")
    if tb_apply_to_eval:
        eval_traced = tb.apply(eval_traced, split="eval")
    os.makedirs(runs_dir, exist_ok=True)
    with open(os.path.join(runs_dir, "trace_budget_report.json"), "w", encoding="utf-8") as f:
        import json as _json
        _json.dump(tb.report.as_dict(), f, indent=2)

    cur_cfg = CurriculumConfig(
        mode=curriculum_mode,
        stages=curriculum_stages,
        shuffle_within=curriculum_shuffle_within,
        seed=seed,
        frac_per_stage=curriculum_frac_per_stage
    )
    planner = CurriculumPlanner(cur_cfg)
    train_traced = planner.order(train_traced)

    # Choose student
    if (student_backend or "mock").lower() == "mock":
        student = MockStudent()
    else:
        try:
            student = TransformersStudent(
                model_name=student_model,
                backend=student_backend,
                dtype=student_dtype,
                device=student_device,
                max_new_tokens=student_max_new_tokens,
                temperature=student_temperature,
            )
        except BackendUnavailable as e:
            # Fallback to mock with a clear note via metrics
            student = MockStudent()
            with open(os.path.join(runs_dir, "backend_warning.txt"), "w", encoding="utf-8") as f:
                f.write(str(e))

    loss_cfg = LossConfig(
        mode=mode,
        alpha_trace=0.6,
        alpha_answer=0.4,
        consistency_k=consistency_k,
        trace_mask_stopwords=trace_mask_stopwords,
        length_penalty_lambda=length_penalty_lambda,
        solver_aux_weight=solver_aux_weight if enable_pad else 0.0,
        contrastive_weight=contrastive_weight,
        contrastive_temp=contrastive_temp,
        num_negatives=num_negatives,
        probe_aux_weight=probe_aux_weight,
        probe_list=[p.strip() for p in (probe_list or '').split(',') if p.strip()],
        verifier_aux_weight=verifier_aux_weight,
        verifier_list=[p.strip() for p in (verifier_list or '').split(',') if p.strip()],
    )
    train_cfg = TrainConfig(epochs=2, batch_size=32, seed=seed)

    distiller = Distiller(runs_dir=runs_dir, student=student, loss_cfg=loss_cfg, train_cfg=train_cfg)
    train_metrics = distiller.train(train_traced)

    eval_metrics = simple_eval(eval_traced)

    export_pack(runs_dir, out_dir=f"{runs_dir}/pack")

    return {"train": train_metrics, "eval": eval_metrics}
