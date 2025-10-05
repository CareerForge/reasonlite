
from ...repro.seed import set_global_seed
from ...repro.manifest import build_manifest
from ...policy.cot_policy import set_policy
from ...recipes.math_slm.run_core import run_math_slm

def run_math_slm_with_cfg(cfg: dict):
    seed = int(cfg.get("seed", 123))
    set_global_seed(seed)

    # Build manifest early (policy snapshot added below)
    runs_dir = cfg.get("runs_dir", "./runs/exp")

    # Configure policy from cfg keys (if present)
    pol = {
        "allow_store_traces": bool(cfg.get("policy_allow_store_traces", True)),
        "allow_emit_traces": bool(cfg.get("policy_allow_emit_traces", True)),
        "allow_eval_with_traces": bool(cfg.get("policy_allow_eval_with_traces", True)),
        "redact_in_exports": bool(cfg.get("policy_redact_in_exports", False)),
        "license_mode": str(cfg.get("policy_license_mode", "strict")),
        "project_license": str(cfg.get("project_license", "Apache-2.0")),
        "dataset_licenses": cfg.get("dataset_licenses", []),
        "allowed_trace_sources": [s.strip() for s in str(cfg.get("policy_allowed_trace_sources", "synthetic,human")).split(",") if s.strip()],
    }
    set_policy(pol)

    # Avoid teacher trace caching if disallowed
    if not pol["allow_store_traces"]:
        cfg["cache_traces"] = False

    # Write manifest including policy snapshot
    cfg_with_policy = dict(cfg)
    cfg_with_policy["_policy_snapshot"] = pol
    build_manifest(runs_dir, cfg_with_policy, data_paths=None, seeds={"global": seed})

    # delegate to core
    return run_math_slm(
        runs_dir=runs_dir,
        n_train=int(cfg.get("n_train",128)),
        n_eval=int(cfg.get("n_eval",64)),
        seed=seed,
        mode=cfg.get("mode","mixed"),
        cache_traces=bool(cfg.get("cache_traces", True)),
        temperature=float(cfg.get("temperature",0.7)),
        n_traces=int(cfg.get("n_traces",3)),
        trace_mask_stopwords=bool(cfg.get("trace_mask_stopwords", True)),
        length_penalty_lambda=float(cfg.get("length_penalty_lambda",0.0)),
        compressor=cfg.get("compressor","prune"),
        max_steps=int(cfg.get("max_steps",1)),
        max_chars=int(cfg.get("max_chars",120)),
        latent_size=int(cfg.get("latent_size",8)),
        enable_pad=bool(cfg.get("enable_pad", True)),
        pad_use_sympy=bool(cfg.get("pad_use_sympy", True)),
        pad_use_python=bool(cfg.get("pad_use_python", True)),
        solver_aux_weight=float(cfg.get("solver_aux_weight",0.2)),
        consistency_k=int(cfg.get("consistency_k",3)),
        contrastive_weight=float(cfg.get("contrastive_weight",0.1)),
        contrastive_temp=float(cfg.get("contrastive_temp",0.5)),
        num_negatives=int(cfg.get("num_negatives",8)),
        probe_aux_weight=float(cfg.get("probe_aux_weight",0.0)),
        probe_list=str(cfg.get("probe_list","carry_borrow,op_alignment,redundancy")),
        verifier_aux_weight=float(cfg.get("verifier_aux_weight",0.0)),
        verifier_list=str(cfg.get("verifier_list","equation,trace_math_consistency")),
        curriculum_mode=str(cfg.get("curriculum_mode","none")),
        curriculum_stages=int(cfg.get("curriculum_stages",3)),
        curriculum_frac_per_stage=cfg.get("curriculum_frac_per_stage", None),
        curriculum_shuffle_within=bool(cfg.get("curriculum_shuffle_within", True)),
        tb_tokenizer=str(cfg.get("tb_tokenizer","simple")),
        tb_per_sample_max=int(cfg.get("tb_per_sample_max",128)),
        tb_batch_max=int(cfg.get("tb_batch_max",4096)),
        tb_run_max=int(cfg.get("tb_run_max",200000)),
        tb_token_rate_per_1k=float(cfg.get("tb_token_rate_per_1k",0.0)),
        tb_strategy=str(cfg.get("tb_strategy","truncate")),
        tb_apply_to_eval=bool(cfg.get("tb_apply_to_eval", False)),
        # backend options propagated by run_core
        student_backend=str(cfg.get("student_backend","mock")),
        student_model=str(cfg.get("student_model","sshleifer/tiny-gpt2")),
        student_dtype=str(cfg.get("student_dtype","auto")),
        student_device=cfg.get("student_device", None),
        student_max_new_tokens=int(cfg.get("student_max_new_tokens",64)),
        student_temperature=float(cfg.get("student_temperature",0.7)),
    )
