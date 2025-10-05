
import typer, os, json
from rich import print
from .train.peft_lora import train_lora
from .policy.license_check import check_dataset_licenses
from .registry.registry import register_run, list_registry

from .recipes.library.registry import REGISTRY
from .recipes.math_slm.run_core import run_math_slm
from .recipes.math_slm.run import run_math_slm_with_cfg
from .config.schema import ExperimentConfig
from .config.io import load_config, save_config
from .analysis.viz_report import build_report

app = typer.Typer(help="ReasonLite CLI (LoRA + license check + registry)")

# --- LoRA / PEFT ---
@app.command("peft-train")
def peft_train(
    model_name: str = typer.Argument(...),
    train_jsonl: str = typer.Argument(...),
    output_dir: str = typer.Argument(...),
    eval_jsonl: str = typer.Option(None),
    include_cot: bool = typer.Option(False),
    lora_r: int = typer.Option(8),
    lora_alpha: int = typer.Option(16),
    lora_dropout: float = typer.Option(0.05),
    learning_rate: float = typer.Option(2e-4),
    num_epochs: int = typer.Option(1),
    per_device_train_batch_size: int = typer.Option(2),
    per_device_eval_batch_size: int = typer.Option(2),
    max_seq_len: int = typer.Option(512),
    fp16: bool = typer.Option(True),
    bf16: bool = typer.Option(False),
):
    res = train_lora(
        model_name=model_name,
        train_jsonl=train_jsonl,
        output_dir=output_dir,
        eval_jsonl=eval_jsonl,
        include_cot=include_cot,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        max_seq_len=max_seq_len,
        fp16=fp16,
        bf16=bf16,
    )
    print(res)

# --- License check ---
@app.command("policy-check")
def policy_check(config_path: str = typer.Argument(...), permissive_only: bool = typer.Option(True)):
    cfg, _ = load_config(config_path)
    strict = permissive_only
    ds = cfg.get("dataset_licenses", [])
    res = check_dataset_licenses(ds, strict=strict)
    print(res)
    if not res.get("ok", False):
        raise typer.Exit(code=2)

# --- Run registry ---
@app.command("register-run")
def register_run_cmd(runs_dir: str = typer.Argument(...), registry_csv: str = typer.Option("./runs/registry.csv")):
    res = register_run(runs_dir, registry_csv)
    print(res)

@app.command("list-runs")
def list_runs_cmd(registry_csv: str = typer.Option("./runs/registry.csv")):
    res = list_registry(registry_csv)
    print(res)

# Convenience commands (still available)
@app.command("run-recipe")
def run_recipe(name: str = typer.Argument(...), runs_dir: str = typer.Option("./runs/exp")):
    if name == "math_slm":
        res = run_math_slm(runs_dir=runs_dir)
    else:
        if name not in REGISTRY:
            raise typer.BadParameter("Unknown recipe name")
        fn, _ = REGISTRY[name]
        res = fn(runs_dir=runs_dir)
    print({"result": res})
    print(f"[bold green]Artifacts saved to:[/bold green] {runs_dir}")

@app.command("analyze")
def analyze(runs_dir: str = typer.Argument(...), out_dir: str = typer.Option(None)):
    res = build_report(runs_dir, out_dir)
    print({"ok": True, "report": res})

@app.command("init-config")
def init_config(path: str = typer.Argument("./reasonlite.example.yml")):
    cfg = ExperimentConfig().to_dict()
    save_config(cfg, path)
    print({"ok": True, "written": path})
