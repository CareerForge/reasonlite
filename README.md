# ReasonLite (skeleton)

A minimal, working skeleton for **ReasonLite: Reasoning Evaluation & Distillation Library**.

## Quick start

```bash
# From this folder
pip install -e .

# Run the toy math SLM recipe (purely local, no external models)
reasonlite run-recipe math_slm --runs-dir ./runs/exp1
```

The toy recipe generates synthetic math problems, creates fake teacher traces, optionally compresses them, then trains a tiny student (mock) and prints metrics.

## Layout

- `src/reasonlite/core/` — dataclasses, registry, config
- `src/reasonlite/data/` — loaders & synthetic datasets to `TraceSample`
- `src/reasonlite/distill/` — trainer & losses
- `src/reasonlite/compress/` — pruning/summarization stubs
- `src/reasonlite/probes/` — simple arithmetic probe
- `src/reasonlite/sym/` — symbolic check stubs (sympy)
- `src/reasonlite/eval/` — eval runner stubs
- `src/reasonlite/io/` — export pack
- `src/reasonlite/recipes/math_slm/` — end-to-end demo
- `reasonlite` CLI via `typer`

This is a **starter** scaffold intended to be extended with real HF/vLLM teachers/students, LM-Eval bridges, curriculum, dashboards, etc.


## Evaluation harness (LM-Eval / Lighteval)
Install one (or both) harnesses:
```
pip install lm-eval
# or
pip install lighteval
```

Run with the CLI:
```
# Example: Hugging Face causal model via LM-Eval
reasonlite eval-harness lm_eval hf-causal "gsm8k,arc_easy" \
  --output-dir ./runs/eval_llama \
  --model-args "pretrained=meta-llama/Llama-2-7b-hf,dtype=float16"
```


## Data ingestion (reasoning datasets & CoT corpora)
Standardize external data into ReasonLite's JSONL schema:
```json
{"input_text": "...", "target_answer": "...", "teacher_trace": ["...","..."], "meta": {...}}
```

### One-liners
```bash
# Generic JSONL mapping keys
reasonlite ingest generic_jsonl ./data/raw.jsonl ./data/rl_generic.jsonl   --input-key question --target-key answer --trace-key cot --meta-keys source,difficulty

# GSM8K-style (list JSON or JSONL)
reasonlite ingest gsm8k_json ./data/gsm8k_train.json ./data/rl_gsm8k_train.jsonl

# CoT JSONL (auto detects question/answer/cot-like fields)
reasonlite ingest cot_jsonl ./data/cot_dump.jsonl ./data/rl_cot.jsonl

# HuggingFace datasets (no local file needed)
reasonlite ingest hf - ./data/rl_gsm8k_train.jsonl   --hf-dataset openai/gsm8k --hf-split train   --hf-input-key question --hf-target-key answer
```
