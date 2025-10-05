
# ReasonLite Recipe Library

Run these out-of-the-box recipes:

- `math_synthetic` — Toy math with synthetic problems (fastest smoke test).
- `gsm8k_hf_small` — Subset of GSM8K from Hugging Face (requires `datasets`).
- `hotpotqa_hf_small` — Subset of HotpotQA from Hugging Face.
- `jsonl_local` — Your own JSONL files (ReasonLite schema or mapped via keys).

## Usage

List and describe:
```bash
reasonlite recipes list
reasonlite recipes describe gsm8k_hf_small
```

Run with overrides:
```bash
reasonlite run-recipe gsm8k_hf_small --override runs_dir=./runs/gsm_small   --override student_backend=hf --override student_model=sshleifer/tiny-gpt2   --override sample=256 --override n_traces=2
```
