
# ReasonLite Extras

## Compare runs
```bash
reasonlite compare ./runs/exp_A ./runs/exp_B
# -> writes compare/index.html and compare.json
```

## Hyperparameter sweeps
```bash
reasonlite sweep ./reasonlite.yml ./runs/sweeps --method grid \  --params consistency_k=1,3,5 --params compressor=prune,summarize
```

## Profiles
```bash
reasonlite profile-run fast ./reasonlite.yml
reasonlite profile-run thorough ./reasonlite.yml
```

## PII scan (heuristic)
```bash
reasonlite pii-scan ./runs/exp_A
```

## vLLM backend
Use `student_backend=vllm` with a model served by vLLM (requires `vllm`):
```yaml
student_backend: "vllm"
student_model: "meta-llama/Llama-3-8b-instruct"
```

## MLflow logging
```bash
pip install mlflow
reasonlite mlflow-log ./runs/exp_A --experiment "ReasonLite"
```
