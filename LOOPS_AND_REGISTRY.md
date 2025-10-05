
# LoRA Training, License Checks, and Run Registry

## LoRA / PEFT fine-tuning
```bash
pip install transformers peft datasets torch
reasonlite peft-train meta-llama/Llama-3-8b-instruct \
  ./runs/exp_reasonlite_demo/pack/normalized_train.jsonl \
  ./runs/exp_reasonlite_demo/lora_out \
  --eval-jsonl ./runs/exp_reasonlite_demo/pack/normalized_eval.jsonl \
  --include-cot
```
Saves adapter weights in `lora_out/lora_adapter/`.

## License checks
```bash
reasonlite policy-check ./reasonlite.yml
# exits with non-zero code if strict mode flags any dataset licenses
```

## Run registry
```bash
reasonlite register-run ./runs/exp_A
reasonlite register-run ./runs/exp_B --registry-csv ./runs/registry.csv
reasonlite list-runs --registry-csv ./runs/registry.csv
```
