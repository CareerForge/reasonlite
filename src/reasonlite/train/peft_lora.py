
from __future__ import annotations
from typing import Optional, Dict, Any
import os, json

PEFT_README = """LoRA Trainer Notes
- This is a minimal SFT loop that fine-tunes a Hugging Face causal LM with PEFT/LoRA.
- It treats ReasonLite normalized JSONL (`input_text`, `target_answer`) as supervised pairs.
- Optionally includes teacher traces in the prompt (set include_cot=True).
"""

def _load_samples(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): 
                continue
            obj = json.loads(line)
            inp = obj.get("input_text") or obj.get("input")
            tgt = obj.get("target_answer") or obj.get("output") or obj.get("answer")
            cot = obj.get("teacher_trace")
            items.append({"input_text": inp, "target_answer": tgt, "teacher_trace": cot})
    return items

def _format_prompt(record, include_cot: bool):
    q = record["input_text"]
    if include_cot and record.get("teacher_trace"):
        steps = record["teacher_trace"]
        if isinstance(steps, list):
            rationale = "\n".join(steps)
        else:
            rationale = str(steps)
        return f"Question:\n{q}\n\nReasoning:\n{rationale}\n\nAnswer:"
    else:
        return f"Question:\n{q}\n\nAnswer:"

def train_lora(
    model_name: str,
    train_jsonl: str,
    output_dir: str,
    eval_jsonl: Optional[str] = None,
    include_cot: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    num_epochs: int = 1,
    per_device_train_batch_size: int = 2,
    per_device_eval_batch_size: int = 2,
    max_seq_len: int = 512,
    fp16: bool = True,
    bf16: bool = False,
    gradient_checkpointing: bool = True,
) -> Dict[str, Any]:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from datasets import Dataset
    except Exception as e:
        raise RuntimeError(f"Required packages not available (transformers/peft/datasets/torch): {e}")

    os.makedirs(output_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_name)
    # Enable gradient checkpointing if requested
    if gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()

    peft_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # typical for many LMs; adjust as needed
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, peft_cfg)

    train_items = _load_samples(train_jsonl)
    def _encode_batch(batch):
        texts = []
        for rec in batch:
            prompt = _format_prompt(rec, include_cot=include_cot)
            text = f"{prompt} {rec['target_answer']}"
            texts.append(text)
        enc = tok(texts, padding=True, truncation=True, max_length=max_seq_len)
        enc["labels"] = enc["input_ids"].copy()
        return enc

    ds_train = Dataset.from_list(train_items).map(_encode_batch, batched=True, remove_columns=["input_text","target_answer","teacher_trace"])

    ds_eval = None
    if eval_jsonl and os.path.exists(eval_jsonl):
        eval_items = _load_samples(eval_jsonl)
        ds_eval = Dataset.from_list(eval_items).map(_encode_batch, batched=True, remove_columns=["input_text","target_answer","teacher_trace"])

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        logging_steps=10,
        evaluation_strategy="steps" if ds_eval is not None else "no",
        save_strategy="epoch",
        fp16=fp16,
        bf16=bf16,
        report_to="none",
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    trainer = Trainer(
        model=model,
        tokenizer=tok,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        data_collator=collator,
    )
    trainer.train()

    # Save adapter
    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    tok.save_pretrained(os.path.join(output_dir, "lora_adapter"))

    with open(os.path.join(output_dir, "README_LORA.md"), "w", encoding="utf-8") as f:
        f.write(PEFT_README)

    return {"ok": True, "adapter_dir": os.path.join(output_dir, "lora_adapter")}
