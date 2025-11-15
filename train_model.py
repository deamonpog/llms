# train_qLoRA_llama3_netlogo.py

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    __version__ as transformers_version,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

print(f"Transformers version: {transformers_version}")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
print(f"torch.cuda.is_bf16_supported(): {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = r"./MODELS/llama3-8b"                   # or local dir if downloaded
DATA_FILE = "all_models.txt"                         # your NetLogo code file
OUTPUT_DIR = "llama3-8b-netlogo-qlora"               # where adapters will be saved

# Training hyperparameters (safe-ish defaults for a single 8–24GB GPU)
BATCH_SIZE = 1                   # per device
GRAD_ACCUM = 8                   # effective batch size = BATCH_SIZE * GRAD_ACCUM
NUM_EPOCHS = 2
LEARNING_RATE = 2e-4
MAX_SEQ_LEN = 2048               # depends on VRAM; 1024 if you’re tight
WARMUP_RATIO = 0.03

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# ============================================================
# LOAD TEXT DATA
# ============================================================

def load_text_corpus(path: str) -> Dataset:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Single long document; we’ll chunk after tokenization
    ds = Dataset.from_dict({"text": [text]})
    return ds


# ============================================================
# TOKENIZATION & CHUNKING
# ============================================================

def tokenize_and_chunk(dataset: Dataset, tokenizer, max_seq_len: int) -> Dataset:
    # 1) tokenize
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            return_special_tokens_mask=True,
            add_special_tokens=True,
        )

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=1,
        remove_columns=["text"],
    )

    # 2) group into fixed-length chunks (classic HF LM pipeline)
    def group_texts(examples):
        # Concatenate all texts
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_len = len(concatenated["input_ids"])
        # Drop the remainder
        total_len = (total_len // max_seq_len) * max_seq_len
        result = {
            k: [t[i : i + max_seq_len] for i in range(0, total_len, max_seq_len)]
            for k, t in concatenated.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    lm_dataset = tokenized.map(
        group_texts,
        batched=True,
        num_proc=1,
    )

    return lm_dataset


# ============================================================
# MAIN
# ============================================================

def main():
    # -------- tokenizer --------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # LLaMA-style models need explicit pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------- dataset --------
    raw_ds = load_text_corpus(DATA_FILE)
    ds = tokenize_and_chunk(raw_ds, tokenizer, MAX_SEQ_LEN)

    # Optionally split into train/val
    # (for a single corpus you can do e.g., 95/5 split)
    split = ds.train_test_split(test_size=0.05, seed=42)
    train_ds = split["train"]
    eval_ds = split["test"]

    # -------- model with 4-bit quantization --------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # VERY IMPORTANT for QLoRA:
    # disable cache & prepare model for k-bit training
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # -------- apply LoRA (QLoRA) --------
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -------- data collator --------
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # -------- training arguments --------
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=torch.cuda.is_available(),   # use bf16 if GPU supports it
        fp16=not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        report_to="none",
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
    )

    # -------- trainer --------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
    )

    trainer.train()

    # Save the LoRA adapters (small!)
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()
