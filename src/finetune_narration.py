"""
Phase 4 -- QLoRA fine-tune of Qwen on ORRERY narration task
Optimised for local RTX 3050 6GB (or any 4-8GB GPU)

Usage:
  python src/finetune_narration.py
"""

import json
import os
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from pathlib import Path

ROOT      = Path(__file__).resolve().parent.parent
DATA_DIR  = ROOT / "datasets" / "prepared"
MODEL_DIR = ROOT / "narration_model" / "lora_adapter"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TRAIN_FILE = DATA_DIR / "training_data.jsonl"
PREF_FILE  = DATA_DIR / "preference_pairs.jsonl"

# ── Check GPU ─────────────────────────────────────────────────────────────────
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU:  {gpu_name} ({vram_gb:.1f} GB VRAM)")
else:
    print("ERROR: No CUDA GPU found.")
    sys.exit(1)

# ── Load training data ────────────────────────────────────────────────────────
print(f"\nLoading training data from {TRAIN_FILE.name} ...")
records = []
with open(TRAIN_FILE) as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

print(f"Total training records: {len(records)}")

# ── Load model + tokenizer ────────────────────────────────────────────────────
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

print(f"\nLoading base model: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
tokenizer.model_max_length = 512

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

if hasattr(model.config, "enable_thinking"):
    model.config.enable_thinking = False
    print("  Disabled thinking mode")

print(f"  Loaded: {model.num_parameters()/1e6:.0f}M parameters")
print(f"  VRAM allocated: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")

# ── LoRA adapters ─────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── Format dataset ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are ORRERY, an advanced planetary predictive intelligence system.
For every historical or future event, you MUST analyze and output in exactly this 5-section format:

[PLANETARY READING]
Detail the active planetary signs and key aspect configurations.

[CAUSAL CHAIN -- Newton's 3rd Law]
Explain the historical, political, or physical antecedent forces and structural momentum.

[BUTTERFLY EFFECT]
Identify the localized catalyst or tipping point that triggered the state transition.

[HISTORICAL PATTERN MATCH]
Compare this planetary cycle to past historical events with matching configurations.

[ORRERY PREDICTION / ANALYSIS]
State the forward-looking forecast for the next 6-12 months with calculated probability and concrete impact predictions."""

def format_chat(record):
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": record["instruction"]},
            {"role": "assistant", "content": record["output"]},
        ]
    }

chat_data = [format_chat(r) for r in records]

def format_prompt(example):
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )

ds = Dataset.from_list(chat_data)
ds = ds.map(lambda x: {"text": format_prompt(x)})
print(f"\nDataset: {len(ds)} examples")

# ── Training args -- tuned for RTX 3050 6GB ───────────────────────────────────
training_args = SFTConfig(
    output_dir=str(MODEL_DIR),
    num_train_epochs=10,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    save_strategy="epoch",
    logging_steps=5,
    fp16=True,
    report_to="none",
    seed=42,
    dataloader_num_workers=0,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    processing_class=tokenizer,
    formatting_func=lambda x: x["text"],
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[TRAINING] Starting QLoRA fine-tune on RTX 3050 ...")
trainer.train()
print("\nTraining complete!")

# ── Save adapter ──────────────────────────────────────────────────────────────
model.save_pretrained(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

print(f"\nLoRA adapter saved to: {MODEL_DIR}")

# ── Qualitative eval: 5 narrations ────────────────────────────────────────────
print("\n[EVAL] Generating sample narrations ...\n")
model.eval()

test_prompts = [
    "Analyze the following event: COVID-19 Pandemic declaration on 2020-03-11 globally.",
    "Analyze the following event: Fall of the Berlin Wall on 1989-11-09 in Germany.",
    "Analyze the following event: 2008 Global Financial Crisis on 2008-09-15 in the United States.",
    "Analyze the following event: Arab Spring begins on 2010-12-17 in Tunisia.",
    "Analyze the following event: Moon Landing on 1969-07-20 in Space.",
]

narrations = []
for prompt in test_prompts:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": prompt},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=450,
            temperature=0.65,
            do_sample=True,
            repetition_penalty=1.18,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    narrations.append({"prompt": prompt, "response": response})
    print(f"{'='*65}")
    print(f"EVENT: {prompt}")
    print(f"\nNARRATION:\n{response}\n")

with open(ROOT / "narration_model" / "sample_narrations.json", "w") as f:
    json.dump(narrations, f, indent=2)

print("\n[PHASE 4 COMPLETE]")
