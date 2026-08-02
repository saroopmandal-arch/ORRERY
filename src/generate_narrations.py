"""
generate_narrations.py -- Inference script using the fine-tuned ORRERY Qwen model
"""

import sys
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Fix Windows console UTF-8 printing
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT / "narration_model" / "lora_adapter"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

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

def load_narration_model():
    print(f"Loading base model ({BASE_MODEL}) + LoRA adapter ({ADAPTER_DIR})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    if hasattr(base_model.config, "enable_thinking"):
        base_model.config.enable_thinking = False
        
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.eval()
    return model, tokenizer

def generate_narration(event_text, model, tokenizer):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Analyze the following event: {event_text}"},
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
        
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response

def main():
    model, tokenizer = load_narration_model()
    
    test_events = [
        "COVID-19 Pandemic declaration on 2020-03-11 globally.",
        "Fall of the Berlin Wall on 1989-11-09 in Germany.",
        "2008 Global Financial Crisis on 2008-09-15 in the United States.",
        "Arab Spring begins on 2010-12-17 in Tunisia.",
        "Moon Landing on 1969-07-20 in Space.",
    ]
    
    narrations = []
    print("\n" + "="*70)
    for event in test_events:
        print(f"\n🔮 ANALYZING: {event}\n")
        narration = generate_narration(event, model, tokenizer)
        narrations.append({"event": event, "narration": narration})
        print(narration)
        print("-" * 70)
        
    save_path = ROOT / "narration_model" / "sample_narrations.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(narrations, f, indent=2, ensure_ascii=False)
        
    print(f"\nAll sample narrations saved to {save_path}")

if __name__ == "__main__":
    main()
