# GLaDOS LoRA fine-tune on a local NVIDIA GPU (tested target: 12 GB VRAM, 32 GB RAM).
# Same recipe as train_colab.py, but as a plain script, with an uncensored (abliterated) base.
#
# Setup (WSL2 Ubuntu on Windows, or native Linux), once:
#   python3 -m venv ~/glados-train && source ~/glados-train/bin/activate
#   pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx needs CUDA >= 12.8
#   pip install unsloth
# Run from the repo root:
#   python training/train_local.py                 # 4B, same size as the laptop model
#   ollama create glados-ft -f training/Modelfile
#   python training/train_local.py --size 8b       # 8B, PC with 12+ GB VRAM only
#   ollama create glados-ft-8b -f training/Modelfile.8b
#
# Output: training/glados-q4_k_m.gguf (4B, picked up by `glados sync` for the laptop)
#      or training/glados-8b-q4_k_m.gguf (8B, stays on this PC).
import argparse
import glob
import json
import os
import shutil

# isort: off
from unsloth import FastLanguageModel  # must be imported before trl/transformers

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only
# isort: on

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
# Abliterated = refusal direction removed from the weights; same tokenizer/template as qwen3:4b-instruct.
# Check the repo still exists on huggingface.co before a long run.
p.add_argument("--size", choices=["4b", "8b"], default="4b",
               help="4b: same size as the laptop model; 8b: more knowledge, for the 12+ GB GPU PC only")
p.add_argument("--base", default=None, help="override the Hugging Face repo picked by --size")
p.add_argument("--data", default=os.path.join(HERE, "glados_dataset_final.jsonl"))
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--seq", type=int, default=2048)
p.add_argument("--batch", type=int, default=0, help="per-device batch; 0 = pick from VRAM")
p.add_argument("--out", default=None, help="GGUF path (default per --size, next to the Modelfiles)")
p.add_argument("--no-gguf", action="store_true", help="only save the LoRA adapter")
args = p.parse_args()
PRESETS = {  # (base repo, output GGUF, Modelfile)
    "4b": ("huihui-ai/Qwen3-4B-Instruct-2507-abliterated", "glados-q4_k_m.gguf", "Modelfile"),
    "8b": ("huihui-ai/Qwen3-8B-abliterated", "glados-8b-q4_k_m.gguf", "Modelfile.8b"),
}
base, out_name, modelfile = PRESETS[args.size]
args.base = args.base or base
args.out = args.out or os.path.join(HERE, out_name)
# Instruct-2507 never thinks. Hybrid Qwen3 (the 8B) is run in non-thinking mode: every reply after the
# last user turn starts with an empty <think></think>, which Modelfile.8b reproduces at inference.
hybrid = "2507" not in args.base

assert torch.cuda.is_available(), "No CUDA GPU visible (in WSL: update the Windows NVIDIA driver)"
vram = torch.cuda.get_device_properties(0).total_memory / 2**30
if args.size == "8b":
    batch = args.batch or (2 if vram >= 15 else 1)
else:
    batch = args.batch or (4 if vram >= 15 else 2 if vram >= 11 else 1)
accum = max(1, 16 // batch)  # keep the effective batch of 16 used on Colab
print(f"{torch.cuda.get_device_name(0)} {vram:.1f} GB -> batch {batch} x accum {accum}")

# %% Model
model, tokenizer = FastLanguageModel.from_pretrained(args.base, max_seq_length=args.seq, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42,
)

# %% Dataset (json loaded by hand: mixed tool/no-tool messages break Arrow schemas)
with open(args.data, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False) for r in rows]
if not hybrid:  # Unsloth may ship the hybrid template for 2507 too; its empty <think> must go
    texts = [t.replace("<think>\n\n</think>\n\n", "") for t in texts]
ds = Dataset.from_dict({"text": texts}).train_test_split(test_size=0.05, seed=42)
print(len(ds["train"]), "train /", len(ds["test"]), "eval")

# %% Train (loss only on GLaDOS's replies)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=ds["train"], eval_dataset=ds["test"],
    args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=batch, gradient_accumulation_steps=accum,
        packing=False,  # Unsloth packs by default: short examples collapse into very few steps
        num_train_epochs=args.epochs, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=10,
        logging_steps=10, eval_strategy="epoch", optim="adamw_8bit", weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        seed=42, output_dir=os.path.join(HERE, "outputs"), report_to="none",
    ),
)
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n",
)
trainer.train()
model.save_pretrained(os.path.join(HERE, "outputs", "lora"))
tokenizer.save_pretrained(os.path.join(HERE, "outputs", "lora"))

# %% Quick test
FastLanguageModel.for_inference(model)
for q in ["Comment faire cuire des pâtes ?", "What's the capital of Australia?", "Tu es nulle."]:
    ids = tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                        add_generation_prompt=True, enable_thinking=False,
                                        return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=120, temperature=0.7, top_p=0.8)
    print(q, "->", tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True), "\n")

# %% Export GGUF Q4_K_M for Ollama
if not args.no_gguf:
    gguf_dir = os.path.join(HERE, "outputs", "gguf")
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method="q4_k_m")
    found = sorted(glob.glob(os.path.join(gguf_dir, "**", "*.gguf"), recursive=True)
                   + glob.glob(gguf_dir + "*.gguf"), key=os.path.getmtime)
    assert found, f"no .gguf produced under {gguf_dir}"
    shutil.move(found[-1], args.out)
    name = "glados-ft" if args.size == "4b" else "glados-ft-8b"
    print("GGUF ->", args.out, f"\nNext: ollama create {name} -f training/{modelfile}")
