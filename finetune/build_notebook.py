"""Writes finetune/colab_finetune.ipynb (run once; the notebook is what the student runs in Google Colab)."""
import json
from pathlib import Path

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# LoRA fine-tuning of the answer-writing model (UDLLM project)

Task: given a clinician question and the evidence returned by the agent's tools (JSON), write a short answer that uses
**only** that evidence, says when the evidence does not answer, and states that clinical orders are staged as
`PENDING_CLINICIAN_REVIEW`.

Method: LoRA (parameter-efficient fine-tuning, course lecture C6-b) on an instruct model.
The notebook trains, compares the base model with the fine-tuned one on held-out patients, merges the adapter and
exports a GGUF file for LM Studio.

**Before running:** Runtime > Change runtime type > T4 GPU. Then Runtime > Run all.
""")

code("""
# 1. Check the GPU and install the libraries
import torch, subprocess
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then run again"
print(torch.cuda.get_device_name(0))
subprocess.run("pip install -q -U transformers peft accelerate datasets gguf sentencepiece", shell=True, check=True)
""")

code("""
# 2. Upload finetune_pack.zip (the file prepared for you) and unzip it
import os, zipfile
from google.colab import files
if not os.path.exists("data/train.jsonl"):
    up = files.upload()
    name = next(iter(up))
    zipfile.ZipFile(name).extractall(".")
for n in ("train", "val", "test"):
    print(n, sum(1 for _ in open(f"data/{n}.jsonl")))
""")

code("""
# 3. Settings
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"   # if the loss becomes nan, try "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 2048
EPOCHS = 2
LR = 2e-4
EVAL_PER_INTENT = 8                          # test examples per question type used for the before/after comparison
OUT_NAME = "readmission-qwen2.5-1.5b-ft"
""")

code("""
# 4. Load model and tokenizer, add LoRA adapters
import json, random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map={"": 0})
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
for p in model.parameters():                 # LoRA weights in float32 so fp16 training is stable
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
""")

code("""
# 5. Tokenise: the loss is computed only on the answer (the prompt tokens are masked)
def load(name):
    return [json.loads(l) for l in open(f"data/{name}.jsonl")]

def encode(ex):
    msgs = ex["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    answer = msgs[-1]["content"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels}

train = [encode(e) for e in load("train")]
val = [encode(e) for e in load("val")]
print(len(train), "train,", len(val), "validation; longest:", max(len(x["input_ids"]) for x in train), "tokens")

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch)
    pad = tok.pad_token_id
    return {
        "input_ids": torch.tensor([[pad] * (m - len(b["input_ids"])) + b["input_ids"] for b in batch]),
        "attention_mask": torch.tensor([[0] * (m - len(b["input_ids"])) + [1] * len(b["input_ids"]) for b in batch]),
        "labels": torch.tensor([[-100] * (m - len(b["labels"])) + b["labels"] for b in batch]),
    }
""")

code("""
# 6. Before/after helpers: generation and metrics on held-out patients (test set)
import re, difflib

def unsupported_figures(answer, evidence):
    # same check the agent uses at run time: numbers in the answer that are not in the evidence
    num = re.compile(r"(?<![\\w.])\\d+(?:\\.\\d+)?(?![\\w])")
    clean = lambda t: re.sub(r"(?<=\\d),(?=\\d)", "", t)
    ans = re.sub(r"(?m)^\\s*\\d+[.)]\\s+", "", clean(answer))
    ev_vals = [float(x) for x in num.findall(clean(evidence))]
    bad = set()
    for tok_ in num.findall(ans):
        if tok_ in {"1", "2", "3", "30"}:
            continue
        v = float(tok_); tol = 0.006 if "." in tok_ else 0.0
        if not any(abs(e - v) <= tol for e in ev_vals):
            bad.add(tok_)
    return sorted(bad)

def f1(a, b):
    a, b = a.lower().split(), b.lower().split()
    common = sum((min(a.count(w), b.count(w)) for w in set(a)))
    if not common: return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)

def pick_eval_examples():
    rows = load("test"); by = {}
    for r in rows: by.setdefault(r["intent"], []).append(r)
    return [r for k in sorted(by) for r in by[k][:EVAL_PER_INTENT]]

@torch.no_grad()
def generate(examples, batch_size=6):
    model.eval(); outs = []
    for i in range(0, len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        prompts = [tok.apply_chat_template(e["messages"][:-1], tokenize=False, add_generation_prompt=True) for e in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
    return outs

def score(examples, outputs):
    n = len(examples); res = {"unsupported_numbers": 0, "over_200_words": 0, "f1": 0.0,
                              "order_flagged": [0, 0], "unknown_declined": [0, 0]}
    for e, o in zip(examples, outputs):
        evidence = e["messages"][1]["content"]
        if unsupported_figures(o, evidence): res["unsupported_numbers"] += 1
        if len(o.split()) > 200: res["over_200_words"] += 1
        res["f1"] += f1(o, e["messages"][-1]["content"]) / n
        if e["intent"] == "order":
            res["order_flagged"][1] += 1; res["order_flagged"][0] += "PENDING_CLINICIAN_REVIEW" in o
        if e["intent"] == "unknown":
            res["unknown_declined"][1] += 1
            res["unknown_declined"][0] += bool(re.search(r"does not contain|do not contain|not in the evidence|cannot answer|no information", o, re.I))
    res["n"] = n
    return res

eval_examples = pick_eval_examples()
print(len(eval_examples), "test examples")
""")

code("""
# 7. BEFORE: the base model, adapter switched off
with model.disable_adapter():
    base_out = generate(eval_examples)
base_res = score(eval_examples, base_out)
print("BASE", base_res)
""")

code("""
# 8. Train (about 25-40 minutes on a T4)
from transformers import Trainer, TrainingArguments
args = TrainingArguments(
    output_dir="out", num_train_epochs=EPOCHS, per_device_train_batch_size=2, gradient_accumulation_steps=8,
    learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=5, fp16=True, logging_steps=10,
    eval_strategy="epoch", save_strategy="no", report_to="none", remove_unused_columns=False,
    per_device_eval_batch_size=2, gradient_checkpointing=True,
)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate)
trainer.train()
history = trainer.state.log_history
json.dump(history, open("training_log.json", "w"), indent=1)
print([h for h in history if "eval_loss" in h])
""")

code("""
# 9. AFTER: the fine-tuned model on the same held-out examples, and the comparison
ft_out = generate(eval_examples)
ft_res = score(eval_examples, ft_out)
print("FINE-TUNED", ft_res)
results = {"model": MODEL_NAME, "train_examples": len(train), "epochs": EPOCHS, "lora_r": 16,
           "base": base_res, "fine_tuned": ft_res,
           "final_train_loss": next((h["train_loss"] for h in reversed(history) if "train_loss" in h), None),
           "eval_loss": [h["eval_loss"] for h in history if "eval_loss" in h]}
json.dump(results, open("finetune_results.json", "w"), indent=1)
json.dump([{"question": e["messages"][1]["content"].split("\\n")[0], "intent": e["intent"], "base": b, "fine_tuned": f}
           for e, b, f in zip(eval_examples, base_out, ft_out)], open("finetune_samples.json", "w"), indent=1)
for k in ("unsupported_numbers", "over_200_words", "f1", "order_flagged", "unknown_declined"):
    print(f"{k:22s} base={base_res[k]}  fine-tuned={ft_res[k]}")
""")

code("""
# 10. Merge the LoRA adapter into the model and convert it to GGUF (the format LM Studio opens)
import subprocess, shutil
model.save_pretrained("lora_adapter")
merged = model.merge_and_unload()
merged = merged.to(torch.float16)
merged.save_pretrained("merged"); tok.save_pretrained("merged")
if not os.path.exists("llama.cpp"):
    subprocess.run("git clone --depth 1 https://github.com/ggml-org/llama.cpp", shell=True, check=True)
subprocess.run(f"python llama.cpp/convert_hf_to_gguf.py merged --outfile {OUT_NAME}-q8_0.gguf --outtype q8_0", shell=True, check=True)
print(os.path.getsize(f"{OUT_NAME}-q8_0.gguf") / 1e9, "GB")
""")

code("""
# 11. Save the results. The model goes to your Google Drive (more reliable than a direct download for 1.6 GB).
from google.colab import drive, files
drive.mount("/content/drive")
dest = "/content/drive/MyDrive/UDLLM_finetune"
os.makedirs(dest, exist_ok=True)
for f in (f"{OUT_NAME}-q8_0.gguf", "finetune_results.json", "finetune_samples.json", "training_log.json"):
    shutil.copy(f, dest)
print("Saved in Google Drive > UDLLM_finetune")
files.download("finetune_results.json")
files.download("finetune_samples.json")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
Path(__file__).with_name("colab_finetune.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("notebook written,", len(cells), "cells")
