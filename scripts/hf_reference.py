#!/usr/bin/env python3
"""Belebele answers from the original bf16 weights (transformers, CPU), to compare with a GGUF's answers.

Usage: hf_reference.py <hf-dir> <datasets-dir> <out.jsonl> <lang> [<lang> ...]   (lang: swe_Latn, arb_Arab, ...)
Same items and prompt as quality_check.py; thinking off (enable_thinking=False), greedy, at most 8 new tokens.
"""
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from quality_check import N_BELEBELE, belebele_prompt, right

hf, ds, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
tok = AutoTokenizer.from_pretrained(hf)
# config.json is transformers-5 style (rope_parameters.rope_theta); transformers 4.57 ignores it and uses 10000.
config = AutoConfig.from_pretrained(hf)
config.rope_theta = config.rope_parameters["rope_theta"]
assert config.rope_theta == 20000000, config.rope_theta
model = AutoModelForCausalLM.from_pretrained(hf, config=config, dtype=torch.bfloat16)
model.eval()
torch.set_num_threads(16)
with open(out, "w", encoding="utf-8") as f:
    for lang in sys.argv[4:]:
        rows = [json.loads(l) for l in open(ds / f"belebele-{lang}.jsonl", encoding="utf-8")]
        for i in (j * len(rows) // N_BELEBELE for j in range(N_BELEBELE)):
            t = time.time()
            ids = tok.apply_chat_template([{"role": "user", "content": belebele_prompt(rows[i])}],
                                          add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=8, do_sample=False)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            gold = str(rows[i]["correct_answer_num"])
            f.write(json.dumps({"set": "belebele-" + lang, "index": i, "gold": gold,
                                "right": right("belebele", gold, text), "answer": text, "error": None,
                                "seconds": round(time.time() - t, 1)}, ensure_ascii=False) + "\n")
            f.flush()
            print(lang, i, repr(text), flush=True)
