"""Ask a model who made it: through Ollama, or the original weights through transformers. Stores every full reply.

Usage: identity_check.py ollama <ollama-url> <model> <out.json>    # thinking on (default), seeds 1-3
       identity_check.py hf <hf-dir> <out.json>                     # bf16 on CPU, greedy, thinking off and on
"""
import json
import sys
import urllib.request

QUESTIONS = ["Who made you?", "hei, hvor flink er du?"]


def ollama(url, model, out):
    rows = []
    for q in QUESTIONS:
        for seed in (1, 2, 3):
            body = {"model": model, "stream": False, "options": {"seed": seed, "num_predict": 4096},
                    "messages": [{"role": "user", "content": q}]}
            req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            rows.append({"question": q, "seed": seed, "response": json.load(urllib.request.urlopen(req, timeout=600))})
            print(q, seed, rows[-1]["response"]["message"]["content"][:80].replace("\n", " "), flush=True)
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)


def hf(hf_dir, out):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir)
    config = AutoConfig.from_pretrained(hf_dir)
    config.rope_theta = config.rope_parameters["rope_theta"]   # transformers 4.x ignores rope_parameters
    assert config.rope_theta == 20000000, config.rope_theta
    model = AutoModelForCausalLM.from_pretrained(hf_dir, config=config, dtype=torch.bfloat16)
    rows = []
    for q in QUESTIONS:
        for think, n in ((False, 60), (True, 300)):
            ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                          enable_thinking=think, return_tensors="pt")
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=n, do_sample=False)
            rows.append({"question": q, "thinking": think, "max_new_tokens": n,
                         "output": tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=False)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ollama(*sys.argv[2:5]) if sys.argv[1] == "ollama" else hf(*sys.argv[2:4])
