"""Checks that a GGUF tokenizes exactly like the model's own tokenizer.json.

Usage: check_tokenizer.py <hf-dir> <gguf> <llama-tokenize> <out.json> [text files...]
Each text file is split into paragraphs; every paragraph, plus the built-in samples, is tokenized by
transformers (tokenizer.json in <hf-dir>) and by llama-tokenize on the GGUF. Exit 0 only if all match.
"""
import json
import subprocess
import sys

from transformers import AutoTokenizer

SAMPLES = [
    "Hello, world! How are you today?",
    "Hyvää huomenta! Mitä kuuluu?",
    "Grüß Gott, wie geht's? Straße, Größe, Äpfel.",
    "Où est la bibliothèque ? C'est à côté de l'école.",
    "Zażółć gęślą jaźń. Dzień dobry!",
    "Hei! Hvordan går det? Blåbærsyltetøy.",
    "Καλημέρα, τι κάνεις;",
    "Добрий день! Як справи?",
    "Bună ziua, ce mai faci?",
    "def f(x):\n    return x  *  2\n\n\n\tif   x:\n\t\tpass",
    "a  b   c    d     e      f       g        h",
    "   leading spaces and trailing   ",
    "1234567890 3.14159 1e-9 0x1F",
    "emoji 🙂🚀 and CJK 中文 日本語",
    "<|im_start|>user\nHei!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHallo",
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>',
]


def gguf_ids(binary, gguf, text):
    out = subprocess.run(
        [binary, "-m", gguf, "--ids", "--no-escape", "--log-disable", "-p", text],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def main():
    hf_dir, gguf, binary, out_path, *files = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(hf_dir)
    texts = list(SAMPLES)
    for f in files:
        texts += [p for p in open(f, encoding="utf-8").read().split("\n\n") if p.strip()]
    results, bad = [], 0
    for t in texts:
        a = tok(t)["input_ids"]
        b = gguf_ids(binary, gguf, t)
        ok = a == b
        bad += not ok
        results.append({"text": t[:200], "ok": ok, "hf": a if not ok else len(a), "gguf": b if not ok else len(b)})
    json.dump({"texts": len(texts), "mismatches": bad, "results": results}, open(out_path, "w"), indent=1,
              ensure_ascii=False)
    print(f"{len(texts)} texts, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
