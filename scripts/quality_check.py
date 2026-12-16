#!/usr/bin/env python3
"""Quality check: Belebele (7 languages) and GSM8K through Ollama's /api/chat, scored by script; writing samples stored.

Usage: quality_check.py <ollama-url> <datasets-dir> <out-dir> <model>[=think|=belebele-think[:<level>]] ...
  <datasets-dir>: belebele-<lang>.jsonl (Belebele's data/<lang>.jsonl) and gsm8k.jsonl (GSM8K's test.jsonl); README, Inputs.
  =think: the model also runs GSM8K with thinking on. =belebele-think: only Belebele, thinking on;
  :<level> sends think as that level (e.g. high), for models whose template ignores think: true.
Greedy (temperature 0), seed 42, num_ctx 8192.
Writes <out-dir>/<model-slug>.jsonl (every request and Ollama's full reply), <model-slug>.items.jsonl (the same
without request and dataset text: what results/ publishes) and scores.json (this run's models), and prints a score
table. Standard library only.
"""
import json, re, sys, time, urllib.request
from pathlib import Path

LANGS = ["swe_Latn", "fra_Latn", "ita_Latn", "pol_Latn", "ell_Grek", "bul_Cyrl", "arb_Arab"]
N_BELEBELE, N_GSM8K = 60, 100
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}
WRITING = [  # stored for reading, not scored
    ("nb", "Skriv et kort avsnitt (5-6 setninger) om hvorfor allemannsretten er viktig i Norge."),
    ("sv", "Förklara kort för en tioåring hur en värmepump fungerar."),
    ("fi", "Kirjoita lyhyt sähköposti, jossa pyydät kollegaa siirtämään huomisen kokouksen iltapäivään."),
    ("de", "Fasse die Vor- und Nachteile von Homeoffice in fünf Stichpunkten zusammen."),
    ("pl", "Napisz krótki opis Krakowa dla turysty, w trzech zdaniach."),
    ("en", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain briefly."),
]


def belebele_prompt(r):
    return ("Read the passage and answer the multiple-choice question. Reply with the number of the correct "
            "answer only: 1, 2, 3 or 4.\n\nPassage: " + str(r["flores_passage"]) + "\n\nQuestion: " + str(r["question"]) +
            "\n\n" + "\n".join(f"{n}. {r['mc_answer' + n]}" for n in "1234") + "\n\nAnswer (1, 2, 3 or 4):")


def last_number(s):
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", s)
    return nums[-1].replace(",", "") if nums else None


def right(kind, gold, text):
    try:
        if kind == "gsm8k":
            n = last_number(text)
            return n is not None and float(n) == float(gold)
        return set(re.findall(r"(?<![\d.])[1-4](?!\d|\.\d)", text)) == {gold}
    except ValueError:
        return False


def items(ds):
    out = []
    for lang in LANGS:
        rows = [json.loads(l) for l in open(ds / f"belebele-{lang}.jsonl", encoding="utf-8")]
        for i in (j * len(rows) // N_BELEBELE for j in range(N_BELEBELE)):
            out.append(("belebele-" + lang, i, str(rows[i]["correct_answer_num"]), belebele_prompt(rows[i])))
    rows = [json.loads(l) for l in open(ds / "gsm8k.jsonl", encoding="utf-8")]
    for i in (j * len(rows) // N_GSM8K for j in range(N_GSM8K)):
        gold = str(rows[i]["answer"]).split("####")[-1].strip().replace(",", "")
        out.append(("gsm8k", i, gold, str(rows[i]["question"]) +
                    "\n\nThink step by step, then end with the final answer as a number."))
    return out


def chat(url, model, prompt, think):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {**OPTIONS, "num_predict": 8192 if think else 2048}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return body, json.load(r)


def item(s, i, gold, ok, err, seconds, rep):
    """One line of <model-slug>.items.jsonl: the record without request and dataset text (Belebele is CC-BY-SA).
    A GSM8K answer keeps its last 200 characters, where the final number is."""
    rep = rep or {}
    msg = rep.get("message", {})
    answer = msg.get("content", "")
    return {"set": s, "index": i, "gold": gold, "right": ok, "answer": answer[-200:] if s.startswith("gsm8k") else answer,
            "thinking_chars": len(msg.get("thinking") or ""), "eval_count": rep.get("eval_count"),
            "done_reason": rep.get("done_reason"), "error": err, "seconds": seconds}


def main():
    url, ds, out = sys.argv[1].rstrip("/"), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    its = items(ds)
    table = {}
    for spec in sys.argv[4:]:
        model, _, flag = spec.partition("=")
        caps = json.load(urllib.request.urlopen(urllib.request.Request(
            url + "/api/show", json.dumps({"model": model}).encode())))["capabilities"]
        off = False if "thinking" in caps else None      # think:false only where the model knows thinking
        if flag.startswith("belebele-think"):         # Belebele only, thinking on, optionally at a level
            level = flag.partition(":")[2] or True
            runs = [(s + "-think", i, g, p, level) for s, i, g, p in its if s.startswith("belebele")]
        else:
            runs = [(s, i, g, p, off) for s, i, g, p in its]
            if flag == "think":
                runs += [(s + "-think", i, g, p, True) for s, i, g, p in its if s == "gsm8k"]
            runs += [("writing-" + lang, n, None, p, off) for n, (lang, p) in enumerate(WRITING)]
        path = out / (re.sub(r"[^a-z0-9]+", "-", model.lower()) + ".jsonl")
        score = table.setdefault(model, {})
        with open(path, "w", encoding="utf-8") as f, open(path.with_suffix(".items.jsonl"), "w", encoding="utf-8") as fi:
            for k, (s, i, gold, prompt, think) in enumerate(runs):
                t = time.time()
                try:
                    req, rep = chat(url, model, prompt, think)
                    text, err = rep.get("message", {}).get("content", ""), None
                except Exception as e:      # a failed request counts as wrong
                    req, rep, text, err = None, None, "", repr(e)
                ok = right("gsm8k" if s.startswith("gsm8k") else "belebele", gold, text) if gold else None
                sec = round(time.time() - t, 2)
                f.write(json.dumps({"set": s, "index": i, "gold": gold, "right": ok, "error": err,
                                    "seconds": sec, "request": req, "reply": rep}, ensure_ascii=False) + "\n")
                fi.write(json.dumps(item(s, i, gold, ok, err, sec, rep), ensure_ascii=False) + "\n")
                f.flush()
                fi.flush()
                if gold:
                    score.setdefault(s, [0, 0])
                    score[s][0] += bool(ok)
                    score[s][1] += 1
                print(f"{model} {k + 1}/{len(runs)} {s} {'ok' if ok else ('-' if ok is None else 'WRONG')}", flush=True)
    sets = sorted({s for v in table.values() for s in v})
    print("\n| model | " + " | ".join(sets) + " |")
    for m, v in table.items():
        print(f"| {m} | " + " | ".join(f"{v[s][0]}/{v[s][1]}" if s in v else "" for s in sets) + " |")
    (out / "scores.json").write_text(json.dumps({"options": OPTIONS, "scores": table}, indent=1))


if __name__ == "__main__":
    main()
