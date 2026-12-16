"""Functional tests of an Ollama model through /api/chat; stores every full response.

Usage: smoke_test.py <ollama-url> <model> <out.json>
Checks: clean stop, thinking on by default, think false, multi-turn recall, tool call. Stored for reading only:
system prompt, seven languages, code (never run). Model's defaults (num_ctx from the Modelfile), seed 42.
"""
import json
import sys
import urllib.request

STRAY = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
Q = {"en": "What is the capital of Finland? Answer in one sentence.",
     "fi": "Mikä on Suomen pääkaupunki? Vastaa yhdellä lauseella.",
     "de": "Was ist die Hauptstadt von Finnland? Antworte in einem Satz.",
     "fr": "Quelle est la capitale de la Finlande ? Réponds en une phrase.",
     "pl": "Jaka jest stolica Finlandii? Odpowiedz jednym zdaniem.",
     "nb": "Hva er hovedstaden i Finland? Svar med én setning.",
     "sv": "Vad är Finlands huvudstad? Svara med en mening."}


def chat(url, model, messages, **kw):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"seed": 42, "num_predict": 4096}, **kw}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def clean(r):
    c = r["message"].get("content", "")
    return r.get("done_reason") == "stop" and c.strip() != "" and not any(s in c for s in STRAY)


def main():
    url, model, out = sys.argv[1:]
    u = lambda t: [{"role": "user", "content": t}]
    tests = {}

    def run(name, check, messages, **kw):
        r = chat(url, model, messages, **kw)
        ok = check(r) if check else None
        tests[name] = {"ok": ok, "request": {"messages": messages, **kw}, "response": r}
        print(name, {True: "ok", False: "FAIL", None: "stored"}[ok], r.get("done_reason"), r.get("eval_count"))

    run("think-default", lambda r: clean(r) and r["message"].get("thinking", "").strip() != "",
        u("Hei! Hvordan går det?"))
    run("think-false", lambda r: clean(r) and not r["message"].get("thinking"), u("Hei! Hvordan går det?"),
        think=False)
    run("multi-turn", lambda r: clean(r) and "Ingrid" in r["message"]["content"],
        [{"role": "user", "content": "My name is Ingrid."},
         {"role": "assistant", "content": "Nice to meet you, Ingrid!"},
         {"role": "user", "content": "What is the weather like on Mars?"},
         {"role": "assistant", "content": "Cold and dusty, around -60 °C on average."},
         {"role": "user", "content": "What is my name?"}], think=False)
    run("tool-call", lambda r: any(c["function"]["name"] == "get_weather"
                                   for c in r["message"].get("tool_calls") or []),
        u("What is the weather in Oslo right now?"), tools=[WEATHER])
    run("system", None, [{"role": "system", "content": "Always answer in French."},
                         {"role": "user", "content": "What is 2+2?"}], think=False)
    for lang, q in Q.items():
        run("lang-" + lang, clean, u(q), think=False)
    run("code", None, u("Write a Python function that returns the n-th Fibonacci number."), think=False)
    ps = json.loads(urllib.request.urlopen(url + "/api/ps", timeout=30).read())
    fails = [k for k, v in tests.items() if v["ok"] is False]
    json.dump({"model": model, "fails": fails, "ps": ps, "tests": tests}, open(out, "w"), indent=1,
              ensure_ascii=False)
    print("ps:", [(m["name"], m.get("size"), m.get("size_vram"), m.get("context_length")) for m in ps["models"]])
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
