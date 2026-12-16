"""Checks that Ollama's runner builds the same prompt as transformers from the model's chat_template.jinja.

Usage: render_check.py <hf-dir> <runner-url> <out.json>
Ollama 0.40 renders chat prompts in its llama-server runner from the GGUF's embedded chat template
(log: `template selection ... selected=gguf_chat_template`). <runner-url> is that runner (`pgrep -a llama-server`
shows its --port while the model is loaded); its /apply-template returns the prompt. Exit 0 only if every case
matches byte for byte.
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}

CASES = {
    "user": {"messages": [{"role": "user", "content": "Hei!"}]},
    "system-nothink": {"think": False, "messages": [
        {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "What is 2+2?"}]},
    "multi-turn-think": {"think": True, "messages": [
        {"role": "user", "content": "My name is Ingrid."},
        {"role": "assistant", "thinking": "She gave her name.", "content": "Nice to meet you, Ingrid."},
        {"role": "user", "content": "What is my name?"}]},
    "tools": {"tools": [WEATHER], "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Oslo?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
        {"role": "tool", "content": "{\"temp_c\": -3}"}]},
}


def hf_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if "thinking" in m:
            m["reasoning_content"] = m.pop("thinking")
        if "tool_calls" in m:
            m["tool_calls"] = [{"type": "function", **c} for c in m["tool_calls"]]
        out.append(m)
    return out


def runner_prompt(url, case):
    msgs = []  # llama-server takes OpenAI-style tool calls: type, id, arguments as a JSON string
    for m in case["messages"]:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [{"type": "function", "id": f"c{i}", "function": {
                "name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}
                for i, c in enumerate(m["tool_calls"])]
        if m["role"] == "tool":
            m["tool_call_id"] = "c0"
        if "thinking" in m:
            m["reasoning_content"] = m.pop("thinking")
        msgs.append(m)
    body = {"messages": msgs}
    if "tools" in case:
        body["tools"] = case["tools"]
    if case.get("think") is False:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url + "/apply-template", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt"]


def main():
    hf_dir, url, out_path = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(hf_dir)
    results, bad = {}, 0
    for name, case in CASES.items():
        kw = {"enable_thinking": False} if case.get("think") is False else {}
        want = tok.apply_chat_template(hf_messages(case["messages"]), tools=case.get("tools"),
                                       add_generation_prompt=True, tokenize=False, **kw)
        got = runner_prompt(url, case)
        ok = want == got
        bad += not ok
        results[name] = {"ok": ok, "transformers": want, "runner": got}
        print(name, "ok" if ok else "DIFFERS")
    json.dump(results, open(out_path, "w"), indent=1, ensure_ascii=False)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
