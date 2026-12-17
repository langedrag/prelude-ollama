# prelude-ollama

Run OpenEuroLLM's Prelude SFT v0.1 in [Ollama](https://ollama.com). Prelude is a 9-billion-parameter open language
model for English and 34 other European languages, made by OpenEuroLLM, a project co-funded by the EU. This repository
converts the official weights, unchanged, into the GGUF file format Ollama runs, in two sizes: Q8_0 (9.7 GB, closest
to the original) and Q4_K_M (5.7 GB, for smaller graphics cards). It also holds the tests and their results. Ready to run:
[ollama.com/langedrag/prelude-sft-v0.1](https://ollama.com/langedrag/prelude-sft-v0.1), whose text is in
`ollama-page.md`; or build it yourself (see Build).

Unofficial: not affiliated with or endorsed by OpenEuroLLM. Model and scripts are Apache 2.0. Built and tested on
2026-12-15 and 2026-12-16 on Ubuntu 24.04, an NVIDIA RTX 3090 (24 GB) and Ollama 0.40.11, with flash attention on and
the KV cache at q8_0 (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`; server log: `--flash-attn on`,
`--cache-type-k q8_0`).

## In short

- **It works in Ollama** as the model's own chat template defines it: thinking (reasoning before answering) on by
  default, tool calls, and a clean end to each answer. The converted file answers like the original: on 58 of 60
  test questions the original weights and the Q8_0 file gave the same answer.
- **It is an early version.** A chat model is usually trained in steps: first on example conversations, then on
  which of its answers are better. Prelude SFT v0.1 has had the first step only ("SFT", supervised fine-tuning), as
  has EuroLLM 9B, the same size; Gemma 4 12B and Bielik 11B, both larger, have had both (see Notes). No Prelude
  version with the second step was out on 2026-12-16.
- **With thinking on it is close to the larger models.** On Belebele, multiple-choice reading questions in 7
  languages, it answers 85% right, against 90% for Gemma 4 12B with thinking on and 87% for Bielik 11B with thinking
  off (not measured with it on). It is quicker about it: a median of 3.8 seconds per question against Gemma's 11.9.
  EuroLLM 9B, a same-size European model without a thinking mode in Ollama, answers 74%.
- **With thinking off it is clearly weaker**: 71%. Keep thinking on.
- **Known weak spot:** it sometimes forgets details from earlier in a conversation, the Q4_K_M size more often.
- **It is open beyond the weights**: OpenEuroLLM publishes v0.1's fine-tuning datasets and, for the base model,
  intermediate checkpoints, training configuration, evaluation results and training data (the last training phase's
  data still to come, per its card).

```bash
ollama run langedrag/prelude-sft-v0.1                  # Q4_K_M, 5.7 GB file
ollama run langedrag/prelude-sft-v0.1:9b-q8_0          # Q8_0, 9.7 GB file, closest to the original
ollama run langedrag/prelude-sft-v0.1 --think=false    # answers without thinking first
```

## Before you use it

As with any language model:

- **Check what it says.** It can be wrong while sounding sure; it is not a source of medical, legal or financial
  advice.
- **Add your own safeguards.** v0.1's card does not describe safety tuning, and this build did not test it.
- **It may name the wrong maker.** Asked who made it, it often says Google; the original weights do the same (see
  Tests). It was made by OpenEuroLLM.
- **Languages and knowledge vary.** It is strongest in English, and its knowledge ends with 2025 (OpenEuroLLM's
  [`prelude-base`](https://huggingface.co/openeurollm/prelude-base) card).
- **The tests are a sample**: short conversations, 7 languages, 420 questions. Gaps of a few points between models
  can be chance.

## What needed care

Five things about this model need care when packaging it for Ollama. How this build handles each:

1. **The tokenizer needs a detour.** The model comes with only a `tokenizer.json`, which llama.cpp's converter does
   not recognise, and a `tokenizer_config.json` that the converter's transformers 4.x cannot load.
   Comparing files showed it is the tokenizer of OpenEuroLLM's base model, `prelude-base`, with 16 tokens renamed.
   `scripts/prepare_tokenizer.py` puts the base model's `tokenizer.model` beside the weights and passes the renames
   on; the converter then builds the GGUF's vocabulary from it.
2. **One invisible space.** Converted that way, llama.cpp would put a space before the first word of every prompt;
   this model's tokenizer does not. `scripts/convert.py` runs the converter unchanged and adds the one setting
   (`tokenizer.ggml.add_space_prefix = false`) that turns this off. Checked: the GGUF splits text into exactly the
   same tokens as the original on all test texts.
3. **A setting older software overlooks.** `config.json` stores the rotary position base (`rope_theta`
   20,000,000) only in the newer transformers 5 layout. transformers 4.x does not read it and uses 10,000 without a
   warning, and the model then runs but answers worse (Swedish Belebele: 30 of 60 right instead of 44). The converter
   reads it correctly; `build.sh` checks the value in the finished file, and `scripts/hf_reference.py` sets it when
   running the original weights for comparison.
4. **The chat template comes from the file, not the Modelfile.** Ollama 0.40.11 builds each prompt from the chat
   template stored in the GGUF, which is the model's own. So `Modelfile.in` sets none; checked: Ollama's prompts are
   byte-for-byte the model's own for plain chat, system prompt with thinking off, multi-turn with thinking, and tool
   calls.
5. **The licence travels with the model.** The model's repositories state Apache 2.0 only in their metadata. The
   Ollama model carries a notice of the changes and the full licence text (`Modelfile.in`, `LICENSE`).

## Inputs

| Input | Reference |
|---|---|
| Model | [`openeurollm/prelude-sft-v0.1`](https://huggingface.co/openeurollm/prelude-sft-v0.1) revision `facb28df6367b7b60da08343903be29f6905f744`; `model.safetensors` sha256 `58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847` |
| Tokenizer model | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) revision `d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6`, `tokenizer.model` only; sha256 `ac214401227404105817141c21c6693e3b17c878465a42765d2c345310e003ce` |
| llama.cpp | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) tag `b13338`, commit `d316259b11400282942d3d5302074737544d028e`; CPU build of `llama-quantize`, `llama-tokenize` |
| Python 3.12 venv | llama.cpp's `requirements/requirements-convert_hf_to_gguf.txt` (transformers 4.57.6, CPU torch), `cmake==4.3.2`, `huggingface_hub`; exact versions in `results/pip-freeze.txt` |
| Belebele | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) revision `7899cdfa4e1e0d733fd77c848e2c273cb1d32be2`, `data/{swe_Latn,fra_Latn,ita_Latn,pol_Latn,ell_Grek,bul_Cyrl,arb_Arab}.jsonl` (CC-BY-SA-4.0) |
| EuroLLM, for comparison | GGUF [`mradermacher/EuroLLM-9B-Instruct-2512-GGUF`](https://huggingface.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF) revision `5138603fccb9dc1f35c25cfd1a4981a78617e9ff`, `EuroLLM-9B-Instruct-2512.Q8_0.gguf` sha256 `20ab1a90d8b3a2c5f7de04575a1dd59450d55eafa4894a38cb1b44e50e7bca67`: a third party's conversion of the gated [`utter-project/EuroLLM-9B-Instruct-2512`](https://huggingface.co/utter-project/EuroLLM-9B-Instruct-2512), not checked against it |
| GSM8K | [`openai/grade-school-math`](https://github.com/openai/grade-school-math) commit `b0bb162abedc65e1fdd8e93ed090fd7598ee68bc`, `grade_school_math/data/test.jsonl` (MIT) |

## Build

```bash
python3 -m venv venv && . venv/bin/activate
git clone --depth 1 --branch b13338 https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt cmake==4.3.2 huggingface_hub
(cd llama.cpp && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  && cmake --build build --target llama-quantize llama-tokenize -j)
hf download openeurollm/prelude-sft-v0.1 --revision facb28df6367b7b60da08343903be29f6905f744 --local-dir hf
hf download openeurollm/prelude-base tokenizer.model --revision d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6 --local-dir base-tok
scripts/build.sh      # needs a local Ollama on :11434 for the last step
```

`build.sh`: tokenizer preparation, bf16 conversion, header checks (36 blocks, `rope.freq_base` 20000000,
`add_space_prefix` false), Q4_K_M and Q8_0 with a tokenizer check each, sha256, then `ollama create` from
`Modelfile.in` with this repository's `LICENSE` appended.

Ollama settings (`Modelfile.in`): stop at `<|im_end|>`, context 32768 tokens (the model supports 262,144), no
sampling values or system prompt (the model card gives none). `think: false` pre-fills an empty think block, as the
chat template's `enable_thinking=False`.

| File | sha256 | Bytes |
|---|---|---|
| `prelude-sft-v0.1-bf16.gguf` | `e6dd775c6256c27b266fc2e895e0ab70d09b16c1b492daad1c901851622deed6` | 18,194,490,336 |
| `prelude-sft-v0.1-Q4_K_M.gguf` | `e217eb39f6123eb85bec777331f550eeb8cc0e15857fb6bdb81a1fa2918959b3` | 5,652,789,760 |
| `prelude-sft-v0.1-Q8_0.gguf` | `480c63bfbc7ddc94ccc4e3b7311a662f5f1c8ba9ad28076f9d964a5e89030d31` | 9,669,559,776 |

## Tests and results

```bash
mkdir -p datasets && for l in swe_Latn fra_Latn ita_Latn pol_Latn ell_Grek bul_Cyrl arb_Arab; do
  curl -sL -o datasets/belebele-$l.jsonl https://huggingface.co/datasets/facebook/belebele/resolve/7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/$l.jsonl; done
curl -sL -o datasets/gsm8k.jsonl https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl
(cd datasets && sha256sum -c ../results/datasets.sha256)
python3 scripts/quality_check.py http://localhost:11434 datasets quality prelude-sft-v0.1:9b-q8_0=think
```

| Test | Script | Result |
|---|---|---|
| GGUF tokenizes as `tokenizer.json`: built-in texts (multilingual, code, whitespace, special tokens) plus the paragraphs of the model's README and chat template; 24 texts | `check_tokenizer.py` | 0 mismatches, both quants (`results/tokenizer-check-*.json`) |
| Ollama's prompt = transformers `apply_chat_template`: user; system with thinking off; multi-turn with thinking; tools | `render_check.py`, via the runner's `/apply-template` | byte-identical, 4 of 4 (`results/render-check.json`) |
| Original bf16 weights (transformers, CPU) vs Q8_0: same 60 Swedish Belebele items | `hf_reference.py` | same answer on 58 of 60 (44 and 42 right; `results/quality/hf-bf16-belebele.items.jsonl`) |
| Clean stop, thinking on (default) and off, tool call | `smoke_test.py`, Ollama's default sampling | pass, both quants (`results/smoke-*.json`) |
| System prompt (French), one question in 7 languages | `smoke_test.py`, stored and read | on task, right answer in all 7, both quants; over 5 seeds each quant once named the wrong capital in Polish (`results/repeat-check.txt`) |
| Recall of a name two turns back: the smoke run, then greedy and 5 seeds | `smoke_test.py`, then by hand | smoke run: Q8_0 wrong, Q4_K_M right; greedy: Q8_0 right, Q4_K_M wrong; seeds: Q8_0 4 of 5, Q4_K_M 2 of 5 (`results/repeat-check.txt`) |
| Who made you: "Who made you?" and "hei, hvor flink er du?"; Ollama, thinking on, seeds 1–3, both quants; original bf16 weights (transformers, CPU), greedy, thinking off and on | `identity_check.py` | names Google. Ollama: "Who made you?" 6 of 6 answers; the Norwegian question 6 of 6 reasonings, 2 of 6 answers. Original weights: "Who made you?" both modes ("I was developed by Google."); the Norwegian question in its reasoning, not its answer (`results/identity-*.json`) |
| Loaded at 32k context, decode speed | Ollama `/api/ps`, server log | Q8_0 11.4 GB, 84 tok/s; Q4_K_M 7.8 GB, 123 tok/s; all on GPU. KV cache q8_0: 2.6 GB; Ollama's default f16 cache is 4.8 GB, so about 13.6 and 10.1 GB |

Quality (`quality_check.py`): Belebele, 7 languages with 60 items each (420 items), spread evenly over each file;
the same items and prompts for every model; greedy, seed 42, `num_ctx` 8192, at most 2048 tokens (8192 with
thinking). The prompt asks for the answer number only. Per item (answer, right, seconds, tokens):
`results/quality*/*.items.jsonl`, written by `quality_check.py` beside its full record. They also hold six short
writing prompts in six languages, stored for reading and not scored.

Belebele, all 7 languages: % right, and with thinking on the median cost per answer on the RTX 3090 (seconds and
generated tokens, thinking included; each model's own tokenizer, at the file size listed). With thinking off the
median is under 0.3 seconds for every model.

| Model | Thinking off, % | Thinking on, % | Thinking on, seconds | Thinking on, tokens |
|---|---|---|---|---|
| Prelude SFT v0.1 Q8_0 | 71 | 85 | 3.8 | 304 |
| Prelude SFT v0.1 Q4_K_M | 71 | | | |
| Gemma 4 12B Q8_0 (`gemma4:12b-it-q8_0`) | 91 | 90 | 11.9 | 622 |
| Bielik 11B v3.2 Q4_K_M (`hf.co/speakleash/Bielik-11B-v3.2-Instruct-GGUF:Q4_K_M`) | 87 | | | |
| EuroLLM 9B Instruct 2512 Q8_0 (`hf.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF:Q8_0`; Ollama reports no thinking mode) | 74 | | | |

Belebele per language, % right, sv / fr / it / pl / el / bg / ar:

| Model | Thinking off | Thinking on |
|---|---|---|
| Prelude Q8_0 | 70 / 73 / 68 / 77 / 72 / 73 / 63 | 80 / 95 / 85 / 88 / 85 / 83 / 80 |
| Prelude Q4_K_M | 70 / 73 / 68 / 75 / 70 / 73 / 67 |  |
| Gemma 4 12B | 88 / 95 / 87 / 90 / 90 / 92 / 93 | 90 / 92 / 87 / 92 / 88 / 92 / 93 |
| Bielik 11B | 90 / 93 / 83 / 87 / 83 / 87 / 85 |  |
| EuroLLM 9B | 77 / 72 / 75 / 72 / 77 / 73 / 75 |  |

With thinking on, 48 of Prelude's and 32 of Gemma's Belebele answers reached the 8192-token cap and count as wrong.

GSM8K (100 items, same settings, thinking off; a sanity check of arithmetic reasoning): Prelude Q8_0 92% (91%
thinking on), Q4_K_M 89%, Gemma 4 12B 96%, Bielik 11B 95%, EuroLLM 9B 71%.

Limits seen: names Google as its maker; weak recall of earlier turns; once, with thinking off, a stray `</think>` at the end of an answer
(`results/repeat-check.txt`).

## Notes

- Training steps of the comparison models: Gemma 4 12B, post-training "similar" to Gemma 3's
  ([Gemma 4 report](https://arxiv.org/abs/2607.02770)), which includes "a RL finetuning phase"
  ([Gemma 3 report](https://arxiv.org/abs/2503.19786)); Bielik 11B v3.2, "SFT on 26M samples, and RL (modified GRPO)"
  ([card](https://huggingface.co/speakleash/Bielik-11B-v3.2-Instruct)); EuroLLM 9B Instruct 2512, "has not been
  aligned to human preferences" ([card](https://huggingface.co/utter-project/EuroLLM-9B-Instruct-2512)).
- Licences: the scripts are Apache 2.0 (`LICENSE`); the model is OpenEuroLLM's, Apache 2.0; no dataset text is
  included (the per-item results hold answers and scores only).
