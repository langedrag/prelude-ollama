<!-- The text of ollama.com/langedrag/prelude-sft-v0.1: the description field, then the readme, pasted as is. -->

## Short description (one line)

Unofficial package of OpenEuroLLM's Prelude SFT v0.1: a 9B open model for English and 34 other European languages, with thinking and tool calls.

## Readme

**Unofficial.** This is an Ollama package of OpenEuroLLM's [Prelude SFT v0.1](https://huggingface.co/openeurollm/prelude-sft-v0.1). It is not made or endorsed by OpenEuroLLM. If they publish an official Ollama version, this page will point to it.

Prelude is a 9-billion-parameter open language model for English and 34 other European languages. It is made by OpenEuroLLM, a project co-funded by the EU.

```
ollama run langedrag/prelude-sft-v0.1                    # Q4_K_M, 5.7 GB file
ollama run langedrag/prelude-sft-v0.1:9b-q8_0            # Q8_0, 9.7 GB file, closest to the original
ollama run langedrag/prelude-sft-v0.1 --think=false      # answer without thinking first
```

### What this package is

- **Source:** the official weights, `openeurollm/prelude-sft-v0.1` revision `facb28df`. Licence: Apache 2.0, with the full text included.
- **Changed:** the weights were converted to GGUF and quantized to Q4_K_M and Q8_0. The tokenizer was rebuilt from the base model's with the model's token names, and the result was checked to split text exactly like the original's.
- **Not changed:** there was no extra training. The chat template is the model's own, so thinking, tool calls and system prompts work as the model defines them.
- **Settings:** context 32,768 tokens and a stop at `<|im_end|>`. There are no sampling values and no system prompt, because the model card gives none. The page lists 256K context because that is the model's maximum; using more context needs much more memory.

### Tests

Tested on 2026-12-15 and 2026-12-16 with Ollama 0.40.11 on an RTX 3090 (24 GB).

- On 58 of 60 test questions, the original weights and the Q8_0 file gave the same answer.
- On Belebele (reading questions in 7 languages, 420 items), Q8_0 got 85% right with thinking on and 71% with it off. Q4_K_M got 71% with thinking off; it was not measured with thinking on. Keep thinking on.
- Memory at 32K context: about 10 GB (Q4_K_M) and 14 GB (Q8_0) with Ollama's default settings, and 7.8 GB and 11.4 GB as measured with the KV cache at q8_0.

The method, scripts, every result and comparisons with other models are at [github.com/langedrag/prelude-ollama](https://github.com/langedrag/prelude-ollama).

### Before you use it

As with any language model:

- **It is an early version.** It has been trained on example conversations, the first step of a chat model's training. No Prelude version with the next step, training on which of its answers are better, was out on 2026-12-16.
- **Check what it says.** It can be wrong while sounding sure. It is not a source of medical, legal or financial advice.
- **Add your own safeguards.** The model card does not describe safety tuning, and this package did not test it.
- **It may name the wrong maker.** Asked who made it, it often says Google; the original weights do the same. It was made by OpenEuroLLM.
- **Languages and knowledge vary.** It is strongest in English, and its knowledge ends with 2025.

Questions or problems: [GitHub issues](https://github.com/langedrag/prelude-ollama/issues).
