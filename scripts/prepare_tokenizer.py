"""Makes prelude-sft-v0.1's tokenizer convertible by llama.cpp's convert_hf_to_gguf.py (transformers 4.x).

Usage: prepare_tokenizer.py <sft-dir> <prelude-base-dir>
prelude-sft-v0.1 ships only tokenizer.json, which llama.cpp's BPE path does not recognise. It is prelude-base's
sentencepiece tokenizer with 16 tokens renamed and no leading-space prefix, so the converter's sentencepiece path
gives the same ids, with:
  tokenizer.model        base's, unchanged (convert.py writes add_space_prefix = false: Metaspace prepend "never")
  tokenizer_config.json  the model's, rewritten for transformers 4.x: no add_prefix_space, fast tokenizer class,
                         additional_special_tokens, added_tokens_decoder from tokenizer.json (the renames), BOS on
The original config is kept as tokenizer_config.orig.json. check_tokenizer.py verifies the result.
"""
import json
import os
import shutil
import sys

sft, base = sys.argv[1:3]
orig = os.path.join(sft, "tokenizer_config.orig.json")
if not os.path.exists(orig):
    shutil.copy(os.path.join(sft, "tokenizer_config.json"), orig)

c = json.load(open(orig))
c.pop("add_prefix_space", None)  # forces transformers 4.x to rebuild a slow tokenizer
c["tokenizer_class"] = "PreTrainedTokenizerFast"  # transformers 5 "backend": "tokenizers"
c["additional_special_tokens"] = c.pop("extra_special_tokens")  # transformers 5 name
keys = ("content", "lstrip", "normalized", "rstrip", "single_word", "special")
added = json.load(open(os.path.join(sft, "tokenizer.json")))["added_tokens"]
c["added_tokens_decoder"] = {str(t["id"]): {k: t[k] for k in keys} for t in added}
c["add_bos_token"], c["add_eos_token"] = True, False  # tokenizer.json post_processor prepends <bos>
json.dump(c, open(os.path.join(sft, "tokenizer_config.json"), "w"), indent=2, ensure_ascii=False)

shutil.copy(os.path.join(base, "tokenizer.model"), os.path.join(sft, "tokenizer.model"))
print("tokenizer prepared:", len(c["added_tokens_decoder"]), "added tokens")
