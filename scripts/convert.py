"""Runs llama.cpp's convert_hf_to_gguf.py and adds tokenizer.ggml.add_space_prefix = false.

Usage: convert.py <llama.cpp-dir> <convert_hf_to_gguf.py arguments...>
The converter's generic sentencepiece path writes no add_space_prefix, and llama.cpp then prepends a space to the
text; Prelude SFT v0.1's tokenizer.json does not (Metaspace, prepend_scheme "never").
"""
import runpy
import sys
from pathlib import Path

llama = Path(sys.argv[1])
sys.path[0:0] = [str(llama), str(llama / "gguf-py")]  # as running the converter directly would
import gguf  # noqa: E402

_add_tokenizer_model = gguf.GGUFWriter.add_tokenizer_model


def add_tokenizer_model(self, model):
    _add_tokenizer_model(self, model)
    self.add_add_space_prefix(False)


gguf.GGUFWriter.add_tokenizer_model = add_tokenizer_model
script = str(llama / "convert_hf_to_gguf.py")
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
