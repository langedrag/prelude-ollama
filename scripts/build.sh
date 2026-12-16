#!/bin/bash
# Builds the Prelude SFT v0.1 GGUFs and Ollama models. CPU only.
# Run in the work folder (hf/, base-tok/, llama.cpp/ with llama-quantize and llama-tokenize built, venv/):
#   setsid nohup scripts/build.sh > build.log 2>&1 < /dev/null &
# Each step logs one line; a failed check stops the script (set -e).
set -euo pipefail
. venv/bin/activate
L=llama.cpp
OUT=prelude-sft-v0.1
TAG=prelude-sft-v0.1:9b
log() { echo "$(date -Is) $*"; }
disk() { p=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$p" -lt 80 ] || { log "STOP disk ${p}%"; exit 1; }; log "disk ${p}%"; }
mkdir -p results

log "1 tokenizer"
python scripts/prepare_tokenizer.py hf base-tok

log "2 convert bf16"; disk
python scripts/convert.py $L hf --outtype bf16 --outfile $OUT-bf16.gguf > results/convert.log 2>&1
python $L/gguf-py/gguf/scripts/gguf_dump.py --no-tensors $OUT-bf16.gguf > results/gguf-header.txt
grep -q "qwen3.block_count = 36" results/gguf-header.txt
grep -q "qwen3.rope.freq_base = 20000000.0" results/gguf-header.txt
grep -q "tokenizer.ggml.add_space_prefix = False" results/gguf-header.txt
log "header ok"

for q in Q4_K_M Q8_0; do
  log "3 quantize $q"; disk
  $L/build/bin/llama-quantize $OUT-bf16.gguf $OUT-$q.gguf $q > results/quantize-$q.log 2>&1
  python scripts/check_tokenizer.py hf $OUT-$q.gguf $L/build/bin/llama-tokenize results/tokenizer-check-$q.json \
    hf/README.md hf/chat_template.jinja
done
sha256sum $OUT-*.gguf > results/sha256.txt
ls -l $OUT-*.gguf >> results/sha256.txt

for q in Q4_K_M Q8_0; do
  case $q in Q4_K_M) t=$TAG-q4_K_M ;; Q8_0) t=$TAG-q8_0 ;; esac
  log "4 ollama create $t"; disk
  sed "s|@GGUF@|$PWD/$OUT-$q.gguf|" Modelfile.in > Modelfile.$q
  { printf 'LICENSE """'; cat LICENSE; printf '"""\n'; } >> Modelfile.$q
  ollama create $t -f Modelfile.$q > results/create-$q.log 2>&1
  curl -s localhost:11434/api/show -d "{\"model\":\"$t\"}" > results/show-$q.json
  python -c "import json,sys; d=json.load(open('results/show-$q.json')); print('capabilities', d.get('capabilities'))"
done
log "done"; disk
