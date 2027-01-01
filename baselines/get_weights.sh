#!/bin/bash
# The released weights of ANCE and BGE-base from Hugging Face, at the revisions we used. Writes to baselines/weights/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; mkdir -p weights/ance weights/bge-base; cd weights
get() { [ -s "$1" ] || { curl -fL --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
A=https://huggingface.co/sentence-transformers/msmarco-roberta-base-ance-firstp/resolve/ff271583209552b908399e7059ac79a2d88dccc3
B=https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt model.safetensors; do get ance/$f $A/$f; done
get ance/dense.safetensors $A/2_Dense/model.safetensors
get ance/norm.safetensors $A/3_LayerNorm/model.safetensors
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do get bge-base/$f $B/$f; done
ls -la ance bge-base
