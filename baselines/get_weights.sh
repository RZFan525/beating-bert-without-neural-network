#!/bin/bash
# The released weights of ANCE, BGE-base and the two BERT rerankers from Hugging Face, at the revisions we used. Writes to baselines/weights/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; mkdir -p weights/ance weights/bge-base weights/bert-base-msmarco weights/bert-large-msmarco; cd weights
get() { [ -s "$1" ] || { curl -fL --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
A=https://huggingface.co/sentence-transformers/msmarco-roberta-base-ance-firstp/resolve/ff271583209552b908399e7059ac79a2d88dccc3
B=https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt model.safetensors; do get ance/$f $A/$f; done
get ance/dense.safetensors $A/2_Dense/model.safetensors
get ance/norm.safetensors $A/3_LayerNorm/model.safetensors
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do get bge-base/$f $B/$f; done
C=https://huggingface.co/nboost/pt-bert-base-uncased-msmarco/resolve/abe6251787247f276cb523ccda5f2ac6577faa07
for f in config.json vocab.txt model.safetensors; do get bert-base-msmarco/$f $C/$f; done
D=https://huggingface.co/castorini/monobert-large-msmarco-finetune-only/resolve/52cc6f3f615d3049c3437020295e8ae649a47bff
for f in config.json vocab.txt model.safetensors; do get bert-large-msmarco/$f $D/$f; done
ls -la ance bge-base bert-base-msmarco bert-large-msmarco
