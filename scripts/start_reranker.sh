#!/usr/bin/env bash
# Start the model that sorts the search results. Usage: scripts/start_reranker.sh path/to/model.gguf
set -euo pipefail

model=${1:?"Usage: $0 path/to/model.gguf"}
server=$(command -v llama-server || true)

# Ollama brings its own copy of llama-server, but does not add it to PATH.
ollama=/usr/local/lib/ollama
if [[ -z $server && -x $ollama/llama-server ]]; then
    server=$ollama/llama-server
    if [[ -e $ollama/cuda_v13/libggml-cuda.so ]]; then
        export LD_LIBRARY_PATH=$ollama:$ollama/cuda_v13
        export GGML_BACKEND_PATH=$ollama/cuda_v13/libggml-cuda.so
    fi
fi
if [[ -z $server ]]; then
    echo "llama-server is not found. Install llama.cpp or Ollama." >&2
    exit 1
fi

# A text must fit into one batch, so the batch is as big as the context.
exec "$server" --model "$model" --reranking --embedding --pooling rank \
    --host 127.0.0.1 --port 8081 --n-gpu-layers 99 \
    --ctx-size 4096 --batch-size 4096 --ubatch-size 4096
