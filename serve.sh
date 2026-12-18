#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.1 FLASHINFER_CUDA_ARCH_LIST=12.1a
export MAX_JOBS="${MAX_JOBS:-2}" OMP_NUM_THREADS=4
export NEMO_TRUNK=nvfp4 NEMO_FP8_HEAD=1 NEMO_CALIBRATE=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
model_dir="${MODEL_DIR:-$PWD/model}"
while read -r digest name; do
    test -s "$model_dir/$name" || { echo "Missing $name. Run assemble.py first." >&2; exit 1; }
done < model.sha256
exec python -m vllm.entrypoints.cli.main serve "$model_dir" \
  --host 127.0.0.1 --port "${PORT:-8888}" --served-model-name NemoChonk-SojuFX-Derisked-1M \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16 --max-num-seqs 4 \
  --max-model-len 1048576 --gpu-memory-utilization 0.64 \
  --mm-encoder-attn-backend TORCH_SDPA \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
