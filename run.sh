#!/bin/bash
# Full pipeline: data, 4-bit model, LoRA and QLoRA training, then scoring.
# ./run.sh train   stops after training.
set -euo pipefail
cd "$(dirname "$0")"
BASE=Qwen/Qwen2.5-1.5B-Instruct
QBASE=models/qwen-4bit
mkdir -p results
.venv/bin/python make_data.py
.venv/bin/python make_bench.py
[ -d "$QBASE" ] || .venv/bin/mlx_lm.convert --hf-path "$BASE" --mlx-path "$QBASE" -q --q-bits 4

train() {  # name model
  /usr/bin/time -l .venv/bin/mlx_lm.lora --train -c lora_config.yaml --model "$2" \
    --data data --adapter-path "adapters/$1" 2>&1 | tee "results/train_$1.log"
}

train lora  "$BASE"
train qlora "$QBASE"
[ "${1:-}" = train ] || .venv/bin/python score_all.py
