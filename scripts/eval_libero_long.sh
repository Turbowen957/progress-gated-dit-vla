#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/checkpoint.ckpt [output_dir]" >&2
  exit 2
fi

CHECKPOINT="$1"
OUTPUT_DIR="${2:-eval_output}"
TASK_EMB="${LIBERO_TEXT_EMB_PATH:-libero_10_text_embs.pt}"

python eval_libero_long.py \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --device "${EVAL_DEVICE:-cuda:0}" \
  --episodes-per-task 10 \
  --max-steps 600 \
  --task-emb-path "$TASK_EMB"
