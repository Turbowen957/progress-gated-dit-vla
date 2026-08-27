#!/usr/bin/env bash
set -euo pipefail

: "${LIBERO_DATASET_PATH:?Set LIBERO_DATASET_PATH to libero_10_merged.hdf5}"
export LIBERO_TEXT_EMB_PATH="${LIBERO_TEXT_EMB_PATH:-libero_10_text_embs.pt}"

python train.py \
  --config-name=train_diffusion_transformer_hybrid_workspace \
  task=libero_long_10 \
  ++policy.obs_encoder.crop_shape='[116,116]' \
  training.device="${TRAIN_DEVICE:-cuda:0}"
