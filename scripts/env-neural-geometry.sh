#!/usr/bin/env bash
# Source this file before local Neural Geometry model downloads or experiments:
#
#   source scripts/env-neural-geometry.sh
#
# It only sets non-secret local paths. Do not add tokens or credentials here.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'source this file instead of executing it:\n  source scripts/env-neural-geometry.sh\n' >&2
  exit 2
fi

export NG_LAB_ROOT="${NG_LAB_ROOT:-$HOME/Research/neural-geometry-lab}"
export NG_HF_CACHE_ROOT="${NG_HF_CACHE_ROOT:-$NG_LAB_ROOT/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$NG_HF_CACHE_ROOT/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$NG_HF_CACHE_ROOT/transformers}"
export MLX_CACHE_DIR="${MLX_CACHE_DIR:-$NG_LAB_ROOT/cache/mlx}"
export NG_MODEL_ROOT="${NG_MODEL_ROOT:-$NG_LAB_ROOT/models}"
export NG_ARTIFACT_ROOT="${NG_ARTIFACT_ROOT:-$NG_LAB_ROOT/artifacts}"
export NG_RUN_ROOT="${NG_RUN_ROOT:-$NG_LAB_ROOT/runs}"
export NG_REPORT_ROOT="${NG_REPORT_ROOT:-$NG_LAB_ROOT/reports}"
export WANDB_DIR="${WANDB_DIR:-$NG_LAB_ROOT/cache/wandb}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_ENTITY="${WANDB_ENTITY:-invariant-dynamics}"
export WANDB_PROJECT="${WANDB_PROJECT:-neural-geometry}"

mkdir -p \
  "$HF_HUB_CACHE" \
  "$TRANSFORMERS_CACHE" \
  "$MLX_CACHE_DIR" \
  "$WANDB_DIR" \
  "$NG_MODEL_ROOT" \
  "$NG_ARTIFACT_ROOT/activations" \
  "$NG_ARTIFACT_ROOT/behavior" \
  "$NG_ARTIFACT_ROOT/projections" \
  "$NG_ARTIFACT_ROOT/topology" \
  "$NG_ARTIFACT_ROOT/gates" \
  "$NG_RUN_ROOT" \
  "$NG_REPORT_ROOT/generated"

printf 'NG_LAB_ROOT=%s\n' "$NG_LAB_ROOT"
printf 'HF_HUB_CACHE=%s\n' "$HF_HUB_CACHE"
printf 'MLX_CACHE_DIR=%s\n' "$MLX_CACHE_DIR"
printf 'WANDB_DIR=%s\n' "$WANDB_DIR"
printf 'WANDB_MODE=%s\n' "$WANDB_MODE"
printf 'WANDB_ENTITY=%s\n' "$WANDB_ENTITY"
printf 'WANDB_PROJECT=%s\n' "$WANDB_PROJECT"
