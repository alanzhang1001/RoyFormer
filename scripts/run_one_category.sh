#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PANEL_ROOT="${1:?Usage: run_one_category.sh PANEL_ROOT [DEVICE] [OUTPUT_ROOT]}"
DEVICE="${2:-cuda:0}"
OUTPUT_ROOT="${3:-$ROOT/results/reproduction/one_category}"
cd "$ROOT"

COMMON=(
  --panel-path "$PANEL_ROOT/category_store_week_panel.csv"
  --splits-path "$PANEL_ROOT/rolling_splits.json"
  --device "$DEVICE"
  --epochs 30 --batch-size 512 --learning-rate 0.001
  --optimizer adam --weight-decay 0 --warmup-fraction 0
  --grad-clip 1 --patience 6 --min-epochs 10
  --sigma-grid 0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0
  --backbone transformer --alpha-mode mixture --alpha-components dynamic
  --transformer-d-model 64 --transformer-heads 4
  --transformer-layers 2 --transformer-ff-dim 128
  --transformer-dropout 0.1
)

python src/train_cesformer.py \
  "${COMMON[@]}" \
  --output-root "$OUTPUT_ROOT/demand"

python src/coli_cesformer.py \
  "${COMMON[@]}" \
  --output-root "$OUTPUT_ROOT/coli" \
  --base-mode fixed
