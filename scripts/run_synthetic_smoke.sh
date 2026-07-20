#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python src/build_synthetic_cesformer_recovery.py \
  --out-dir results/smoke/synthetic \
  --families ces_low,cobb_douglas \
  --upc-num 5 \
  --store-num 8 \
  --week-num 30 \
  --seed 1234 \
  --epochs 2 \
  --batch-size 64 \
  --sigma-grid 0.5,1.5 \
  --transformer-d-model 16 \
  --transformer-heads 2 \
  --transformer-layers 1 \
  --transformer-ff-dim 32 \
  --transformer-dropout 0.0 \
  --alpha-components dynamic \
  --device cpu
