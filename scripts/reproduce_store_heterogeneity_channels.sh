#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUS="${1:-0,1,2,3}"
LOCKED="${2:-$ROOT/results/reproduction/store_heterogeneity}"
OUT="${3:-$ROOT/results/reproduction/store_heterogeneity_channels}"
cd "$ROOT"

python src/run_store_heterogeneity_channel_recovery.py \
  --output-root "$OUT" \
  --locked-root "$LOCKED" \
  --gpus "$GPUS" \
  --skip-completed
