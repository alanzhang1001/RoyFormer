#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUS="${1:-0,1,2,3}"
OUT="${2:-$ROOT/results/reproduction/store_heterogeneity}"
cd "$ROOT"

python src/run_store_heterogeneity_experiment.py \
  --output-root "$OUT" \
  --gpus "$GPUS" \
  --skip-completed
