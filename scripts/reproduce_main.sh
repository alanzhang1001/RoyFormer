#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUS="${1:-0,1,2,3}"
OUT="${2:-$ROOT/results/reproduction/main}"
cd "$ROOT"

python src/run_cesformer_main.py \
  --run-dir "$OUT" \
  --gpus "$GPUS" \
  --stages synthetic,demand,coli,consistency,base_sensitivity \
  --include-mlp \
  --skip-completed
