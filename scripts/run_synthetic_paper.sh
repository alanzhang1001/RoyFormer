#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/results/reproduction/synthetic}"
DEVICE="${2:-cuda:0}"
cd "$ROOT"

for SEED in 1234 2027 3407; do
  if [[ "$SEED" == "1234" ]]; then
    SEED_OUT="$OUT/synthetic"
  else
    SEED_OUT="$OUT/synthetic_seed$SEED"
  fi
  python src/build_synthetic_cesformer_recovery.py \
    --out-dir "$SEED_OUT" \
    --seed "$SEED" \
    --epochs 30 \
    --batch-size 512 \
    --sigma-grid 0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0 \
    --transformer-d-model 64 \
    --transformer-heads 4 \
    --transformer-layers 2 \
    --transformer-ff-dim 128 \
    --transformer-dropout 0.1 \
    --alpha-components dynamic \
    --device "$DEVICE"
done

python src/summarize_cesformer_runs.py --run-dir "$OUT"
