# Reproducibility guide

## Level 1: CPU smoke test

```bash
bash scripts/run_synthetic_smoke.sh
```

This checks imports, model construction, training, validation selection,
utility recovery, and COLI output generation.

## Level 2: paper-scale synthetic experiment

```bash
bash scripts/run_synthetic_paper.sh
```

This runs all four preference families and three seeds.

## Level 3: one real-data category

Regenerate category panels with the current causal preprocessing before running
real-data experiments. Panels made by versions that selected UPCs or imputed
prices from the complete sample are not compatible with the current protocol.

After preparing a category panel:

```bash
bash scripts/run_one_category.sh \
  data/processed/dominicks/cer_top20 \
  cuda:0 \
  results/reproduction/cereal
```

The script trains CESFormer with dynamic-only weights and then constructs a
fixed-base COLI series.

## Level 4: full main experiment

Prepare all 28 category panels and run:

```bash
bash scripts/reproduce_main.sh 0,1,2,3
```

The launcher runs three demand-estimation seeds, matched MLP-CES, the synthetic
experiment, structural consistency checks, COLI construction, and base-week
sensitivity. The locked settings are stored in `configs/paper.json`.

## Level 5: component and context ablation

```bash
bash scripts/reproduce_ablation.sh 0,1,2,3
```

The variants are:

- full CESFormer;
- no lag context;
- no causal store context;
- neither lag nor store context;
- no dynamic Transformer weights;
- matched MLP-CES.

## Level 6: store-market heterogeneity

```bash
bash scripts/reproduce_store_heterogeneity.sh 0,1,2,3
```

This command requires `data/raw/dominicks/demo_stata.zip`. Income is merged
only after model estimation.

To reproduce the common-weight/common-price channel decomposition:

```bash
bash scripts/reproduce_store_heterogeneity_channels.sh \
  0,1,2,3 \
  results/reproduction/store_heterogeneity
```

## Output integrity

Each training directory contains `runtime.json` and `model_config.json`.
Launchers save a manifest and one log per job. Paper tables should be generated
from compact files under each run's `metrics/` directory rather than from
individual prediction files.

A correct main-run manifest contains:

```text
--alpha-mode mixture --alpha-components dynamic
```

The first option is an implementation pathway; the second makes the final CES
weights exactly the Transformer softmax output.

For the primary demand experiment, `model_config.json` must also contain:

```text
"test_lag_mode": "recursive"
```

Each processed category directory must report a 52-week design period,
`future_backfill_enabled: false`, and include `price_imputation_audit.csv`.

## Hardware notes

The CPU smoke test is intentionally small. The full 28-category, three-seed
experiment is designed for multiple CUDA GPUs. GPU identifiers are supplied by
the caller and are not hard-coded in the model.
