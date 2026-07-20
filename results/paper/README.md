# Paper-level result summaries

These compact files are generated from the locked CESFormer experiment suite.
They make the reported aggregate results auditable without redistributing raw
scanner data, per-observation predictions, logs, or checkpoints.

## Demand and ablation

- `demand_category_comparison.csv`: CESFormer and matched MLP-CES, three-seed
  category means.
- `demand_baseline_comparison.csv`: CESFormer, MLP-CES, best simple predictor,
  and FW-LA-AIDS.
- `component_ablation_macro.csv`: macro-average context/component ablation.
- `component_ablation_category.csv`: category-level ablation results.
- `demand_seed_stability.csv`: seed-level macro RMSE and win counts.

## Synthetic recovery

- `synthetic_summary.csv`: held-out utility and COLI recovery across the four
  synthetic economies.

## Store-market heterogeneity

The `store_heterogeneity/` directory contains the strict common-sample
summary, category results, seed and base-week sensitivity, missingness checks,
channel standardizations, and alpha-group summaries.

Large generated outputs remain excluded by `.gitignore`.
