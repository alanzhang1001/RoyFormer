# CESFormer

Official implementation for **CESFormer: Utility Learning with Economic Axioms
for Behavior-Consistent Consumer Demand**.

CESFormer maps product histories and market context to dynamic CES weights with
an item-token Transformer. The CES economic layer enforces positivity, budget
adding-up, price monotonicity, expenditure monotonicity, and homogeneity by
construction. Roy's identity connects the learned utility representation to
observed expenditure shares, and the same fitted utility produces
cost-of-living indices.

## Setup

**Requirements:** Python 3.10+, PyTorch 2.0+, and a CUDA-capable GPU for the full
real-data experiments. The synthetic smoke test runs on CPU.

```bash
conda env create -f environment.yml
conda activate cesformer
```

or:

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
bash scripts/run_synthetic_smoke.sh
```

## Method

For a category-store-week observation, CESFormer encodes item-level
availability, imputation indicators, lagged expenditure shares, causal
training-period store means, and shared seasonal/market variables. Current
prices are excluded from the Transformer and enter only through the CES layer.

The locked paper model uses dynamic-only CES weights:

```text
alpha_theta(Z) = softmax(Transformer_theta(Z)).
```

Store means and lagged shares are context features, not output mixture
branches. Given substitution elasticity `sigma`, predicted shares are

```text
s_hat_i = alpha_i(Z) p_i^(1-sigma)
          / sum_j alpha_j(Z) p_j^(1-sigma).
```

See [docs/METHOD.md](docs/METHOD.md) for the complete specification and
economic guarantees.

## Data

### Synthetic economies

The synthetic evaluation covers CES elasticities 0.5, 1.5, and 3.0 and a
Cobb-Douglas economy. True utility and COLI are held out from training.

```bash
bash scripts/run_synthetic_paper.sh
```

### Dominick's scanner data

The real-data evaluation uses the Dominick's Finer Foods Database from the
Kilts Center at the University of Chicago Booth School of Business. Raw and
processed scanner data are not redistributed.

The paper configuration uses:

- 28 product categories;
- 20 stable UPCs per category;
- a 52-week pre-evaluation design period that fixes UPC/store universes;
- causal price filling without backward fill;
- 40/6/6-week chronological train/validation/test windows;
- a 26-week rolling step;
- recursive lagged-share inputs within each six-week test block;
- three seeds: 1234, 2027, and 3407.

See [docs/DATA.md](docs/DATA.md) for download, preprocessing, and demographic
configuration.

## Reproduction

Run one prepared category:

```bash
bash scripts/run_one_category.sh \
  data/processed/dominicks/cer_top20 \
  cuda:0 \
  results/reproduction/cereal
```

Run the full locked CESFormer and matched MLP-CES experiment:

```bash
bash scripts/reproduce_main.sh 0,1,2,3
```

Run the component/context ablation:

```bash
bash scripts/reproduce_ablation.sh 0,1,2,3
```

Run the store-income heterogeneity analysis:

```bash
bash scripts/reproduce_store_heterogeneity.sh 0,1,2,3
```

The main launcher always passes `--alpha-components dynamic`. Detailed output
and hardware notes are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Main results

Compact result files are included under [results/paper](results/paper). They
predate the causal-preprocessing revision and are retained only as historical
artifacts; regenerate all real-data results before reporting numbers from the
current leakage-safe pipeline.

### Demand prediction

Across 28 categories:

| Model | Macro share RMSE | CESFormer gain |
|---|---:|---:|
| CESFormer | **0.04004** | — |
| MLP-CES | 0.04470 | 10.43% |
| Best simple predictor | 0.04627 | 13.46% |
| FW-LA-AIDS | 0.05702 | 29.77% |

CESFormer has lower RMSE than MLP-CES in all 28 categories for each of the
three seeds.

### Synthetic recovery

Across all four synthetic settings, utility-ranking correlation is at least
0.998 and COLI MAPE is at most 1.6%.

### Store-market heterogeneity

On a strict common sample with 83 stores and 28 categories, the normalized
low-income-minus-high-income index-growth gap is 0.00948 under Laspeyres and
0.00137 under CESFormer, an 85.6% narrowing without a sign reversal. See
[docs/STORE_HETEROGENEITY.md](docs/STORE_HETEROGENEITY.md).

## Project structure

```text
CESFormer/
├── configs/                 # Locked method and data configurations
├── data/                    # Local-only raw and processed data locations
├── docs/                    # Method, data, and reproduction documentation
├── results/paper/           # Compact auditable paper results
├── scripts/                 # Main reproduction entry points
└── src/
    ├── train_cesformer.py
    ├── run_cesformer_main.py
    ├── run_cesformer_ablation.py
    ├── coli_cesformer.py
    └── run_store_heterogeneity_experiment.py
```

## Citation

```bibtex
@inproceedings{zhang2027cesformer,
  title  = {CESFormer: Utility Learning with Economic Axioms for
            Behavior-Consistent Consumer Demand},
  author = {Zhang, Shulun and Zeng, Shipei and Rao, Deyu and Ma, Chenhao},
  year   = {2027},
  note   = {Manuscript}
}
```

## License

The code is released under the MIT License. Dominick's data remain subject to
the terms of the original data provider.
