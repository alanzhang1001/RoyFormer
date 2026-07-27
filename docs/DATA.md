# Data configuration

## Synthetic data

The paper experiment simulates 10 products, 150 stores, and 156 weeks. It
covers CES elasticities 0.5, 1.5, and 3.0 and a Cobb-Douglas economy. Weeks are
split chronologically into 60% training, 20% validation, and 20% test blocks.

Prices, expenditure, and observed shares are available for training. True
preferences, utility, and the exact Konus COLI are used only for held-out
evaluation.

## Dominick's scanner data

The real-data experiments use the Dominick's Finer Foods Database distributed
by the Kilts Center at the University of Chicago Booth School of Business. This
repository does not redistribute the provider's raw archives or derived
panels.

### Required files

Place category movement and UPC files under `data/raw/dominicks/`, together
with the shared customer-count and demographic archives:

```text
data/raw/dominicks/
├── wcer.zip                 # Example category movement file
├── upccer.csv               # Example category UPC table
├── ccount_stata.zip         # Store-week customer counts
└── demo_stata.zip           # Store demographics, including income
```

Category movement and UPC files can be fetched with
`scripts/download_dominicks.sh`. Obtain the shared files from the official
Dominick's download page.

### Panel construction

For each category:

1. Normalize movement and UPC columns.
2. Convert bundle prices to per-unit prices.
3. Reserve the earliest 52 valid category weeks as a pre-evaluation design period.
4. Using only that design period, select 20 UPCs with at least 60% week coverage
   and freeze the UPC and store universes.
5. Construct a dense category-store-week panel for subsequent weeks.
6. Fill missing prices using historical forward fill only. Remaining missing
   values use UPC medians estimated from the design period; backward fill is
   prohibited.
7. Compute quantities, category expenditure, and expenditure shares and retain
   observation/imputation indicators and price-source audit fields.
8. Exclude the design period from evaluation and construct 40/6/6-week rolling
   train/validation/test windows with step 26.

Example:

```bash
python src/prepare_dominicks_category_panel.py \
  --movement-path data/raw/dominicks/wcer.zip \
  --upc-path data/raw/dominicks/upccer.csv \
  --customer-count-path data/raw/dominicks/ccount_stata.zip \
  --demographics-path data/raw/dominicks/demo_stata.zip \
  --output-dir data/processed/dominicks/cer_top20 \
  --top-n-items 20 \
  --min-week-coverage 0.60 \
  --design-window-size 52 \
  --train-window-size 40 \
  --val-window-size 6 \
  --test-window-size 6 \
  --step-size 26
```

The output layout is:

```text
data/processed/dominicks/<category>_top20/
├── category_store_week_panel.csv
├── dense_store_week_item_panel.csv
├── panel_diagnostics.csv
├── price_imputation_audit.csv
├── rolling_splits.json
├── selected_items.csv
├── selected_stores.csv
└── metadata.json
```

Training requires only `category_store_week_panel.csv` and
`rolling_splits.json`.

## Store-income configuration

The heterogeneity analysis reads the recorded `income` field from
`demo_stata.zip`. Among stores with non-missing income, the bottom quartile is
labeled low income and the top quartile high income.

Income is never supplied to CESFormer. It is merged after prediction and used
only to define descriptive store groups. The strict analysis sample keeps test
weeks for which both CESFormer and Laspeyres indices are finite.

## Leakage controls

UPC/store selection and fallback price statistics use only the pre-evaluation
design period. Price filling never looks forward: each imputed row records the
latest permissible source week, and preprocessing asserts that this source is
not later than the row itself. Store-average shares, missing-lag fallbacks, and
customer-count imputations are estimated only from the training weeks of each
rolling window.

The primary six-week test evaluation is fixed-origin with respect to share
outcomes: the first test week can use the final pre-test observed share, while
later test weeks use recursively predicted shares. `--test-lag-mode observed`
is retained only for a separately labeled online one-step-ahead diagnostic.
