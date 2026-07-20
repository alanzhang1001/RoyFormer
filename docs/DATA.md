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
3. Select 20 stable UPCs with at least 60% week coverage.
4. Construct a dense category-store-week panel.
5. Compute quantities, category expenditure, and expenditure shares.
6. Retain observation and imputed-price indicators.
7. Construct 40/6/6-week rolling train/validation/test windows with step 26.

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
├── rolling_splits.json
├── selected_items.csv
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

Store-average shares, missing-lag fallbacks, and customer-count imputations are
estimated only from the training weeks of each rolling window. Lagged shares
precede the prediction week. Validation and test outcomes are never used to
construct training-period context.
