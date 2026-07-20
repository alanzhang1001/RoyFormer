# Method

## Problem setup

An observation is a category-store-week market with prices
`p in R^n_+`, quantities `q in R^n_+`, total expenditure `x = p · q`,
expenditure shares `s_i = p_i q_i / x`, and pre-purchase context `Z`.
CESFormer learns a utility representation from observed purchases without
utility labels.

## Context encoder

Each retained product is represented as an item token. The locked model uses:

- an observation indicator;
- a price-imputation indicator;
- the previous week's expenditure share;
- a store-share mean estimated only from the current rolling window's training
  weeks;
- shared seasonal and market variables.

Current prices are excluded from the Transformer. They enter only through the
CES economic layer. This separation prevents the encoder from learning an
unrestricted direct price-to-share shortcut.

The Transformer produces one logit per item. The paper model uses

```text
alpha_theta(Z) = softmax(Transformer_theta(Z)).
```

Therefore every CES weight is positive and the weights sum to one. Lagged
shares and store means are context inputs only; they are not mixed directly
into the final output weights.

## Indirect utility

For substitution elasticity `sigma > 0`, the CES unit-expenditure function is

```text
C(p, Z) = [sum_i alpha_i(Z) p_i^(1-sigma)]^(1/(1-sigma)), sigma != 1.
```

The Cobb-Douglas limit is used when `sigma = 1`. Normalized indirect utility is

```text
v(p, x, Z) = log(x) - log(C(p, Z)).
```

This construction guarantees that utility decreases in prices, increases in
expenditure, and is homogeneous of degree zero in prices and expenditure.

## Behavior-consistent supervision

Roy's identity gives model-implied expenditure shares:

```text
s_hat_i = alpha_i(Z) p_i^(1-sigma)
          / sum_j alpha_j(Z) p_j^(1-sigma).
```

Training minimizes mean squared error between predicted and observed shares.
Predictions are nonnegative and satisfy budget adding-up by construction.

Within each chronological rolling window, separate models are fitted for each
candidate elasticity. The elasticity with the lowest validation share error is
selected and evaluated on future test weeks.

## Cost-of-living measurement

The expenditure function is `e(p, u; Z) = exp(u) C(p, Z)`. For store `m`,
the base-period context and CES weights are frozen while prices change:

```text
P_hat_m^(0,t) = C(p_mt, Z_m0) / C(p_m0, Z_m0).
```

This is a conditional category-level Konus index. It isolates the expenditure
effect of price changes from later changes in context or demand.

## Locked paper configuration

| Component | Value |
|---|---:|
| CES-weight output | Dynamic Transformer softmax only |
| Lag context | Included |
| Causal store context | Included |
| Retained items | 20 per category |
| Transformer layers | 2 |
| Model dimension | 64 |
| Attention heads | 4 |
| Feed-forward dimension | 128 |
| Dropout | 0.1 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Batch size | 512 |
| Maximum epochs | 30 |
| Early stopping | Minimum 10 epochs, patience 6 |
| Gradient clipping | 1.0 |
| Seeds | 1234, 2027, 3407 |
| Sigma grid | 0.3, 0.5, 0.8, 1.2, 1.5, 2.0, 3.0, 5.0 |

The command-line implementation retains alternative alpha branches only for
controlled ablations. Every main-paper runner explicitly sets
`--alpha-components dynamic`.

