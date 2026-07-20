# Store-market heterogeneity

## Question

The application compares normalized category-level price-index growth for
stores serving lower- and higher-income neighborhoods. Income is used only for
post-estimation grouping; it is not a CESFormer input.

## Sample

- 83 stores have valid recorded neighborhood income.
- The bottom and top income quartiles contain 21 stores each.
- The analysis covers 28 categories.
- The strict common sample contains 255,024
  category-store-week-seed observations.
- Both CESFormer and Laspeyres indices must be finite.

## Main result

| Quantity | Low-minus-high gap |
|---|---:|
| Laspeyres normalized growth | 0.009480 |
| CESFormer normalized growth | 0.001366 |
| Change in gap | -0.008115 |
| Relative narrowing | 85.6% |

The sign does not reverse. The category-level correction contrast is negative
in 27 of 28 categories, and 11 of 28 remain significant after BH-FDR control at
5%.

## Channel standardization

| Cell | Low-minus-high correction contrast |
|---|---:|
| Own weights/basket, own prices | -0.008115 |
| Common weights/basket, own prices | -0.001250 |
| Own weights/basket, common prices | -0.005774 |
| Common weights/basket, common prices | -0.000094 |

The compact source tables are under
`results/paper/store_heterogeneity/`.

## Reproduction

```bash
bash scripts/reproduce_store_heterogeneity.sh 0,1,2,3
bash scripts/reproduce_store_heterogeneity_channels.sh \
  0,1,2,3 \
  results/reproduction/store_heterogeneity
```

The first command estimates the locked dynamic-only CESFormer model and creates
the common-sample analysis. The second replays the locked jobs to recover
base-period CES weights for the channel cells.
