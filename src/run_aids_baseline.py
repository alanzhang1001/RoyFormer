"""Linear Approximate AIDS demand baseline on Dominick's panels.

This is a lightweight structural demand baseline for the paper experiments. It
fits expenditure shares using the Linear Approximate AIDS form

    s_i = a_i + sum_j gamma_ij log p_j + beta_i log(x / P_stone),

where the Stone price index uses training-period mean expenditure shares. The
system is estimated as multi-output ridge regression for numerical stability and
the ridge penalty is selected on the validation split. Predictions are clipped
and renormalized to valid expenditure shares before computing the same metrics as
the other real-data baselines.

The goal is not to claim a fully welfare-ready AIDS COLI, but to provide a
recognizable structural share baseline alongside CESFormer.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _paths import REAL_EXPERIMENT_OUTPUTS_DIR
from run_real_data_baselines import (
    build_evaluation_masks,
    build_panel_arrays,
    compute_metrics,
    normalize_share_predictions,
    shares_to_quantities,
)


ALPHA_GRID = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]


def parse_args():
    parser = argparse.ArgumentParser(description="Run LA-AIDS structural share baseline.")
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--max-windows", type=int, default=0)
    return parser.parse_args()


def build_aids_features(df: pd.DataFrame, price_cols: list[str], mean_share: np.ndarray) -> np.ndarray:
    prices = df[price_cols].to_numpy(dtype=np.float64)
    log_prices = np.log(np.clip(prices, 1e-8, None))
    log_stone = log_prices @ mean_share.reshape(-1, 1)
    expenditure = df["category_expenditure"].to_numpy(dtype=np.float64).reshape(-1, 1)
    log_real_exp = np.log(np.clip(expenditure, 1e-8, None)) - log_stone
    return np.concatenate([log_prices, log_real_exp], axis=1)


def fit_aids_model(X_train, y_train, X_val, y_val):
    best_alpha = None
    best_score = None
    best_model = None
    for alpha in ALPHA_GRID:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha, fit_intercept=True, random_state=1234)),
            ]
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = float(np.sqrt(mean_squared_error(y_val.reshape(-1), pred.reshape(-1))))
        if best_score is None or score < best_score:
            best_alpha = alpha
            best_score = score
            best_model = model
    return best_alpha, best_score, best_model


def evaluate_predictions(arrays, split, dataset_name, dataset_df, pred_share, selection_info):
    share_cols = arrays.share_cols
    qty_cols = arrays.qty_cols
    price_cols = arrays.price_cols
    fallback_share = dataset_df[share_cols].mean().to_numpy(dtype=np.float64)
    pred_share = normalize_share_predictions(pred_share, fallback_share)
    true_share = dataset_df[share_cols].to_numpy(dtype=np.float64)
    true_qty = dataset_df[qty_cols].to_numpy(dtype=np.float64)
    prices = dataset_df[price_cols].to_numpy(dtype=np.float64)
    expenditure = dataset_df["category_expenditure"].to_numpy(dtype=np.float64)
    pred_qty = shares_to_quantities(pred_share, expenditure, prices)
    metrics = compute_metrics(
        y_share_true=true_share,
        y_share_pred=pred_share,
        y_qty_true=true_qty,
        y_qty_pred=pred_qty,
        expenditure=expenditure,
        subset_masks=build_evaluation_masks(dataset_df, price_cols, arrays.lag_price_cols),
    )
    pred_frame = dataset_df[["store", "week", "category_expenditure"]].copy()
    pred_frame["window_idx"] = split["window_idx"]
    pred_frame["model"] = "la_aids_ridge"
    pred_frame["dataset"] = dataset_name
    pred_frame["actual_top1_item"] = np.argmax(true_share, axis=1)
    pred_frame["pred_top1_item"] = np.argmax(pred_share, axis=1)
    return {
        "window_idx": split["window_idx"],
        "model": "la_aids_ridge",
        "dataset": dataset_name,
        "selection_info": selection_info,
        "rows": int(len(dataset_df)),
        **metrics,
    }, pred_frame


def run_split(arrays, split):
    panel = arrays.panel
    train_df = panel.loc[panel["week"].isin(split["train_weeks"])].copy()
    val_df = panel.loc[panel["week"].isin(split["val_weeks"])].copy()
    test_df = panel.loc[panel["week"].isin(split["test_weeks"])].copy()

    mean_share_train = train_df[arrays.share_cols].mean().to_numpy(dtype=np.float64)
    mean_share_train_val = pd.concat([train_df, val_df], axis=0)[arrays.share_cols].mean().to_numpy(dtype=np.float64)

    X_train = build_aids_features(train_df, arrays.price_cols, mean_share_train)
    y_train = train_df[arrays.share_cols].to_numpy(dtype=np.float64)
    X_val = build_aids_features(val_df, arrays.price_cols, mean_share_train)
    y_val = val_df[arrays.share_cols].to_numpy(dtype=np.float64)

    best_alpha, best_val_rmse, _ = fit_aids_model(X_train, y_train, X_val, y_val)

    train_val_df = pd.concat([train_df, val_df], axis=0)
    X_train_val = build_aids_features(train_val_df, arrays.price_cols, mean_share_train_val)
    y_train_val = train_val_df[arrays.share_cols].to_numpy(dtype=np.float64)
    X_test = build_aids_features(test_df, arrays.price_cols, mean_share_train_val)

    final_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=best_alpha, fit_intercept=True, random_state=1234)),
        ]
    )
    final_model.fit(X_train_val, y_train_val)
    pred_test = final_model.predict(X_test)
    row, pred_frame = evaluate_predictions(
        arrays,
        split,
        "test",
        test_df,
        pred_test,
        selection_info=f"alpha={best_alpha},val_share_rmse={best_val_rmse:.6f}",
    )
    return row, pred_frame


def build_report(summary_df: pd.DataFrame, args, output_dir: Path) -> str:
    row = summary_df.iloc[0]
    return "\n".join(
        [
            "# LA-AIDS Structural Share Baseline",
            "",
            f"- Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Panel: `{args.panel_path}`",
            f"- Splits: `{args.splits_path}`",
            f"- Output: `{output_dir}`",
            "",
            "## Test Summary",
            "",
            "| model | share_rmse | share_mae | qty_wape | top1_acc |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| {row['model']} | {row['share_rmse']:.4f} | {row['share_mae']:.4f} | {row['qty_wape']:.4f} | {row['top1_accuracy']:.4f} |",
            "",
            "This is a Linear Approximate AIDS share baseline estimated with multi-output ridge regression. It is used as a structural predictive baseline, not as a full welfare/COLI estimator.",
            "",
        ]
    )


def main():
    args = parse_args()
    arrays = build_panel_arrays(args.panel_path)
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    if args.max_windows > 0:
        splits = splits[: args.max_windows]

    output_dir = (
        Path(args.output_root)
        if args.output_root
        else REAL_EXPERIMENT_OUTPUTS_DIR / f"la_aids_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    preds = []
    for split in splits:
        row, pred = run_split(arrays, split)
        rows.append(row)
        preds.append(pred)
        pd.DataFrame(rows).to_csv(output_dir / "window_level_results_partial.csv", index=False)
        pd.concat(preds, ignore_index=True).to_csv(output_dir / "test_predictions_partial.csv", index=False)
        print(
            f"[Window {split['window_idx']:02d}] {row['selection_info']} "
            f"test_share_rmse={row['share_rmse']:.4f}",
            flush=True,
        )

    result_df = pd.DataFrame(rows)
    summary = (
        result_df.groupby(["model", "dataset"], as_index=False)[
            [
                "rows",
                "share_rmse",
                "share_mae",
                "qty_rmse",
                "qty_mae",
                "qty_wape",
                "revenue_weighted_share_mae",
                "top1_accuracy",
                "zero_expenditure_share",
            ]
        ]
        .mean(numeric_only=True)
    )
    result_df.to_csv(output_dir / "window_level_results.csv", index=False)
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "report.md").write_text(build_report(summary, args, output_dir), encoding="utf-8")
    print(f"[Saved] {output_dir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
