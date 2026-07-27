import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from _paths import REAL_EXPERIMENT_OUTPUTS_DIR

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RIDGE_ALPHA_GRID = [0.1, 1.0, 10.0, 100.0]
MLP_CONFIG_GRID = [
    {"hidden_layer_sizes": (64,), "alpha": 1e-4},
    {"hidden_layer_sizes": (128,), "alpha": 1e-4},
    {"hidden_layer_sizes": (128, 64), "alpha": 1e-4},
]


@dataclass
class PanelArrays:
    panel: pd.DataFrame
    item_ids: list[str]
    price_cols: list[str]
    qty_cols: list[str]
    share_cols: list[str]
    observed_cols: list[str]
    price_imputed_cols: list[str]
    lag_share_cols: list[str]
    lag_price_cols: list[str]
    store_dummy_cols: list[str]
    feature_cols: list[str]


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline experiments on real Dominick's category panels.")
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument(
        "--test-lag-mode",
        choices=["recursive", "observed"],
        default="recursive",
    )
    return parser.parse_args()


def detect_item_count(panel: pd.DataFrame) -> int:
    count = 0
    while f"item_{count + 1:02d}_share" in panel.columns:
        count += 1
    if count == 0:
        raise ValueError("No item share columns found in panel.")
    return count


def build_panel_arrays(panel_path: str | Path) -> PanelArrays:
    panel = pd.read_csv(panel_path, low_memory=False)
    item_count = detect_item_count(panel)

    price_cols = [f"item_{idx:02d}_price" for idx in range(1, item_count + 1)]
    qty_cols = [f"item_{idx:02d}_qty" for idx in range(1, item_count + 1)]
    share_cols = [f"item_{idx:02d}_share" for idx in range(1, item_count + 1)]
    observed_cols = [f"item_{idx:02d}_observed" for idx in range(1, item_count + 1)]
    price_imputed_cols = [f"item_{idx:02d}_price_imputed" for idx in range(1, item_count + 1)]
    item_ids = [str(panel[f"item_{idx:02d}_id"].iloc[0]) for idx in range(1, item_count + 1)]

    panel = panel.sort_values(["store", "week"]).reset_index(drop=True)

    panel["week_sin"] = np.sin(2 * np.pi * (panel["week"] % 52) / 52.0)
    panel["week_cos"] = np.cos(2 * np.pi * (panel["week"] % 52) / 52.0)
    panel["log_category_expenditure"] = np.log1p(panel["category_expenditure"].clip(lower=0.0))
    if "customer_count" in panel.columns:
        panel["log_customer_count"] = np.log1p(panel["customer_count"].fillna(0.0).clip(lower=0.0))
    else:
        panel["log_customer_count"] = 0.0
    if "category_expenditure_per_customer" in panel.columns:
        panel["log_exp_per_customer"] = np.log1p(
            panel["category_expenditure_per_customer"].fillna(0.0).clip(lower=0.0)
        )
    else:
        panel["log_exp_per_customer"] = 0.0

    lag_share_cols = []
    for share_col in share_cols:
        lag_col = f"lag1_{share_col}"
        panel[lag_col] = panel.groupby("store")[share_col].shift(1)
        lag_share_cols.append(lag_col)

    lag_price_cols = []
    for price_col in price_cols:
        lag_col = f"lag1_{price_col}"
        panel[lag_col] = panel.groupby("store")[price_col].shift(1)
        lag_price_cols.append(lag_col)

    store_dummies = pd.get_dummies(panel["store"].astype(str), prefix="store")
    panel = pd.concat([panel, store_dummies], axis=1)
    store_dummy_cols = list(store_dummies.columns)

    feature_cols = (
        price_cols
        + lag_share_cols
        + observed_cols
        + price_imputed_cols
        + [
            "log_category_expenditure",
            "log_customer_count",
            "log_exp_per_customer",
            "observed_item_count",
            "imputed_price_count",
            "week_sin",
            "week_cos",
        ]
        + store_dummy_cols
    )

    return PanelArrays(
        panel=panel,
        item_ids=item_ids,
        price_cols=price_cols,
        qty_cols=qty_cols,
        share_cols=share_cols,
        observed_cols=observed_cols,
        price_imputed_cols=price_imputed_cols,
        lag_share_cols=lag_share_cols,
        lag_price_cols=lag_price_cols,
        store_dummy_cols=store_dummy_cols,
        feature_cols=feature_cols,
    )


def normalize_share_predictions(pred_share: np.ndarray, fallback_share: np.ndarray) -> np.ndarray:
    pred_share = np.asarray(pred_share, dtype=np.float64)
    pred_share = np.clip(pred_share, 0.0, None)
    row_sum = pred_share.sum(axis=1, keepdims=True)
    normalized = np.divide(
        pred_share,
        row_sum,
        out=np.tile(fallback_share.reshape(1, -1), (pred_share.shape[0], 1)),
        where=row_sum > 1e-12,
    )
    return normalized


def shares_to_quantities(pred_share: np.ndarray, expenditure: np.ndarray, prices: np.ndarray) -> np.ndarray:
    sales_hat = pred_share * expenditure[:, None]
    safe_price = np.where(prices > 1e-8, prices, np.nan)
    qty_hat = np.divide(sales_hat, safe_price, out=np.zeros_like(sales_hat), where=np.isfinite(safe_price))
    qty_hat[~np.isfinite(qty_hat)] = 0.0
    return qty_hat


def compute_metrics(
    y_share_true: np.ndarray,
    y_share_pred: np.ndarray,
    y_qty_true: np.ndarray,
    y_qty_pred: np.ndarray,
    expenditure: np.ndarray,
    subset_masks: dict[str, np.ndarray] | None = None,
) -> dict:
    share_rmse = float(np.sqrt(mean_squared_error(y_share_true.reshape(-1), y_share_pred.reshape(-1))))
    share_mae = float(mean_absolute_error(y_share_true.reshape(-1), y_share_pred.reshape(-1)))
    qty_rmse = float(np.sqrt(mean_squared_error(y_qty_true.reshape(-1), y_qty_pred.reshape(-1))))
    qty_mae = float(mean_absolute_error(y_qty_true.reshape(-1), y_qty_pred.reshape(-1)))
    qty_wape = float(
        np.abs(y_qty_pred - y_qty_true).sum() / max(1e-8, np.abs(y_qty_true).sum())
    )
    revenue_abs_error = np.abs(y_share_pred - y_share_true) * expenditure[:, None]
    revenue_weighted_share_mae = float(revenue_abs_error.sum() / max(1e-8, expenditure.sum()))
    revenue_weighted_share_rmse = float(
        np.sqrt(((y_share_pred - y_share_true) ** 2 * expenditure[:, None]).sum() / max(1e-8, expenditure.sum()))
    )
    top1_true = np.argmax(y_share_true, axis=1)
    top1_pred = np.argmax(y_share_pred, axis=1)
    top1_accuracy = float(np.mean(top1_true == top1_pred))
    pred_order = np.argsort(-y_share_pred, axis=1)
    true_order = np.argsort(-y_share_true, axis=1)
    top1_in_pred_top3_accuracy = float(np.mean([top1_true[idx] in pred_order[idx, :3] for idx in range(len(top1_true))]))
    top1_in_pred_top5_accuracy = float(np.mean([top1_true[idx] in pred_order[idx, :5] for idx in range(len(top1_true))]))
    top3_overlap = float(
        np.mean(
            [
                len(set(true_order[idx, :3]).intersection(set(pred_order[idx, :3]))) / 3.0
                for idx in range(len(top1_true))
            ]
        )
    )
    top5_overlap = float(
        np.mean(
            [
                len(set(true_order[idx, :5]).intersection(set(pred_order[idx, :5]))) / 5.0
                for idx in range(len(top1_true))
            ]
        )
    )
    zero_expenditure_share = float(np.mean(expenditure <= 0))
    metrics = {
        "share_rmse": share_rmse,
        "share_mae": share_mae,
        "qty_rmse": qty_rmse,
        "qty_mae": qty_mae,
        "qty_wape": qty_wape,
        "revenue_weighted_share_mae": revenue_weighted_share_mae,
        "revenue_weighted_share_rmse": revenue_weighted_share_rmse,
        "top1_accuracy": top1_accuracy,
        "top1_in_pred_top3_accuracy": top1_in_pred_top3_accuracy,
        "top1_in_pred_top5_accuracy": top1_in_pred_top5_accuracy,
        "top3_overlap": top3_overlap,
        "top5_overlap": top5_overlap,
        "zero_expenditure_share": zero_expenditure_share,
    }

    if subset_masks:
        for subset_name, raw_mask in subset_masks.items():
            mask = np.asarray(raw_mask, dtype=bool)
            if mask.shape[0] != y_share_true.shape[0]:
                raise ValueError(f"Subset mask `{subset_name}` has wrong length.")
            metrics[f"{subset_name}_row_count"] = int(mask.sum())
            metrics[f"{subset_name}_row_share"] = float(mask.mean())
            if not mask.any():
                for metric_name in [
                    "share_rmse",
                    "qty_wape",
                    "revenue_weighted_share_mae",
                    "top1_accuracy",
                    "top1_in_pred_top3_accuracy",
                ]:
                    metrics[f"{subset_name}_{metric_name}"] = np.nan
                continue
            subset_metrics = compute_metrics(
                y_share_true=y_share_true[mask],
                y_share_pred=y_share_pred[mask],
                y_qty_true=y_qty_true[mask],
                y_qty_pred=y_qty_pred[mask],
                expenditure=expenditure[mask],
                subset_masks=None,
            )
            for metric_name in [
                "share_rmse",
                "qty_wape",
                "revenue_weighted_share_mae",
                "top1_accuracy",
                "top1_in_pred_top3_accuracy",
            ]:
                metrics[f"{subset_name}_{metric_name}"] = subset_metrics[metric_name]
    return metrics


def build_evaluation_masks(
    dataset_df: pd.DataFrame,
    price_cols: list[str],
    lag_price_cols: list[str],
    price_change_threshold: float = 0.05,
    promo_drop_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    prices = dataset_df[price_cols].to_numpy(dtype=np.float64)
    lag_prices = dataset_df[lag_price_cols].to_numpy(dtype=np.float64)
    valid = np.isfinite(prices) & np.isfinite(lag_prices) & (prices > 0) & (lag_prices > 0)
    price_ratio = np.ones_like(prices, dtype=np.float64)
    np.divide(prices, lag_prices, out=price_ratio, where=valid)
    log_ratio = np.where(valid, np.log(np.clip(price_ratio, 1e-12, None)), 0.0)
    any_valid = valid.any(axis=1)
    high_change = (np.max(np.abs(log_ratio), axis=1) >= np.log1p(price_change_threshold)) & any_valid
    promo_drop = (np.min(log_ratio, axis=1) <= np.log(max(1e-6, 1.0 - promo_drop_threshold))) & any_valid
    return {
        "high_price_change": high_change,
        "promo_price_drop": promo_drop,
    }


def mean_share_predictor(num_rows: int, mean_share: np.ndarray) -> np.ndarray:
    return np.tile(mean_share.reshape(1, -1), (num_rows, 1))


def store_mean_share_predictor(
    dataset_df: pd.DataFrame,
    share_cols: list[str],
    store_mean_df: pd.DataFrame,
    fallback_share: np.ndarray,
) -> np.ndarray:
    merged = dataset_df[["store"]].merge(store_mean_df, on="store", how="left")
    values = merged[share_cols].to_numpy(dtype=np.float64)
    missing = ~np.isfinite(values).all(axis=1)
    if missing.any():
        values[missing] = fallback_share
    return normalize_share_predictions(values, fallback_share)


def fit_ridge_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> tuple[float, Pipeline]:
    best_alpha = None
    best_score = None
    for alpha in RIDGE_ALPHA_GRID:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=alpha, random_state=1234)),
            ]
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = float(np.sqrt(mean_squared_error(y_val.reshape(-1), pred.reshape(-1))))
        if best_score is None or score < best_score:
            best_score = score
            best_alpha = alpha

    final_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=best_alpha, random_state=1234)),
        ]
    )
    return best_alpha, final_model


def fit_mlp_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> tuple[dict, Pipeline]:
    best_config = None
    best_score = None
    for config in MLP_CONFIG_GRID:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=config["hidden_layer_sizes"],
                        alpha=config["alpha"],
                        random_state=1234,
                        max_iter=250,
                        early_stopping=True,
                        validation_fraction=0.1,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = float(np.sqrt(mean_squared_error(y_val.reshape(-1), pred.reshape(-1))))
        if best_score is None or score < best_score:
            best_score = score
            best_config = config

    final_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "reg",
                MLPRegressor(
                    hidden_layer_sizes=best_config["hidden_layer_sizes"],
                    alpha=best_config["alpha"],
                    random_state=1234,
                    max_iter=250,
                    early_stopping=True,
                    validation_fraction=0.1,
                ),
            ),
        ]
    )
    return best_config, final_model


def evaluate_split(
    arrays: PanelArrays,
    split: dict,
    skip_mlp: bool = False,
    test_lag_mode: str = "recursive",
) -> tuple[list[dict], list[pd.DataFrame]]:
    panel = arrays.panel.copy()
    share_cols = arrays.share_cols
    qty_cols = arrays.qty_cols
    price_cols = arrays.price_cols
    feature_cols = arrays.feature_cols

    train_mask = panel["week"].isin(split["train_weeks"])
    split_fallback = panel.loc[train_mask, share_cols].mean()
    for lag_col, share_col in zip(arrays.lag_share_cols, share_cols):
        panel[lag_col] = panel.groupby("store", sort=False)[share_col].shift(1).fillna(
            float(split_fallback[share_col])
        )

    train_df = panel.loc[train_mask].copy()
    val_df = panel.loc[panel["week"].isin(split["val_weeks"])].copy()
    test_df = panel.loc[panel["week"].isin(split["test_weeks"])].copy()

    fallback_share_train = train_df[share_cols].mean().to_numpy(dtype=np.float64)
    fallback_share_train_val = pd.concat([train_df, val_df], axis=0)[share_cols].mean().to_numpy(dtype=np.float64)

    result_rows = []
    prediction_frames = []

    def append_result(model_name: str, dataset_name: str, y_share_pred: np.ndarray, dataset_df: pd.DataFrame, selection_info: str = ""):
        y_share_true = dataset_df[share_cols].to_numpy(dtype=np.float64)
        y_qty_true = dataset_df[qty_cols].to_numpy(dtype=np.float64)
        prices = dataset_df[price_cols].to_numpy(dtype=np.float64)
        expenditure = dataset_df["category_expenditure"].to_numpy(dtype=np.float64)
        y_qty_pred = shares_to_quantities(y_share_pred, expenditure, prices)
        metrics = compute_metrics(
            y_share_true=y_share_true,
            y_share_pred=y_share_pred,
            y_qty_true=y_qty_true,
            y_qty_pred=y_qty_pred,
            expenditure=expenditure,
            subset_masks=build_evaluation_masks(dataset_df, price_cols, arrays.lag_price_cols),
        )
        result_rows.append(
            {
                "window_idx": split["window_idx"],
                "model": model_name,
                "dataset": dataset_name,
                "selection_info": selection_info,
                "test_lag_mode": test_lag_mode if dataset_name == "test" else "observed",
                "rows": int(len(dataset_df)),
                **metrics,
            }
        )

        pred_frame = dataset_df[["store", "week", "category_expenditure"]].copy()
        pred_frame["window_idx"] = split["window_idx"]
        pred_frame["model"] = model_name
        pred_frame["dataset"] = dataset_name
        pred_frame["actual_top1_item"] = np.argmax(y_share_true, axis=1)
        pred_frame["pred_top1_item"] = np.argmax(y_share_pred, axis=1)
        for idx, share_col in enumerate(share_cols, start=1):
            pred_frame[f"actual_{share_col}"] = y_share_true[:, idx - 1]
            pred_frame[f"pred_{share_col}"] = y_share_pred[:, idx - 1]
        prediction_frames.append(pred_frame)

    # Mean-share baseline.
    append_result(
        model_name="mean_share",
        dataset_name="val",
        y_share_pred=mean_share_predictor(len(val_df), fallback_share_train),
        dataset_df=val_df,
    )
    append_result(
        model_name="mean_share",
        dataset_name="test",
        y_share_pred=mean_share_predictor(len(test_df), fallback_share_train_val),
        dataset_df=test_df,
    )

    store_mean_train = train_df.groupby("store", as_index=False)[share_cols].mean()
    store_mean_train_val = pd.concat([train_df, val_df], axis=0).groupby("store", as_index=False)[share_cols].mean()
    append_result(
        model_name="store_mean_share",
        dataset_name="val",
        y_share_pred=store_mean_share_predictor(val_df, share_cols, store_mean_train, fallback_share_train),
        dataset_df=val_df,
    )
    append_result(
        model_name="store_mean_share",
        dataset_name="test",
        y_share_pred=store_mean_share_predictor(test_df, share_cols, store_mean_train_val, fallback_share_train_val),
        dataset_df=test_df,
    )

    # Lag-share baseline.
    lag_val = normalize_share_predictions(val_df[arrays.lag_share_cols].to_numpy(dtype=np.float64), fallback_share_train)
    lag_test = recursive_delta_predictions(
        test_df,
        arrays,
        fallback_share_train_val,
        delta_model=None,
        lag_mode=test_lag_mode,
    )
    append_result("lag1_share", "val", lag_val, val_df)
    append_result("lag1_share", "test", lag_test, test_df)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df[share_cols].to_numpy(dtype=np.float64)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
    y_val = val_df[share_cols].to_numpy(dtype=np.float64)
    train_lag = train_df[arrays.lag_share_cols].to_numpy(dtype=np.float64)
    val_lag = val_df[arrays.lag_share_cols].to_numpy(dtype=np.float64)
    train_delta = y_train - train_lag
    val_delta = y_val - val_lag

    train_val_df = pd.concat([train_df, val_df], axis=0)
    X_train_val = train_val_df[feature_cols].to_numpy(dtype=np.float64)
    y_train_val = train_val_df[share_cols].to_numpy(dtype=np.float64)
    train_val_lag = train_val_df[arrays.lag_share_cols].to_numpy(dtype=np.float64)
    train_val_delta = y_train_val - train_val_lag
    ridge_alpha, ridge_model = fit_ridge_model(X_train, train_delta, X_val, val_delta)
    ridge_model.fit(X_train_val, train_val_delta)
    ridge_test_pred = recursive_delta_predictions(
        test_df,
        arrays,
        fallback_share_train_val,
        delta_model=ridge_model,
        lag_mode=test_lag_mode,
    )
    append_result("ridge_delta_share", "test", ridge_test_pred, test_df, selection_info=f"alpha={ridge_alpha}")

    if not skip_mlp:
        mlp_config, mlp_model = fit_mlp_model(X_train, train_delta, X_val, val_delta)
        mlp_model.fit(X_train_val, train_val_delta)
        mlp_test_pred = recursive_delta_predictions(
            test_df,
            arrays,
            fallback_share_train_val,
            delta_model=mlp_model,
            lag_mode=test_lag_mode,
        )
        append_result(
            "mlp_delta_share",
            "test",
            mlp_test_pred,
            test_df,
            selection_info=f"hidden={mlp_config['hidden_layer_sizes']},alpha={mlp_config['alpha']}",
        )

    return result_rows, prediction_frames


def recursive_delta_predictions(
    test_df: pd.DataFrame,
    arrays: PanelArrays,
    fallback_share: np.ndarray,
    delta_model=None,
    lag_mode: str = "recursive",
) -> np.ndarray:
    work = test_df.copy().reset_index(drop=True)
    work["_row_order"] = np.arange(len(work))
    work = work.sort_values(["week", "store"]).copy()
    output = np.zeros((len(work), len(arrays.share_cols)), dtype=np.float64)
    previous_predictions: dict[object, np.ndarray] = {}

    for week in sorted(work["week"].unique()):
        week_df = work.loc[work["week"] == week].copy()
        if lag_mode == "recursive" and previous_predictions:
            for idx, lag_col in enumerate(arrays.lag_share_cols):
                recursive_values = week_df["store"].map(
                    lambda store: previous_predictions[store][idx]
                    if store in previous_predictions
                    else np.nan
                )
                week_df[lag_col] = recursive_values.fillna(week_df[lag_col])

        lag = week_df[arrays.lag_share_cols].to_numpy(dtype=np.float64)
        if delta_model is None:
            prediction = normalize_share_predictions(lag, fallback_share)
        else:
            features = week_df[arrays.feature_cols].to_numpy(dtype=np.float64)
            prediction = normalize_share_predictions(
                lag + delta_model.predict(features),
                fallback_share,
            )
        output[week_df["_row_order"].to_numpy(dtype=int)] = prediction
        if lag_mode == "recursive":
            for store, values in zip(week_df["store"].to_numpy(), prediction):
                previous_predictions[store] = values
    return output


def build_markdown(summary_df: pd.DataFrame, test_df: pd.DataFrame, args, output_dir: Path) -> str:
    test_df = test_df.sort_values("model").reset_index(drop=True)
    best_share = test_df.loc[test_df["share_rmse"].idxmin(), "model"]
    best_qty = test_df.loc[test_df["qty_wape"].idxmin(), "model"]
    best_top1 = test_df.loc[test_df["top1_accuracy"].idxmax(), "model"]

    lines = [
        "# Dominick's 真实数据 baseline 实验报告",
        "",
        f"- 运行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 面板数据：`{args.panel_path}`",
        f"- rolling splits：`{args.splits_path}`",
        f"- 输出目录：`{output_dir}`",
        f"- 配置：`skip_mlp={args.skip_mlp}, test_lag_mode={args.test_lag_mode}`",
        "",
        "## 实验目的",
        "",
        "- 在真实 scanner data 上建立一组可复现 baseline，形成 CESFormer 的预测对照。",
        "- 主任务是预测商品支出份额 share，再结合真实支出和价格恢复 quantity。",
        "",
        "## Test 集平均结果",
        "",
        "| 模型 | share_rmse | share_mae | qty_rmse | qty_wape | rev_share_mae | top1_acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, row in test_df.iterrows():
        lines.append(
            "| "
            f"{row['model']} | "
            f"{row['share_rmse']:.4f} | "
            f"{row['share_mae']:.4f} | "
            f"{row['qty_rmse']:.4f} | "
            f"{row['qty_wape']:.4f} | "
            f"{row['revenue_weighted_share_mae']:.4f} | "
            f"{row['top1_accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 结果解读",
            "",
            f"- `share_rmse` 最低的是 `{best_share}`，说明它在商品份额分布上的平均拟合最好。",
            f"- `qty_wape` 最低的是 `{best_qty}`，说明它在数量恢复上的相对误差最小。",
            f"- `top1_accuracy` 最高的是 `{best_top1}`，说明它最容易抓住当周份额最大的商品。",
            "- 这组结果是 CESFormer 的现实预测对照基线，不是最终研究结论。",
            "",
            "## 文件",
            "",
            f"- 明细结果：`{(output_dir / 'window_level_results.csv').name}`",
            f"- 模型平均结果：`{(output_dir / 'model_summary.csv').name}`",
            f"- 测试集预测：`{(output_dir / 'test_predictions.csv').name}`",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    arrays = build_panel_arrays(args.panel_path)
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    if args.max_windows > 0:
        splits = splits[: args.max_windows]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_root)
        if args.output_root
        else REAL_EXPERIMENT_OUTPUTS_DIR / f"dominicks_cereal_baselines_{run_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    prediction_frames = []
    for split in splits:
        split_results, split_predictions = evaluate_split(
            arrays,
            split,
            skip_mlp=args.skip_mlp,
            test_lag_mode=args.test_lag_mode,
        )
        result_rows.extend(split_results)
        prediction_frames.extend(split_predictions)
        partial_result_df = pd.DataFrame(result_rows)
        partial_result_df.to_csv(output_dir / "window_level_results_partial.csv", index=False)
        if prediction_frames:
            pd.concat(prediction_frames, ignore_index=True).to_csv(
                output_dir / "test_predictions_partial.csv",
                index=False,
            )
        print(
            f"[Window {split['window_idx']:02d}] "
            f"train={len(split['train_weeks'])}w val={len(split['val_weeks'])}w test={len(split['test_weeks'])}w "
            f"results={len(split_results)}"
        )

    result_df = pd.DataFrame(result_rows)
    prediction_df = pd.concat(prediction_frames, ignore_index=True)

    summary_df = (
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
    test_summary_df = summary_df.loc[summary_df["dataset"] == "test"].copy()

    result_df.to_csv(output_dir / "window_level_results.csv", index=False)
    summary_df.to_csv(output_dir / "model_summary.csv", index=False)
    prediction_df.loc[prediction_df["dataset"] == "test"].to_csv(output_dir / "test_predictions.csv", index=False)

    report_text = build_markdown(summary_df, test_summary_df, args, output_dir)
    (output_dir / "report.md").write_text(report_text, encoding="utf-8")

    print(f"[Saved] {output_dir}")
    print(test_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
