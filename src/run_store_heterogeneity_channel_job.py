"""Recover base-period CES weights and compute descriptive channel cells.

The locked store-heterogeneity run did not save checkpoints or base-period
alpha vectors.  This diagnostic replays one category/seed with the exact locked
training configuration, validates its own/own index against the saved result,
and writes per-store common-sample channel cells.  It never replaces the locked
main-analysis files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coli_cesformer import ces_unit_cost
from run_store_heterogeneity_job import _model_args, train_one_window
from training_runtime import add_runtime_args, configure_torch_runtime
from train_cesformer import (
    apply_causal_context,
    build_dataset_tensors,
    build_real_model_arrays,
    get_device,
    parse_sigma_grid,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True)
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--income-groups", required=True)
    parser.add_argument("--locked-job-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser = add_runtime_args(parser)
    return parser.parse_args()


def _unit_cost_ratio(p0: np.ndarray, pt: np.ndarray, alpha: np.ndarray, sigma: float) -> float:
    base = float(ces_unit_cost(p0[None, :], alpha, sigma)[0])
    current = float(ces_unit_cost(pt[None, :], alpha, sigma)[0])
    return current / base


def _laspeyres_ratio(p0: np.ndarray, pt: np.ndarray, basket: np.ndarray) -> float:
    denominator = float(np.sum(p0 * basket))
    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return float(np.sum(pt * basket) / denominator)


def _geometric_mean(values: np.ndarray) -> np.ndarray:
    return np.exp(np.mean(np.log(np.clip(values, 1e-8, None)), axis=0))


def _json_vector(values: np.ndarray) -> str:
    return json.dumps(np.asarray(values, dtype=float).round(10).tolist(), separators=(",", ":"))


def main() -> None:
    raw_args = parse_args()
    args = _model_args(raw_args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    configure_torch_runtime(args, device)
    set_seed(args.seed)

    arrays = build_real_model_arrays(
        args.panel_path,
        history_features=False,
        include_lag_context=True,
        include_store_context=True,
    )
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    income = pd.read_csv(args.income_groups)[["store", "income_value", "income_group"]]
    income["store"] = income["store"].astype(int)
    locked_dir = Path(args.locked_job_dir)
    locked_indices = pd.read_csv(locked_dir / "store_level_indices_test.csv")
    locked_selection = pd.read_csv(locked_dir / "window_selection.csv").set_index("window_idx")
    sigma_grid = parse_sigma_grid(args.sigma_grid)

    channel_frames: list[pd.DataFrame] = []
    base_alpha_rows: list[dict] = []
    validation_rows: list[dict] = []

    for split in splits:
        window_idx = int(split["window_idx"])
        context_panel = apply_causal_context(arrays, split)
        model, sigma, val_rmse, best_epoch, _ = train_one_window(
            arrays, context_panel, split, sigma_grid, args, device
        )
        locked = locked_selection.loc[window_idx]
        if not np.isclose(float(sigma), float(locked["sigma"])):
            raise RuntimeError(
                f"Sigma mismatch for {args.category} seed={args.seed} window={window_idx}: "
                f"replay={sigma}, locked={locked['sigma']}"
            )

        base_week = int(max(split["train_weeks"]))
        base_df = context_panel.loc[context_panel["week"] == base_week].copy()
        base_tensors = build_dataset_tensors(arrays, base_df, device)
        X, _, base_qty_t, _, _, _, lag_prior, store_prior = base_tensors
        model.eval()
        with torch.no_grad():
            base_diag = model.forward_diagnostics(X, store_prior, lag_prior)
        base_alpha = base_diag["final_alpha"].cpu().numpy().astype(np.float64)
        base_qty = base_qty_t.cpu().numpy().astype(np.float64)
        base_price = base_df[arrays.price_cols].to_numpy(dtype=np.float64)
        base_store = base_df["store"].astype(int).to_numpy()
        base_lookup = {
            int(store): (alpha, p0, q0)
            for store, alpha, p0, q0 in zip(base_store, base_alpha, base_price, base_qty)
        }
        for store, alpha, p0, q0 in zip(base_store, base_alpha, base_price, base_qty):
            base_alpha_rows.append(
                {
                    "category": args.category,
                    "seed": args.seed,
                    "window_idx": window_idx,
                    "base_week": base_week,
                    "store": int(store),
                    "sigma": float(sigma),
                    "base_alpha": _json_vector(alpha),
                    "base_price": _json_vector(p0),
                    "base_quantity": _json_vector(q0),
                }
            )

        test_df = context_panel.loc[context_panel["week"].isin(split["test_weeks"])].copy()
        keep_columns = ["store", "week"] + arrays.price_cols
        test_prices = test_df[keep_columns].copy()
        test_prices["store"] = test_prices["store"].astype(int)
        saved = locked_indices[
            (locked_indices["window_idx"] == window_idx)
            & (locked_indices["seed"] == args.seed)
        ].copy()
        saved = saved.merge(income, on="store", how="left", suffixes=("", "_audit"))
        if "income_group_audit" in saved:
            saved["income_group"] = saved["income_group_audit"].fillna(saved["income_group"])
        saved = saved[
            saved["income_group"].isin(["low", "high"])
            & np.isfinite(saved["cesformer_coli"])
            & np.isfinite(saved["laspeyres"])
        ].copy()
        saved = saved.merge(test_prices, on=["store", "week"], how="inner", validate="one_to_one")

        for week, week_frame in saved.groupby("week", sort=True):
            records = []
            for row in week_frame.itertuples(index=False):
                store = int(row.store)
                if store not in base_lookup:
                    continue
                alpha, p0, q0 = base_lookup[store]
                pt = np.asarray([getattr(row, col) for col in arrays.price_cols], dtype=np.float64)
                if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(pt))):
                    continue
                qsum = float(np.sum(q0))
                if qsum <= 0:
                    continue
                records.append(
                    {
                        "store": store,
                        "income_group": row.income_group,
                        "alpha": alpha,
                        "p0": p0,
                        "pt": pt,
                        "q0": q0,
                        "qnorm": q0 / qsum,
                        "locked_cesformer_coli": float(row.cesformer_coli),
                        "locked_laspeyres": float(row.laspeyres),
                        "locked_signed_correction": float(row.signed_correction),
                    }
                )
            if not records:
                continue

            common_alpha = np.mean(np.stack([item["alpha"] for item in records]), axis=0)
            common_alpha = common_alpha / common_alpha.sum()
            common_basket = np.mean(np.stack([item["qnorm"] for item in records]), axis=0)
            common_basket = common_basket / common_basket.sum()
            common_p0 = _geometric_mean(np.stack([item["p0"] for item in records]))
            common_pt = _geometric_mean(np.stack([item["pt"] for item in records]))

            output_rows = []
            for item in records:
                own_ces = _unit_cost_ratio(item["p0"], item["pt"], item["alpha"], sigma)
                own_las = _laspeyres_ratio(item["p0"], item["pt"], item["q0"])
                common_weight_own_price_ces = _unit_cost_ratio(
                    item["p0"], item["pt"], common_alpha, sigma
                )
                common_weight_own_price_las = _laspeyres_ratio(
                    item["p0"], item["pt"], common_basket
                )
                own_weight_common_price_ces = _unit_cost_ratio(
                    common_p0, common_pt, item["alpha"], sigma
                )
                own_weight_common_price_las = _laspeyres_ratio(
                    common_p0, common_pt, item["q0"]
                )
                common_common_ces = _unit_cost_ratio(
                    common_p0, common_pt, common_alpha, sigma
                )
                common_common_las = _laspeyres_ratio(
                    common_p0, common_pt, common_basket
                )
                relative_price = np.log(np.clip(item["pt"] / item["p0"], 1e-8, None))
                output_rows.append(
                    {
                        "category": args.category,
                        "seed": args.seed,
                        "window_idx": window_idx,
                        "week": int(week),
                        "base_week": base_week,
                        "store": item["store"],
                        "income_group": item["income_group"],
                        "sigma": float(sigma),
                        "own_alpha_own_price": own_ces - own_las,
                        "common_alpha_own_price": (
                            common_weight_own_price_ces - common_weight_own_price_las
                        ),
                        "own_alpha_common_price": (
                            own_weight_common_price_ces - own_weight_common_price_las
                        ),
                        "common_alpha_common_price": common_common_ces - common_common_las,
                        "relative_price_dispersion": float(np.std(relative_price)),
                        "locked_signed_correction": item["locked_signed_correction"],
                        "replay_cesformer_coli": own_ces,
                        "replay_laspeyres": own_las,
                        "locked_cesformer_coli": item["locked_cesformer_coli"],
                        "locked_laspeyres": item["locked_laspeyres"],
                    }
                )
            frame = pd.DataFrame(output_rows)
            channel_frames.append(frame)
            validation_rows.append(
                {
                    "category": args.category,
                    "seed": args.seed,
                    "window_idx": window_idx,
                    "week": int(week),
                    "sigma": float(sigma),
                    "locked_sigma": float(locked["sigma"]),
                    "val_share_rmse_replay": float(val_rmse),
                    "val_share_rmse_locked": float(locked["val_share_rmse"]),
                    "best_epoch_replay": int(best_epoch),
                    "best_epoch_locked": int(locked["best_epoch"]),
                    "max_abs_own_correction_error": float(
                        np.max(np.abs(frame["own_alpha_own_price"] - frame["locked_signed_correction"]))
                    ),
                    "mean_abs_own_correction_error": float(
                        np.mean(np.abs(frame["own_alpha_own_price"] - frame["locked_signed_correction"]))
                    ),
                    "rows": int(len(frame)),
                }
            )
        print(
            f"[{args.category} seed={args.seed} window={window_idx}] "
            f"sigma={sigma:.2f} replay complete",
            flush=True,
        )

    channel = pd.concat(channel_frames, ignore_index=True)
    channel.to_parquet(output_dir / "channel_store_rows.parquet", index=False)
    pd.DataFrame(base_alpha_rows).to_parquet(output_dir / "base_alpha_rows.parquet", index=False)
    validation = pd.DataFrame(validation_rows)
    validation.to_csv(output_dir / "replay_validation.csv", index=False)
    summary = {
        "category": args.category,
        "seed": args.seed,
        "windows": len(splits),
        "channel_rows": int(len(channel)),
        "max_abs_own_correction_error": float(validation["max_abs_own_correction_error"].max()),
        "mean_abs_own_correction_error": float(
            np.average(validation["mean_abs_own_correction_error"], weights=validation["rows"])
        ),
        "sigma_matches_all_windows": bool(
            np.allclose(validation["sigma"], validation["locked_sigma"])
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
