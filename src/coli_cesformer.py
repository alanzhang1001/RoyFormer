"""Leakage-safe CESFormer cost-of-living index experiment.

We train the CESFormer indirect-utility model from
``train_cesformer.py`` per rolling window with share supervision,
then read a behavior-adjusted COLI off the fitted model.

Method. The item-token Transformer maps context to CES preference weights ``alpha``; the
window's ``sigma`` is selected on validation share error. Given CES preferences
``(alpha, sigma)``, the expenditure function has the closed form
``e(p, u) = u * P_CES(p; alpha, sigma)`` with unit cost
``P_CES(p) = (sum_i alpha_i p_i^{1-sigma})^{1/(1-sigma)}``. The Konus index holding
base-period utility fixed is therefore the ratio of unit costs,

    COLI(t) = P_CES(p^t; alpha, sigma) / P_CES(p^0; alpha, sigma),

which reflects substitution (unlike a fixed basket) and in which the reference
utility cancels. Preferences are a consumer primitive, so we fix ``alpha`` at its
base-period value per store and evaluate the ratio over weeks, then average across
stores to a category-level series. The base period is the last training week of
each window.

Outputs a tidy CSV with the behavior-adjusted index and conventional indices per
test week, plus a per-window summary of gaps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from _paths import REAL_DIR, REAL_EXPERIMENT_OUTPUTS_DIR
from training_runtime import add_runtime_args, configure_torch_runtime, dataloader_kwargs
from train_cesformer import (
    add_neural_ces_architecture_args,
    apply_causal_context,
    build_real_model_arrays,
    build_dataset_tensors,
    build_optimizer_and_scheduler,
    create_model,
    indirect_utility_and_roy,
    evaluate_dataset,
    parse_sigma_grid,
    set_seed,
    get_device,
)
from index_formulas import all_conventional_indices


def ces_unit_cost(price: np.ndarray, alpha: np.ndarray, sigma: float, eps: float = 1e-8) -> np.ndarray:
    """CES unit-cost P_CES(p; alpha, sigma) for rows of prices; alpha is a single
    weight vector (summing to 1). Returns one value per row."""
    safe_p = np.clip(price, eps, None)
    agg = np.sum(alpha[None, :] * np.power(safe_p, 1.0 - sigma), axis=1)
    return np.power(np.clip(agg, eps, None), 1.0 / (1.0 - sigma))


def model_alpha(model, arrays, df, device) -> np.ndarray:
    """Evaluate the model's CES weights alpha for each row of df."""
    tensors = build_dataset_tensors(arrays, df, device)
    X, _, _, price, expenditure, customer, lag_prior, store_mean_prior = tensors
    with torch.no_grad():
        alpha = model(X, store_mean_prior, lag_prior).cpu().numpy()
    return alpha


def parse_args():
    parser = argparse.ArgumentParser(description="Behavior-adjusted COLI on real scanner data (CESFormer).")
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--history-features", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--base-mode", choices=["rolling", "fixed"], default="rolling")
    parser.add_argument("--fixed-base-week", type=int, default=0,
                        help="For --base-mode fixed, override the default first-window train-end base week.")
    parser.add_argument("--device", default="")
    add_neural_ces_architecture_args(parser, default_backbone="transformer")
    parser = add_runtime_args(parser)
    return parser.parse_args()


def train_one_window(arrays, split, sigma_grid, args, device):
    arrays.panel = apply_causal_context(arrays, split)
    train_df = arrays.panel.loc[arrays.panel["week"].isin(split["train_weeks"])].copy()
    val_df = arrays.panel.loc[arrays.panel["week"].isin(split["val_weeks"])].copy()
    train_tensors = build_dataset_tensors(arrays, train_df, device)
    val_tensors = build_dataset_tensors(arrays, val_df, device)
    train_loader = DataLoader(
        TensorDataset(*train_tensors),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    best = {"val": None, "sigma": None, "state": None, "model": None}
    for sigma in sigma_grid:
        model = create_model(train_df[arrays.feature_cols].to_numpy(dtype=np.float32), len(arrays.share_cols), args, device)
        optimizer, scheduler = build_optimizer_and_scheduler(model, args, len(train_loader))
        local_best_val, local_best_state = None, None
        epochs_without_improvement = 0
        for epoch in range(args.epochs):
            model.train()
            for batch in train_loader:
                bx, bshare, _, bprice, bexp, bcust, blag, bstore = batch
                optimizer.zero_grad()
                out = indirect_utility_and_roy(model, bx, bprice, bexp, bcust, blag, bstore, sigma)
                loss = torch.mean((out["share_hat"] - bshare) ** 2)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            val_metrics, _ = evaluate_dataset(model, val_tensors, sigma, args.batch_size)
            if local_best_val is None or val_metrics["share_rmse"] < local_best_val:
                local_best_val = val_metrics["share_rmse"]
                local_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if args.patience > 0 and epoch + 1 >= args.min_epochs and epochs_without_improvement >= args.patience:
                break
        if best["val"] is None or local_best_val < best["val"]:
            best.update(val=local_best_val, sigma=sigma, state=local_best_state, model=model)
    best["model"].load_state_dict(best["state"])
    return best["model"], best["sigma"], best["val"]


def behavior_adjusted_index_for_window(model, arrays, split, sigma, device):
    """Compute the behavior-adjusted COLI over test weeks for one window.

    Base period = last training week. alpha is fixed per store at its base-period
    value; the index is the store-average CES unit-cost ratio vs. the base week.
    """
    price_cols = arrays.price_cols
    base_week = max(split["train_weeks"])
    eval_weeks = sorted(set(split["val_weeks"]) | set(split["test_weeks"]))
    panel = arrays.panel

    base_df = panel.loc[panel["week"] == base_week].copy()
    base_alpha = model_alpha(model, arrays, base_df, device)  # [n_base_stores, n_items]
    base_alpha_by_store = dict(zip(base_df["store"].to_numpy(), base_alpha))
    base_price_by_store = dict(zip(base_df["store"].to_numpy(), base_df[price_cols].to_numpy(dtype=np.float64)))

    rows = []
    for wk in [base_week] + eval_weeks:
        wdf = panel.loc[panel["week"] == wk]
        ratios = []
        for _, r in wdf.iterrows():
            store = r["store"]
            if store not in base_alpha_by_store:
                continue
            alpha = base_alpha_by_store[store]
            p_t = r[price_cols].to_numpy(dtype=np.float64)
            p_0 = base_price_by_store[store]
            uc_t = ces_unit_cost(p_t[None, :], alpha, sigma)[0]
            uc_0 = ces_unit_cost(p_0[None, :], alpha, sigma)[0]
            if uc_0 > 0:
                ratios.append(uc_t / uc_0)
        if ratios:
            rows.append({"window_idx": split["window_idx"], "week": int(wk),
                         "base_week": int(base_week), "behavior_adjusted": float(np.mean(ratios)),
                         "n_stores": len(ratios), "is_test": wk in set(split["test_weeks"])})
    return pd.DataFrame(rows)


def behavior_adjusted_fixed_base(model, arrays, base_week, sigma, device, all_weeks):
    """Fixed-base full-timeline COLI. Preferences (alpha per store) are fixed at
    base_week from the given model; the index is the store-average CES unit-cost
    ratio for every week vs. the base. Prices are observed for all weeks, so no
    leakage arises from evaluating later weeks with fixed preferences."""
    price_cols = arrays.price_cols
    panel = arrays.panel
    base_df = panel.loc[panel["week"] == base_week].copy()
    base_alpha = model_alpha(model, arrays, base_df, device)
    base_alpha_by_store = dict(zip(base_df["store"].to_numpy(), base_alpha))
    base_price_by_store = dict(zip(base_df["store"].to_numpy(), base_df[price_cols].to_numpy(dtype=np.float64)))

    rows = []
    for wk in all_weeks:
        wdf = panel.loc[panel["week"] == wk]
        ratios = []
        for _, r in wdf.iterrows():
            store = r["store"]
            if store not in base_alpha_by_store:
                continue
            alpha = base_alpha_by_store[store]
            p_t = r[price_cols].to_numpy(dtype=np.float64)
            p_0 = base_price_by_store[store]
            uc_t = ces_unit_cost(p_t[None, :], alpha, sigma)[0]
            uc_0 = ces_unit_cost(p_0[None, :], alpha, sigma)[0]
            if uc_0 > 0:
                ratios.append(uc_t / uc_0)
        if ratios:
            rows.append({"week": int(wk), "base_week": int(base_week),
                         "behavior_adjusted": float(np.mean(ratios)), "n_stores": len(ratios)})
    return pd.DataFrame(rows)


def run_fixed_base(args, arrays, splits, sigma_grid, device, output_dir):
    """Train on the first window, fix base at its last training week, and build a
    single COLI series over the full timeline; compare to conventional indices."""
    split0 = splits[0]
    model, sigma, val_rmse = train_one_window(arrays, split0, sigma_grid, args, device)
    base_week = int(args.fixed_base_week) if int(args.fixed_base_week) > 0 else max(split0["train_weeks"])
    if base_week not in set(arrays.panel["week"].unique()):
        raise ValueError(f"fixed base week {base_week} is not present in the panel.")
    all_weeks = sorted(arrays.panel["week"].unique())
    all_weeks = [w for w in all_weeks if w >= base_week]

    series = behavior_adjusted_fixed_base(model, arrays, base_week, sigma, device, all_weeks)
    conv = _conventional_rebased(arrays.panel, base_week, series["week"].tolist())
    merged = series.merge(conv, on="week", how="left")
    merged["sigma"] = sigma
    merged["val_share_rmse"] = val_rmse

    # Gap driver: relative price movement per week (std of item log-price change vs base).
    merged = _attach_price_dispersion(arrays, base_week, merged)

    merged.to_csv(output_dir / "coli_fixed_base_series.csv", index=False)
    gap_L = (merged["behavior_adjusted"] - merged["laspeyres"])
    summary = {
        "model": "cesformer" if args.backbone == "transformer" else "mlp_ces",
        "backbone": args.backbone,
        "base_week": int(base_week), "sigma": sigma, "val_share_rmse": val_rmse,
        "n_weeks": int(len(merged)),
        "mean_gap_vs_laspeyres": float(gap_L.mean()),
        "mean_abs_gap_vs_laspeyres": float(gap_L.abs().mean()),
        "mean_gap_vs_tornqvist": float((merged["behavior_adjusted"] - merged["tornqvist"]).mean()),
        "frac_below_laspeyres": float((merged["behavior_adjusted"] < merged["laspeyres"]).mean()),
        "corr_absgap_dispersion": float(gap_L.abs().corr(merged["price_dispersion"])),
    }
    (output_dir / "coli_fixed_base_summary.json").write_text(json.dumps(summary, indent=2))
    print("[fixed-base]", json.dumps(summary, indent=2), flush=True)
    return merged, summary


def _attach_price_dispersion(arrays, base_week, merged):
    """Per week: std across items of log(price_t / price_base), store-averaged."""
    price_cols = arrays.price_cols
    panel = arrays.panel
    base_df = panel.loc[panel["week"] == base_week]
    base_price_by_store = dict(zip(base_df["store"].to_numpy(), base_df[price_cols].to_numpy(dtype=np.float64)))
    disp = []
    for wk in merged["week"]:
        wdf = panel.loc[panel["week"] == wk]
        vals = []
        for _, r in wdf.iterrows():
            store = r["store"]
            if store not in base_price_by_store:
                continue
            p_t = np.clip(r[price_cols].to_numpy(dtype=np.float64), 1e-8, None)
            p_0 = np.clip(base_price_by_store[store], 1e-8, None)
            vals.append(np.std(np.log(p_t / p_0)))
        disp.append(np.mean(vals) if vals else np.nan)
    merged = merged.copy()
    merged["price_dispersion"] = disp
    return merged


def main():
    args = parse_args()
    sigma_grid = parse_sigma_grid(args.sigma_grid)
    set_seed(args.seed)
    device = get_device(args.device)
    configure_torch_runtime(args, device)

    arrays = build_real_model_arrays(args.panel_path, history_features=args.history_features)
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    if args.max_windows > 0:
        splits = splits[: args.max_windows]

    output_dir = Path(args.output_root) if args.output_root else REAL_EXPERIMENT_OUTPUTS_DIR / "coli_real_smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.base_mode == "fixed":
        run_fixed_base(args, arrays, splits, sigma_grid, device, output_dir)
        return

    all_series = []
    window_summaries = []
    for split in splits:
        model, sigma, val_rmse = train_one_window(arrays, split, sigma_grid, args, device)
        series = behavior_adjusted_index_for_window(model, arrays, split, sigma, device)
        if series.empty:
            continue
        # Rebase conventional indices to this window's base week for comparability.
        base_week = int(series["base_week"].iloc[0])
        weeks_needed = series["week"].tolist()
        conv_win = _conventional_rebased(arrays.panel, base_week, weeks_needed)
        merged = series.merge(conv_win, on="week", how="left")
        merged["sigma"] = sigma
        merged["val_share_rmse"] = val_rmse
        all_series.append(merged)

        test_rows = merged[merged["is_test"]]
        window_summaries.append({
            "model": "cesformer" if args.backbone == "transformer" else "mlp_ces", "backbone": args.backbone,
            "window_idx": split["window_idx"], "base_week": base_week, "sigma": sigma,
            "val_share_rmse": val_rmse,
            "gap_vs_laspeyres": float((test_rows["behavior_adjusted"] - test_rows["laspeyres"]).mean()),
            "gap_vs_paasche": float((test_rows["behavior_adjusted"] - test_rows["paasche"]).mean()),
            "gap_vs_tornqvist": float((test_rows["behavior_adjusted"] - test_rows["tornqvist"]).mean()),
        })
        print(f"[window {split['window_idx']}] sigma={sigma} val_rmse={val_rmse:.4f} "
              f"gap_vs_L={window_summaries[-1]['gap_vs_laspeyres']:+.4f} "
              f"gap_vs_T={window_summaries[-1]['gap_vs_tornqvist']:+.4f}", flush=True)

    series_df = pd.concat(all_series, ignore_index=True)
    summary_df = pd.DataFrame(window_summaries)
    series_df.to_csv(output_dir / "coli_series.csv", index=False)
    summary_df.to_csv(output_dir / "coli_window_summary.csv", index=False)
    print(f"[Saved] {output_dir / 'coli_series.csv'}")
    print(summary_df.to_string(index=False))


def _conventional_rebased(panel: pd.DataFrame, base_week: int, weeks_needed: list[int]) -> pd.DataFrame:
    """Conventional indices rebased so base_week == 1.0, restricted to weeks_needed."""
    conv = all_conventional_indices(panel, base_week=base_week)
    return conv.loc[conv["week"].isin(weeks_needed), ["week", "laspeyres", "paasche", "fisher", "tornqvist"]]


if __name__ == "__main__":
    main()
