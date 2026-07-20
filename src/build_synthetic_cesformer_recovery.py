"""Synthetic recovery for the leakage-safe CESFormer architecture.

The model receives the same type of non-price item context used by the real-data
main model, predicts CES weights with an item-token Transformer, and is trained
only from observed expenditure shares. Synthetic utility is never used for
training; it is revealed only on held-out weeks for evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from _paths import REPO_ROOT
from build_synthetic_ces_recovery import FAMILY_SPECS, summarize_errors, weekly_price_qty
from index_formulas import fisher, laspeyres, paasche, tornqvist
from preference_utils import build_simulation_records, price_aggregator
from train_cesformer import (
    build_optimizer_and_scheduler,
    ces_share_from_alpha,
    create_model,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Held-out synthetic CESFormer utility/COLI recovery.")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "results/reproduction/synthetic"),
    )
    parser.add_argument("--families", default="ces_low,ces_mid,ces_high,cobb_douglas")
    parser.add_argument("--upc-num", type=int, default=10)
    parser.add_argument("--store-num", type=int, default=150)
    parser.add_argument("--week-num", type=int, default=156)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--base-expenditure", type=float, default=50000.0)
    parser.add_argument("--inflation-rate", type=float, default=0.03)
    parser.add_argument("--expenditure-rate", type=float, default=0.05)
    parser.add_argument("--price-noise-std", type=float, default=0.01)
    parser.add_argument("--item-price-shock-std", type=float, default=0.20)
    parser.add_argument("--train-week-frac", type=float, default=0.60)
    parser.add_argument("--val-week-frac", type=float, default=0.20)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone", choices=["transformer"], default="transformer")
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--history-features", action="store_true")
    parser.add_argument("--transformer-d-model", type=int, default=64)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-ff-dim", type=int, default=128)
    parser.add_argument("--transformer-dropout", type=float, default=0.1)
    parser.add_argument("--transformer-use-cls", action="store_true")
    parser.add_argument("--alpha-mode", choices=["mixture", "residual_logit"], default="mixture")
    parser.add_argument("--alpha-components", default="dynamic")
    parser.add_argument("--device", default="")
    return parser.parse_args()


def split_masks(records, train_frac: float, val_frac: float):
    weeks = np.asarray(records["week_values"])
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("Need train_week_frac > 0, val_week_frac > 0, and their sum < 1.")
    train_end = max(1, int(round(len(weeks) * train_frac)))
    val_end = max(train_end + 1, int(round(len(weeks) * (train_frac + val_frac))))
    val_end = min(val_end, len(weeks) - 1)
    row_week = np.asarray(records["store_week_week"])
    return {
        "train": row_week <= weeks[train_end - 1],
        "val": (row_week > weeks[train_end - 1]) & (row_week <= weeks[val_end - 1]),
        "test": row_week > weeks[val_end - 1],
        "train_end_week": int(weeks[train_end - 1]),
        "val_end_week": int(weeks[val_end - 1]),
    }


def build_context(records, train_mask: np.ndarray) -> dict[str, np.ndarray]:
    share = np.asarray(records["share"], dtype=np.float64)
    row_week = np.asarray(records["store_week_week"])
    row_store = np.asarray(records["store_week_store"])
    n_rows, n_items = share.shape

    lag_prior = np.zeros_like(share)
    store_prior = np.zeros_like(share)
    global_share = share[train_mask].mean(axis=0)
    global_share = global_share / np.clip(global_share.sum(), 1e-12, None)
    for store in np.unique(row_store):
        idx = np.flatnonzero(row_store == store)
        idx = idx[np.argsort(row_week[idx])]
        train_idx = idx[train_mask[idx]]
        prior = share[train_idx].mean(axis=0) if len(train_idx) else global_share
        prior = prior / np.clip(prior.sum(), 1e-12, None)
        store_prior[idx] = prior
        lag_prior[idx[0]] = prior
        if len(idx) > 1:
            lag_prior[idx[1:]] = share[idx[:-1]]

    week_angle = 2.0 * np.pi * ((row_week - 1) % 52) / 52.0
    global_context = np.column_stack(
        [
            np.sin(week_angle),
            np.cos(week_angle),
            np.zeros(n_rows),
            np.full(n_rows, n_items),
            np.zeros(n_rows),
        ]
    )
    X = np.concatenate(
        [
            np.ones((n_rows, n_items)),
            np.zeros((n_rows, n_items)),
            lag_prior,
            store_prior,
            global_context,
        ],
        axis=1,
    ).astype(np.float32)
    return {
        "X": X,
        "lag_prior": lag_prior.astype(np.float32),
        "store_prior": store_prior.astype(np.float32),
    }


def model_args(args):
    return SimpleNamespace(
        backbone="transformer",
        hidden_dim=128,
        hidden_dim_2=64,
        transformer_d_model=args.transformer_d_model,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_ff_dim=args.transformer_ff_dim,
        transformer_dropout=args.transformer_dropout,
        transformer_use_cls=args.transformer_use_cls,
        alpha_mode=args.alpha_mode,
    )


def share_mse(model, tensors, sigma: float, batch_size: int, device: torch.device) -> float:
    X, share, price, lag, store = tensors
    losses = []
    counts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            alpha = model(X[start:end].to(device), store[start:end].to(device), lag[start:end].to(device))
            pred = ces_share_from_alpha(alpha, price[start:end].to(device), sigma)
            losses.append(torch.sum((pred - share[start:end].to(device)) ** 2).item())
            counts.append(pred.numel())
    return float(sum(losses) / max(1, sum(counts)))


def predict_alpha(model, X, lag, store, batch_size: int, device: torch.device) -> np.ndarray:
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            chunks.append(
                model(X[start:end].to(device), store[start:end].to(device), lag[start:end].to(device))
                .cpu()
                .numpy()
            )
    return np.concatenate(chunks, axis=0)


def fit_transformer(records, context, masks, sigma_candidates, args, device):
    X_np = context["X"]
    share_np = np.asarray(records["share"], dtype=np.float32)
    price_np = np.asarray(records["price_matrix"], dtype=np.float32)
    lag_np = context["lag_prior"]
    store_np = context["store_prior"]

    all_tensors = tuple(torch.tensor(v, dtype=torch.float32) for v in [X_np, share_np, price_np, lag_np, store_np])
    train_idx = np.flatnonzero(masks["train"])
    val_idx = np.flatnonzero(masks["val"])
    train_dataset = TensorDataset(*(tensor[train_idx] for tensor in all_tensors))
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_tensors = tuple(tensor[val_idx] for tensor in all_tensors)

    best = None
    for sigma in sigma_candidates:
        set_seed(args.seed + int(round(sigma * 100)))
        model = create_model(X_np[train_idx], share_np.shape[1], model_args(args), device)
        optimizer, scheduler = build_optimizer_and_scheduler(model, args, len(loader))
        local_best = None
        epochs_without_improvement = 0
        for epoch in range(args.epochs):
            model.train()
            for bx, bs, bp, blag, bstore in loader:
                bx, bs, bp, blag, bstore = [v.to(device) for v in [bx, bs, bp, blag, bstore]]
                optimizer.zero_grad()
                alpha = model(bx, bstore, blag)
                pred = ces_share_from_alpha(alpha, bp, sigma)
                loss = torch.mean((pred - bs) ** 2)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            val = share_mse(model, val_tensors, sigma, args.batch_size, device)
            if local_best is None or val < local_best[0]:
                local_best = (
                    val,
                    epoch + 1,
                    {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if args.patience > 0 and epoch + 1 >= args.min_epochs and epochs_without_improvement >= args.patience:
                break
        if best is None or local_best[0] < best["val_share_mse"]:
            best = {
                "model": model,
                "sigma": float(sigma),
                "val_share_mse": float(local_best[0]),
                "best_epoch": int(local_best[1]),
                "state": local_best[2],
            }
    best["model"].load_state_dict(best["state"])
    best["alpha"] = predict_alpha(
        best["model"], all_tensors[0], all_tensors[3], all_tensors[4], args.batch_size, device
    )
    return best


def row_unit_cost(price, alpha, utility_type: str, sigma: float) -> np.ndarray:
    price = np.clip(np.asarray(price, dtype=np.float64), 1e-12, None)
    alpha = np.clip(np.asarray(alpha, dtype=np.float64), 1e-12, None)
    alpha = alpha / alpha.sum(axis=1, keepdims=True)
    if utility_type == "cobb_douglas":
        return np.exp(np.sum(alpha * (np.log(price) - np.log(alpha)), axis=1))
    return np.power(np.sum(alpha * np.power(price, 1.0 - sigma), axis=1), 1.0 / (1.0 - sigma))


def utility_metrics(records, alpha_hat, utility_type, sigma_hat, test_mask):
    true_u = np.asarray(records["utility"], dtype=np.float64)[test_mask]
    price = np.asarray(records["price_matrix"], dtype=np.float64)[test_mask]
    expenditure = np.asarray(records["expenditure_vec"], dtype=np.float64)[test_mask]
    pred_u = expenditure / row_unit_cost(price, alpha_hat[test_mask], utility_type, sigma_hat)
    log_true = np.log(np.clip(true_u, 1e-12, None))
    log_pred = np.log(np.clip(pred_u, 1e-12, None))
    log_error = log_pred - log_true
    true_rank = pd.Series(log_true).rank(method="average").to_numpy()
    pred_rank = pd.Series(log_pred).rank(method="average").to_numpy()
    return {
        "utility_mape": float(np.mean(np.abs(pred_u - true_u) / np.clip(np.abs(true_u), 1e-12, None))),
        "log_utility_rmse": float(np.sqrt(np.mean(log_error**2))),
        "log_utility_mae": float(np.mean(np.abs(log_error))),
        "normalized_log_utility_rmse": float(
            np.sqrt(np.mean(log_error**2)) / max(float(np.std(log_true)), 1e-12)
        ),
        "utility_corr": float(np.corrcoef(log_true, log_pred)[0, 1]),
        "utility_rank_corr": float(np.corrcoef(true_rank, pred_rank)[0, 1]),
    }


def run_family(name, utility_type, true_sigma, substitutability, args, device):
    records = build_simulation_records(
        upc_num=args.upc_num,
        store_num=args.store_num,
        week_num=args.week_num,
        seed=args.seed,
        utility_type=utility_type,
        sigma=true_sigma,
        base_expenditure=args.base_expenditure,
        inflation_rate=args.inflation_rate,
        expenditure_rate=args.expenditure_rate,
        price_noise_std=args.price_noise_std,
        item_price_shock_std=args.item_price_shock_std,
    )
    masks = split_masks(records, args.train_week_frac, args.val_week_frac)
    context = build_context(records, masks["train"])
    sigma_candidates = [1.0] if utility_type == "cobb_douglas" else args.sigma_grid_values
    fit = fit_transformer(records, context, masks, sigma_candidates, args, device)

    test_share = np.asarray(records["share"])[masks["test"]]
    test_price = np.asarray(records["price_matrix"])[masks["test"]]
    test_alpha = fit["alpha"][masks["test"]]
    predicted_test_share = test_alpha * np.power(test_price, 1.0 - fit["sigma"])
    predicted_test_share /= predicted_test_share.sum(axis=1, keepdims=True)
    heldout_share_mse = float(np.mean((predicted_test_share - test_share) ** 2))

    weeks, price_week, qty_week = weekly_price_qty(records)
    row_week = np.asarray(records["store_week_week"])
    base_mask = row_week == weeks[0]
    recovered_alpha = fit["alpha"][base_mask].mean(axis=0)
    recovered_alpha /= recovered_alpha.sum()
    true_alpha = np.asarray(records["alpha"], dtype=np.float64)
    true_index = price_aggregator(price_week, true_alpha, utility_type, true_sigma)
    true_index /= true_index[0]
    recovered_index = price_aggregator(price_week, recovered_alpha, utility_type, fit["sigma"])
    recovered_index /= recovered_index[0]

    conventional = {
        "laspeyres": laspeyres(price_week, qty_week, 0),
        "paasche": paasche(price_week, qty_week, 0),
        "fisher": fisher(price_week, qty_week, 0),
        "tornqvist": tornqvist(price_week, qty_week, 0),
    }
    summary = {
        "family": name,
        "utility_type": utility_type,
        "substitutability": substitutability,
        "true_sigma": true_sigma,
        "estimated_sigma": fit["sigma"],
        "best_epoch": fit["best_epoch"],
        "val_share_mse": fit["val_share_mse"],
        "heldout_share_mse": heldout_share_mse,
        "alpha_l1_error": float(np.abs(recovered_alpha - true_alpha).sum()),
        "supervision": "observed_shares_only",
        "estimator": "CESFormer",
        **utility_metrics(records, fit["alpha"], utility_type, fit["sigma"], masks["test"]),
        **summarize_errors(recovered_index, true_index),
    }
    for label, values in conventional.items():
        summary[f"{label}_mape_vs_true"] = float(
            np.mean(np.abs(values - true_index) / np.clip(np.abs(true_index), 1e-12, None))
        )
    series = pd.DataFrame(
        {
            "family": name,
            "period": np.arange(len(weeks)),
            "week": weeks,
            "true_index": true_index,
            "recovered_index": recovered_index,
            **conventional,
        }
    )
    print(
        f"[{name}] sigma={true_sigma:g}/{fit['sigma']:g} "
        f"utility_mape={summary['utility_mape']:.4%} COLI_mape={summary['recovery_mape']:.4%}",
        flush=True,
    )
    return series, summary


def main():
    args = parse_args()
    args.sigma_grid_values = [float(value) for value in args.sigma_grid.split(",") if value.strip()]
    selected = {value.strip() for value in args.families.split(",") if value.strip()}
    unknown = selected - {spec[0] for spec in FAMILY_SPECS}
    if unknown:
        raise ValueError(f"Unknown families: {sorted(unknown)}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    series_rows = []
    summary_rows = []
    for spec in FAMILY_SPECS:
        if spec[0] not in selected:
            continue
        series, summary = run_family(*spec, args, device)
        series_rows.append(series)
        summary_rows.append(summary)
    pd.concat(series_rows, ignore_index=True).to_csv(out_dir / "recovery_series.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_dir / "recovery_summary.csv", index=False)
    metadata = {
        "script": "build_synthetic_cesformer_recovery.py",
        "training_signal": "observed shares only; utility is held out for evaluation",
        "device": str(device),
        "args": vars(args),
    }
    (out_dir / "recovery_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Saved] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
