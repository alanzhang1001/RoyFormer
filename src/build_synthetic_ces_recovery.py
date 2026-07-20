"""Paper-faithful synthetic COLI recovery with share-supervised CES structure.

This script provides a transparent parametric CES recovery baseline. It does not train
on ``utility_true``. Instead, it generates synthetic economies with known
preferences, observes only prices/expenditure shares, estimates a CES/CD demand
system from those shares, and compares the recovered unit-cost index with the
closed-form true Konus COLI.

The real-data main specification is neural/contextual CES. On synthetic data the
preference weights are constant by construction, so the corresponding recovery
problem is a transparent low-dimensional CES share fit. This keeps the validation
aligned with the real-data model while avoiding oracle utility supervision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _paths import REPO_ROOT
from index_formulas import laspeyres, paasche, fisher, tornqvist
from preference_utils import (
    build_simulation_records,
    price_aggregator,
)


FAMILY_SPECS = [
    ("ces_low", "ces", 0.5, "low"),
    ("ces_mid", "ces", 1.5, "moderate"),
    ("ces_high", "ces", 3.0, "high"),
    ("cobb_douglas", "cobb_douglas", 1.0, "unit"),
]


def ces_shares_torch(price: torch.Tensor, alpha: torch.Tensor, sigma: float) -> torch.Tensor:
    numerator = alpha.view(1, -1) * torch.pow(price.clamp_min(1e-8), 1.0 - sigma)
    return numerator / numerator.sum(dim=1, keepdim=True).clamp_min(1e-12)


def fit_alpha_for_sigma(
    price: np.ndarray,
    share: np.ndarray,
    sigma: float,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    p = torch.tensor(price, dtype=torch.float32, device=device)
    s = torch.tensor(share, dtype=torch.float32, device=device)
    logits = torch.zeros(price.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        alpha = torch.softmax(logits, dim=0)
        pred = ces_shares_torch(p, alpha, sigma)
        loss = torch.mean((pred - s) ** 2)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        alpha = torch.softmax(logits, dim=0)
        pred = ces_shares_torch(p, alpha, sigma)
        loss = torch.mean((pred - s) ** 2).item()
    return alpha.detach().cpu().numpy().astype(np.float64), float(loss)


def estimate_ces_from_shares(
    price: np.ndarray,
    share: np.ndarray,
    sigma_grid: list[float],
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, float, float]:
    best_alpha = None
    best_sigma = None
    best_loss = None
    for sigma in sigma_grid:
        alpha, loss = fit_alpha_for_sigma(price, share, sigma, steps, lr, seed, device)
        if best_loss is None or loss < best_loss:
            best_alpha = alpha
            best_sigma = sigma
            best_loss = loss
    assert best_alpha is not None and best_sigma is not None and best_loss is not None
    return best_alpha, best_sigma, best_loss


def estimate_cd_alpha(share: np.ndarray) -> tuple[np.ndarray, float]:
    alpha = np.clip(share.mean(axis=0), 1e-12, None)
    alpha = alpha / alpha.sum()
    loss = float(np.mean((share - alpha.reshape(1, -1)) ** 2))
    return alpha, loss


def weekly_price_qty(records: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weeks = np.asarray(records["week_values"], dtype=np.int32)
    store_weeks = records["store_week_week"]
    n_weeks = len(weeks)
    n_items = records["price_matrix"].shape[1]
    price = np.zeros((n_weeks, n_items), dtype=np.float64)
    qty = np.zeros((n_weeks, n_items), dtype=np.float64)
    for idx, week in enumerate(weeks):
        mask = store_weeks == week
        price[idx] = records["price_matrix"][mask].mean(axis=0)
        qty[idx] = records["qty"][mask].sum(axis=0)
    return weeks, price, qty


def summarize_errors(recovered: np.ndarray, true: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(recovered - true)
    ape = abs_err / np.clip(np.abs(true), 1e-12, None)
    return {
        "recovery_mape": float(ape.mean()),
        "recovery_rmse": float(np.sqrt(np.mean((recovered - true) ** 2))),
        "recovery_mae": float(abs_err.mean()),
        "recovery_p95_abs_error": float(np.quantile(abs_err, 0.95)),
        "recovery_max_abs_error": float(abs_err.max()),
        "recovery_corr": float(np.corrcoef(recovered, true)[0, 1]),
    }


def run_family(name: str, utility_type: str, sigma: float, substitutability: str, args, device: torch.device):
    records = build_simulation_records(
        upc_num=args.upc_num,
        store_num=args.store_num,
        week_num=args.week_num,
        seed=args.seed,
        utility_type=utility_type,
        sigma=sigma,
        base_expenditure=args.base_expenditure,
        inflation_rate=args.inflation_rate,
        expenditure_rate=args.expenditure_rate,
        price_noise_std=args.price_noise_std,
        item_price_shock_std=args.item_price_shock_std,
    )
    price_obs = records["price_matrix"].astype(np.float64)
    share_obs = records["share"].astype(np.float64)
    true_alpha = records["alpha"].astype(np.float64)

    if utility_type == "cobb_douglas":
        est_alpha, share_loss = estimate_cd_alpha(share_obs)
        est_sigma = 1.0
        recovered_type = "cobb_douglas"
    else:
        est_alpha, est_sigma, share_loss = estimate_ces_from_shares(
            price_obs,
            share_obs,
            args.sigma_grid_values,
            steps=args.steps,
            lr=args.learning_rate,
            seed=args.seed,
            device=device,
        )
        recovered_type = "ces"

    weeks, price_week, qty_week = weekly_price_qty(records)
    true_index = price_aggregator(price_week, true_alpha, utility_type, sigma)
    true_index = true_index / true_index[0]
    recovered_index = price_aggregator(price_week, est_alpha, recovered_type, est_sigma)
    recovered_index = recovered_index / recovered_index[0]

    lasp = laspeyres(price_week, qty_week, 0)
    paa = paasche(price_week, qty_week, 0)
    fish = fisher(price_week, qty_week, 0)
    torn = tornqvist(price_week, qty_week, 0)

    conventional_errors = {}
    for label, values in [
        ("laspeyres", lasp),
        ("paasche", paa),
        ("fisher", fish),
        ("tornqvist", torn),
    ]:
        ape = np.abs(values - true_index) / np.clip(np.abs(true_index), 1e-12, None)
        conventional_errors[f"{label}_mape_vs_true"] = float(ape.mean())

    summary = {
        "family": name,
        "utility_type": utility_type,
        "substitutability": substitutability,
        "true_sigma": sigma,
        "estimated_sigma": est_sigma,
        "share_mse": share_loss,
        "alpha_l1_error": float(np.abs(est_alpha - true_alpha).sum()),
        "supervision": "observed_shares_only",
        **summarize_errors(recovered_index, true_index),
        **conventional_errors,
    }

    series = pd.DataFrame(
        {
            "family": name,
            "period": np.arange(len(weeks)),
            "week": weeks,
            "true_index": true_index,
            "recovered_index": recovered_index,
            "laspeyres": lasp,
            "paasche": paa,
            "fisher": fish,
            "tornqvist": torn,
        }
    )
    print(
        f"[{name}] sigma true/est={sigma:g}/{est_sigma:g} "
        f"share_mse={share_loss:.3e} recovery_mape={summary['recovery_mape']:.4%} "
        f"L_err={summary['laspeyres_mape_vs_true']:.4%}",
        flush=True,
    )
    return series, summary


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic share-supervised CES/CD COLI recovery.")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results/reproduction/parametric_synthetic"))
    parser.add_argument("--upc-num", type=int, default=10)
    parser.add_argument("--store-num", type=int, default=150)
    parser.add_argument("--week-num", type=int, default=156)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--base-expenditure", type=float, default=50000.0)
    parser.add_argument("--inflation-rate", type=float, default=0.03)
    parser.add_argument("--expenditure-rate", type=float, default=0.05)
    parser.add_argument("--price-noise-std", type=float, default=0.01)
    parser.add_argument("--item-price-shock-std", type=float, default=0.20)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    args.sigma_grid_values = [float(v.strip()) for v in args.sigma_grid.split(",") if v.strip()]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_series = []
    all_summary = []
    for name, utility_type, sigma, subst in FAMILY_SPECS:
        series, summary = run_family(name, utility_type, sigma, subst, args, device)
        all_series.append(series)
        all_summary.append(summary)

    series_df = pd.concat(all_series, ignore_index=True)
    summary_df = pd.DataFrame(all_summary)
    series_df.to_csv(out_dir / "recovery_series.csv", index=False)
    summary_df.to_csv(out_dir / "recovery_summary.csv", index=False)
    metadata = {
        "script": "build_synthetic_ces_recovery.py",
        "training_signal": "observed prices and expenditure shares; no utility_true supervision",
        "args": {k: v for k, v in vars(args).items() if k != "sigma_grid_values"},
        "sigma_grid": args.sigma_grid_values,
    }
    (out_dir / "recovery_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[saved] {out_dir / 'recovery_summary.csv'}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
