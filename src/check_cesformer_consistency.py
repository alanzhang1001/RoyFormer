"""Autograd consistency checks for the leakage-safe CESFormer model.

The real-data main COLI run trains a neural network that maps context into CES
weights alpha and then defines indirect utility as

    v(p, x; alpha, sigma) = log(x) - log(P_CES(p; alpha, sigma)).

This script retrains the same first-window model used by ``coli_cesformer.py`` and
checks the actual differentiable utility formula on held-out rows. It writes a
small JSON file consumed by ``make_kdd_tables.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training_runtime import add_runtime_args, configure_torch_runtime
from train_cesformer import (
    add_neural_ces_architecture_args,
    build_real_model_arrays,
    build_dataset_tensors,
    get_device,
    parse_sigma_grid,
    set_seed,
)
from coli_cesformer import train_one_window


def parse_args():
    parser = argparse.ArgumentParser(description="Check CESFormer utility consistency with autograd.")
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--output-json", required=True)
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
    parser.add_argument("--device", default="")
    parser.add_argument("--max-rows", type=int, default=2048)
    add_neural_ces_architecture_args(parser, default_backbone="transformer")
    parser = add_runtime_args(parser)
    return parser.parse_args()


def utility_from_alpha_price_exp(alpha: torch.Tensor, price: torch.Tensor, expenditure: torch.Tensor, sigma: float):
    safe_price = price.clamp_min(1e-6)
    safe_exp = expenditure.clamp_min(1e-6)
    unit_cost = torch.pow(
        torch.sum(alpha * torch.pow(safe_price, 1.0 - sigma), dim=1).clamp_min(1e-8),
        1.0 / (1.0 - sigma),
    )
    utility = torch.log(safe_exp) - torch.log(unit_cost)
    share = alpha * torch.pow(safe_price, 1.0 - sigma)
    share = share / share.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return utility, share


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    configure_torch_runtime(args, device)

    arrays = build_real_model_arrays(args.panel_path, history_features=args.history_features)
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    split = splits[0]
    sigma_grid = parse_sigma_grid(args.sigma_grid)

    model, sigma, val_rmse = train_one_window(arrays, split, sigma_grid, args, device)

    heldout_df = arrays.panel.loc[arrays.panel["week"].isin(split["test_weeks"])].copy()
    heldout_df = heldout_df.loc[heldout_df["category_expenditure"] > 1e-8].copy()
    positive_price_mask = (heldout_df[arrays.price_cols] > 1e-8).all(axis=1)
    heldout_df = heldout_df.loc[positive_price_mask].copy()
    if args.max_rows > 0 and len(heldout_df) > args.max_rows:
        heldout_df = heldout_df.iloc[np.linspace(0, len(heldout_df) - 1, args.max_rows).round().astype(int)].copy()
    tensors = build_dataset_tensors(arrays, heldout_df, device)
    X, share_true, _, price, expenditure, _, lag_prior, store_mean_prior = tensors

    model.eval()
    with torch.no_grad():
        alpha = model(X, store_mean_prior, lag_prior)

    price_var = price.detach().clone().requires_grad_(True)
    exp_var = expenditure.detach().clone().requires_grad_(True)
    utility, share_hat = utility_from_alpha_price_exp(alpha.detach(), price_var, exp_var, sigma)
    grad_price, grad_exp = torch.autograd.grad(
        outputs=utility,
        inputs=(price_var, exp_var),
        grad_outputs=torch.ones_like(utility),
        retain_graph=False,
        create_graph=False,
    )

    tol = 1e-8
    price_viol = grad_price > tol
    exp_viol = grad_exp < -tol
    safe_exp = exp_var.clamp_min(1e-6)
    roy_share = -price_var * grad_price / (grad_exp.unsqueeze(1) * safe_exp.unsqueeze(1)).clamp_min(1e-12)
    roy_resid = roy_share - share_hat

    # Numerical homogeneity: scale prices and expenditure by the same factor.
    scale = 1.37
    utility_scaled, _ = utility_from_alpha_price_exp(alpha.detach(), price * scale, expenditure * scale, sigma)
    homogeneity_abs = torch.abs(utility_scaled - utility.detach())

    result = {
        "model": f"{args.backbone}_ces_first_window",
        "rows": int(len(heldout_df)),
        "sigma": float(sigma),
        "val_share_rmse": float(val_rmse),
        "price_mono_violation": float(price_viol.float().mean().item()),
        "price_mono_max_positive_grad": float(torch.clamp(grad_price, min=0).max().item()),
        "exp_mono_violation": float(exp_viol.float().mean().item()),
        "exp_mono_max_negative_grad": float(torch.clamp(-grad_exp, min=0).max().item()),
        "roy_residual": float(torch.sqrt(torch.mean(roy_resid ** 2)).item()),
        "roy_residual_max_abs": float(torch.max(torch.abs(roy_resid)).item()),
        "homogeneity_mean_abs": float(homogeneity_abs.mean().item()),
        "homogeneity_max_abs": float(homogeneity_abs.max().item()),
        "heldout_share_rmse": float(torch.sqrt(torch.mean((share_hat - share_true) ** 2)).item()),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
