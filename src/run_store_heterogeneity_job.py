"""Run one category/seed job for the store-heterogeneity experiment.

The training path is the locked CESFormer configuration used by the paper.
Neighborhood income is merged only after prediction and is never included in
the model input.  The locked model has one category-window sigma shared by all
stores and a dynamic-only alpha output, so this script studies contextual
product importance and model-implied substitution corrections rather than
store-specific elasticities.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from coli_cesformer import ces_unit_cost
from training_runtime import add_runtime_args, configure_torch_runtime, dataloader_kwargs
from train_cesformer import (
    apply_causal_context,
    build_dataset_tensors,
    build_optimizer_and_scheduler,
    build_real_model_arrays,
    ces_share_from_alpha,
    create_model,
    evaluate_dataset,
    get_device,
    indirect_utility_and_roy,
    parse_sigma_grid,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True)
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--income-groups", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--base-week-offsets", default="0,-4,-8")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser = add_runtime_args(parser)
    return parser.parse_args()


def _model_args(args: argparse.Namespace) -> argparse.Namespace:
    """Attach the locked architecture fields expected by create_model."""
    values = vars(args).copy()
    values.update(
        {
            "backbone": "transformer",
            "hidden_dim": 128,
            "hidden_dim_2": 64,
            "transformer_d_model": 64,
            "transformer_heads": 4,
            "transformer_layers": 2,
            "transformer_ff_dim": 128,
            "transformer_dropout": 0.1,
            "transformer_use_cls": False,
            "alpha_mode": "mixture",
            "alpha_components": "dynamic",
            "prior_gate_max": 1.0,
            "prior_gate_init": 0.02,
            "optimizer": "adam",
            "weight_decay": 0.0,
            "warmup_fraction": 0.0,
            "history_features": False,
            "exclude_lag_context": False,
            "exclude_store_context": False,
        }
    )
    return argparse.Namespace(**values)


def train_one_window(
    arrays,
    context_panel: pd.DataFrame,
    split: dict,
    sigma_grid: list[float],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, float, float, int, dict]:
    train_df = context_panel.loc[context_panel["week"].isin(split["train_weeks"])].copy()
    val_df = context_panel.loc[context_panel["week"].isin(split["val_weeks"])].copy()
    train_tensors = build_dataset_tensors(arrays, train_df, device)
    val_tensors = build_dataset_tensors(arrays, val_df, device)
    train_loader = DataLoader(
        TensorDataset(*train_tensors),
        batch_size=args.batch_size,
        shuffle=True,
        **dataloader_kwargs(args, device),
    )

    best: dict = {"val": None, "sigma": None, "state": None, "model": None, "epoch": None}
    for sigma in sigma_grid:
        model = create_model(
            train_df[arrays.feature_cols].to_numpy(dtype=np.float32),
            len(arrays.share_cols),
            args,
            device,
        )
        optimizer, scheduler = build_optimizer_and_scheduler(model, args, len(train_loader))
        local_best_val = None
        local_best_state = None
        local_best_epoch = None
        epochs_without_improvement = 0
        for epoch in range(args.epochs):
            model.train()
            for batch in train_loader:
                bx, bshare, _, bprice, bexp, bcust, blag, bstore = batch
                optimizer.zero_grad()
                outputs = indirect_utility_and_roy(
                    model, bx, bprice, bexp, bcust, blag, bstore, sigma
                )
                loss = torch.mean((outputs["share_hat"] - bshare) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            val_metrics, _ = evaluate_dataset(model, val_tensors, sigma, args.batch_size)
            value = float(val_metrics["share_rmse"])
            if local_best_val is None or value < local_best_val:
                local_best_val = value
                local_best_epoch = epoch + 1
                local_best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if (
                epoch + 1 >= args.min_epochs
                and epochs_without_improvement >= args.patience
            ):
                break
        if best["val"] is None or local_best_val < best["val"]:
            best.update(
                val=local_best_val,
                sigma=float(sigma),
                state=local_best_state,
                model=model,
                epoch=int(local_best_epoch),
            )

    best["model"].load_state_dict(best["state"])
    test_df = context_panel.loc[context_panel["week"].isin(split["test_weeks"])].copy()
    test_tensors = build_dataset_tensors(arrays, test_df, device)
    test_metrics, _ = evaluate_dataset(
        best["model"], test_tensors, best["sigma"], args.batch_size
    )
    return best["model"], best["sigma"], best["val"], best["epoch"], test_metrics


def _json_vector(values: np.ndarray | None) -> str:
    if values is None:
        return "[]"
    return json.dumps(np.asarray(values, dtype=float).round(8).tolist(), separators=(",", ":"))


def _js_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    eps = 1e-10
    p = np.clip(left, eps, None)
    q = np.clip(right, eps, None)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    midpoint = 0.5 * (p + q)
    divergence = 0.5 * np.sum(p * np.log(p / midpoint), axis=1)
    divergence += 0.5 * np.sum(q * np.log(q / midpoint), axis=1)
    return np.sqrt(np.clip(divergence, 0.0, None))


def row_level_diagnostics(
    model: torch.nn.Module,
    arrays,
    test_df: pd.DataFrame,
    sigma: float,
    args: argparse.Namespace,
    device: torch.device,
    identifiers: dict,
) -> pd.DataFrame:
    tensors = build_dataset_tensors(arrays, test_df, device)
    X, share_true, _, price, _, _, lag_prior, store_prior = tensors
    final_parts = []
    dynamic_parts = []
    store_parts = []
    lag_parts = []
    predicted_parts = []
    mixture_parts: list[np.ndarray | None] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(test_df), args.batch_size):
            end = min(start + args.batch_size, len(test_df))
            diagnostics = model.forward_diagnostics(
                X[start:end], store_prior[start:end], lag_prior[start:end]
            )
            final = diagnostics["final_alpha"]
            predicted = ces_share_from_alpha(final, price[start:end], sigma)
            final_parts.append(final.cpu().numpy())
            dynamic = diagnostics["dynamic_alpha"]
            dynamic_parts.append(dynamic.cpu().numpy() if dynamic is not None else np.full_like(final.cpu().numpy(), np.nan))
            store_parts.append(diagnostics["store_prior"].cpu().numpy())
            lag_parts.append(diagnostics["lag_prior"].cpu().numpy())
            predicted_parts.append(predicted.cpu().numpy())
            mixture = diagnostics["mixture_coefficients"]
            mixture_parts.extend(
                [None] * (end - start)
                if mixture is None
                else [row for row in mixture.cpu().numpy()]
            )

    final_alpha = np.concatenate(final_parts)
    dynamic_alpha = np.concatenate(dynamic_parts)
    store_alpha = np.concatenate(store_parts)
    lag_alpha = np.concatenate(lag_parts)
    predicted_share = np.concatenate(predicted_parts)
    actual_share = share_true.cpu().numpy()
    result = pd.DataFrame(
        {
            "category": identifiers["category"],
            "store": test_df["store"].to_numpy(),
            "week": test_df["week"].astype(int).to_numpy(),
            "window_idx": identifiers["window_idx"],
            "seed": identifiers["seed"],
            "sigma": sigma,
            "actual_shares": [_json_vector(row) for row in actual_share],
            "predicted_shares": [_json_vector(row) for row in predicted_share],
            "final_alpha": [_json_vector(row) for row in final_alpha],
            "store_prior": [_json_vector(row) for row in store_alpha],
            "lag_prior": [_json_vector(row) for row in lag_alpha],
            "dynamic_transformer_alpha": [_json_vector(row) for row in dynamic_alpha],
            "mixture_coefficients_pi": [_json_vector(row) for row in mixture_parts],
            "mixture_coefficients_defined": False,
            "alpha_store_l1": np.abs(final_alpha - store_alpha).sum(axis=1),
            "alpha_store_js": _js_distance(final_alpha, store_alpha),
            "alpha_lag_l1": np.abs(final_alpha - lag_alpha).sum(axis=1),
            "alpha_lag_js": _js_distance(final_alpha, lag_alpha),
        }
    )
    return result


def _store_indices_for_base(
    model: torch.nn.Module,
    arrays,
    context_panel: pd.DataFrame,
    split: dict,
    sigma: float,
    base_week: int,
    identifiers: dict,
    device: torch.device,
) -> pd.DataFrame:
    base_df = context_panel.loc[context_panel["week"] == base_week].copy()
    if base_df.empty:
        return pd.DataFrame()
    tensors = build_dataset_tensors(arrays, base_df, device)
    X, base_share, base_qty, _, _, _, lag_prior, store_prior = tensors
    model.eval()
    with torch.no_grad():
        diagnostics = model.forward_diagnostics(X, store_prior, lag_prior)
    base_alpha = diagnostics["final_alpha"].cpu().numpy()
    base_shares = base_share.cpu().numpy()
    base_quantities = base_qty.cpu().numpy()
    base_prices = base_df[arrays.price_cols].to_numpy(dtype=np.float64)
    base_by_store = {
        store: (alpha, price, quantity, share)
        for store, alpha, price, quantity, share in zip(
            base_df["store"].to_numpy(),
            base_alpha,
            base_prices,
            base_quantities,
            base_shares,
        )
    }

    rows = []
    for week in split["test_weeks"]:
        week_df = context_panel.loc[context_panel["week"] == week]
        for _, row in week_df.iterrows():
            store = row["store"]
            if store not in base_by_store:
                continue
            alpha, p0, q0, s0 = base_by_store[store]
            pt = row[arrays.price_cols].to_numpy(dtype=np.float64)
            st = row[arrays.share_cols].to_numpy(dtype=np.float64)
            p0 = np.clip(p0, 1e-8, None)
            pt = np.clip(pt, 1e-8, None)
            ces0 = ces_unit_cost(p0[None, :], alpha, sigma)[0]
            cest = ces_unit_cost(pt[None, :], alpha, sigma)[0]
            if ces0 <= 0:
                continue
            coli = float(cest / ces0)
            base_cost = float(np.sum(p0 * q0))
            laspeyres = float(np.sum(pt * q0) / base_cost) if base_cost > 0 else np.nan
            s0_safe = np.clip(s0, 0.0, None)
            st_safe = np.clip(st, 0.0, None)
            if s0_safe.sum() > 0:
                s0_safe = s0_safe / s0_safe.sum()
            if st_safe.sum() > 0:
                st_safe = st_safe / st_safe.sum()
            tornqvist = float(
                np.exp(np.sum(0.5 * (s0_safe + st_safe) * np.log(pt / p0)))
            )
            rows.append(
                {
                    "category": identifiers["category"],
                    "store": store,
                    "week": int(week),
                    "window_idx": identifiers["window_idx"],
                    "seed": identifiers["seed"],
                    "sigma": sigma,
                    "base_week": int(base_week),
                    "base_week_offset": int(base_week - max(split["train_weeks"])),
                    "cesformer_coli": coli,
                    "laspeyres": laspeyres,
                    "tornqvist": tornqvist,
                    "signed_correction": coli - laspeyres,
                    "absolute_correction": abs(coli - laspeyres),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    raw_args = parse_args()
    args = _model_args(raw_args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    runtime = configure_torch_runtime(args, device)
    set_seed(args.seed)
    sigma_grid = parse_sigma_grid(args.sigma_grid)
    base_offsets = [int(value) for value in args.base_week_offsets.split(",") if value.strip()]
    if 0 not in base_offsets:
        raise ValueError("--base-week-offsets must include 0 as the locked primary base week.")

    income = pd.read_csv(args.income_groups)
    income["store"] = income["store"].astype(int)
    income_lookup = income.set_index("store")[["income_value", "income_group"]]
    arrays = build_real_model_arrays(
        args.panel_path,
        history_features=False,
        include_lag_context=True,
        include_store_context=True,
    )
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    if args.max_windows > 0:
        splits = splits[: args.max_windows]

    started = time.time()
    row_frames = []
    index_frames = []
    sensitivity_frames = []
    selection_rows = []
    for split in splits:
        context_panel = apply_causal_context(arrays, split)
        model, sigma, val_rmse, best_epoch, test_metrics = train_one_window(
            arrays, context_panel, split, sigma_grid, args, device
        )
        test_df = context_panel.loc[context_panel["week"].isin(split["test_weeks"])].copy()
        identifiers = {
            "category": args.category,
            "seed": args.seed,
            "window_idx": int(split["window_idx"]),
        }
        diagnostics = row_level_diagnostics(
            model, arrays, test_df, sigma, args, device, identifiers
        )
        diagnostics["store"] = diagnostics["store"].astype(int)
        diagnostics = diagnostics.join(income_lookup, on="store")
        row_frames.append(diagnostics)

        for offset in base_offsets:
            base_week = max(split["train_weeks"]) + offset
            if base_week not in set(split["train_weeks"]):
                continue
            indices = _store_indices_for_base(
                model, arrays, context_panel, split, sigma, base_week, identifiers, device
            )
            if indices.empty:
                continue
            indices["store"] = indices["store"].astype(int)
            indices = indices.join(income_lookup, on="store")
            sensitivity_frames.append(indices)
            if offset == 0:
                index_frames.append(indices)

        selection_rows.append(
            {
                **identifiers,
                "sigma": sigma,
                "best_epoch": best_epoch,
                "val_share_rmse": val_rmse,
                "test_share_rmse": float(test_metrics["share_rmse"]),
                "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
        )
        print(
            f"[{args.category} seed={args.seed} window={split['window_idx']}] "
            f"sigma={sigma:.2f} val={val_rmse:.5f} test={test_metrics['share_rmse']:.5f}",
            flush=True,
        )

    row_output = pd.concat(row_frames, ignore_index=True)
    index_output = pd.concat(index_frames, ignore_index=True)
    sensitivity_output = pd.concat(sensitivity_frames, ignore_index=True)
    row_output.to_csv(output_dir / "row_level_alpha_test.csv", index=False)
    index_output.to_csv(output_dir / "store_level_indices_test.csv", index=False)
    sensitivity_output.to_csv(output_dir / "base_week_sensitivity_rows.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output_dir / "window_selection.csv", index=False)
    summary = {
        "category": args.category,
        "seed": args.seed,
        "windows": len(selection_rows),
        "row_level_records": len(row_output),
        "store_index_records": len(index_output),
        "valid_income_row_fraction": float(row_output["income_value"].notna().mean()),
        "elapsed_seconds": time.time() - started,
        "runtime": runtime,
        "locked_model": {
            "backbone": "transformer",
            "d_model": 64,
            "heads": 4,
            "layers": 2,
            "ff_dim": 128,
            "dropout": 0.1,
            "alpha_components": ["dynamic"],
            "sigma_scope": "category-window; shared across stores",
            "mixture_coefficients": "not defined for dynamic-only output",
        },
    }
    (output_dir / "job_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
