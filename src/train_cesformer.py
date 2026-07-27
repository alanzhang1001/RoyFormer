"""CESFormer training for behavior-consistent consumer demand.

All share-derived context is computed from the training weeks of each rolling
split. The locked paper model uses an item-token Transformer with dynamic-only
CES weights; the same implementation also supports the documented ablations.
"""

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from _paths import REAL_EXPERIMENT_OUTPUTS_DIR

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from run_real_data_baselines import build_panel_arrays, compute_metrics
from training_runtime import add_runtime_args, configure_torch_runtime, dataloader_kwargs


SIGMA_GRID_DEFAULT = "0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0"
ALPHA_COMPONENT_ORDER = ("store", "lag", "dynamic")


def parse_alpha_components(text: str) -> tuple[str, ...]:
    """Parse the active branches of the CES-weight construction.

    The returned tuple always follows the canonical order so ablation output
    heads have a stable layout.
    """
    requested = [value.strip().lower() for value in text.split(",") if value.strip()]
    if not requested:
        raise ValueError("--alpha-components must contain at least one component.")
    unknown = sorted(set(requested) - set(ALPHA_COMPONENT_ORDER))
    if unknown:
        raise ValueError(
            f"Unknown alpha components: {unknown}. Expected a subset of {ALPHA_COMPONENT_ORDER}."
        )
    if len(requested) != len(set(requested)):
        raise ValueError("--alpha-components cannot contain duplicates.")
    return tuple(component for component in ALPHA_COMPONENT_ORDER if component in requested)


def add_neural_ces_architecture_args(parser: argparse.ArgumentParser, default_backbone: str = "transformer"):
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hidden-dim-2", type=int, default=64)
    parser.add_argument("--backbone", choices=["mlp", "transformer"], default=default_backbone)
    parser.add_argument("--transformer-d-model", type=int, default=64)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-ff-dim", type=int, default=128)
    parser.add_argument("--transformer-dropout", type=float, default=0.1)
    parser.add_argument("--transformer-use-cls", action="store_true")
    parser.add_argument(
        "--alpha-mode",
        choices=["mixture", "residual_logit", "residual_gate"],
        default="mixture",
    )
    parser.add_argument(
        "--alpha-components",
        default="dynamic",
        help=(
            "Comma-separated CES-weight branches selected from store,lag,dynamic. "
            "The CESFormer paper model uses dynamic; other choices are ablations."
        ),
    )
    parser.add_argument(
        "--prior-gate-max",
        type=float,
        default=1.0,
        help="Maximum additive log-prior gate used by --alpha-mode residual_gate.",
    )
    parser.add_argument(
        "--prior-gate-init",
        type=float,
        default=0.02,
        help="Initial residual prior gate in [0, prior-gate-max].",
    )
    return parser


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a stable scalar indirect-utility model on real scanner data and recover demand via Roy."
    )
    parser.add_argument("--panel-path", required=True)
    parser.add_argument("--splits-path", required=True)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=1234)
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
    parser.add_argument(
        "--exclude-lag-context",
        action="store_true",
        help="Remove lagged-share token features while retaining them for any explicit prior branch.",
    )
    parser.add_argument(
        "--exclude-store-context",
        action="store_true",
        help="Remove causal store-mean token features while retaining them for any explicit prior branch.",
    )
    parser.add_argument("--sigma-grid", default=SIGMA_GRID_DEFAULT)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument(
        "--test-lag-mode",
        choices=["recursive", "observed"],
        default="recursive",
        help=(
            "Use recursively predicted shares within each six-week test block (default), "
            "or observed prior test-week shares for online one-step-ahead evaluation."
        ),
    )
    add_neural_ces_architecture_args(parser, default_backbone="transformer")
    add_runtime_args(parser)
    return parser.parse_args()


def parse_sigma_grid(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    for value in values:
        if value <= 0:
            raise ValueError("Sigma values must be positive.")
        if np.isclose(value, 1.0):
            raise ValueError("Sigma grid should not include 1.0 for CES.")
    return values


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class RealModelArrays:
    panel: pd.DataFrame
    item_ids: list[str]
    price_cols: list[str]
    qty_cols: list[str]
    share_cols: list[str]
    lag_share_cols: list[str]
    store_mean_cols: list[str]
    history_share_cols: list[list[str]]
    feature_cols: list[str]


def build_real_model_arrays(
    panel_path: str | Path,
    history_features: bool = False,
    include_lag_context: bool = True,
    include_store_context: bool = True,
) -> RealModelArrays:
    arrays = build_panel_arrays(panel_path)
    panel = arrays.panel.copy()
    store_mean_cols = [f"store_mean_{share_col}" for share_col in arrays.share_cols]
    history_share_cols: list[list[str]] = []
    if history_features:
        for suffix in ["lag2", "lag4", "roll4_mean", "roll4_std"]:
            history_share_cols.append([f"{suffix}_{share_col}" for share_col in arrays.share_cols])

    item_feature_groups = [arrays.observed_cols, arrays.price_imputed_cols]
    if include_lag_context:
        item_feature_groups.append(arrays.lag_share_cols)
    if include_store_context:
        item_feature_groups.append(store_mean_cols)
    item_feature_groups.extend(history_share_cols)
    feature_cols = (
        [column for group in item_feature_groups for column in group]
        + ["week_sin", "week_cos", "log_customer_count", "observed_item_count", "imputed_price_count"]
    )

    return RealModelArrays(
        panel=panel,
        item_ids=arrays.item_ids,
        price_cols=arrays.price_cols,
        qty_cols=arrays.qty_cols,
        share_cols=arrays.share_cols,
        lag_share_cols=arrays.lag_share_cols,
        store_mean_cols=store_mean_cols,
        history_share_cols=history_share_cols,
        feature_cols=feature_cols,
    )


def apply_causal_context(arrays: RealModelArrays, split: dict) -> pd.DataFrame:
    """Build split-specific context without using validation/test outcomes.

    Store means, missing lag fallbacks, and customer-count imputations are fit
    on the training weeks only, then held fixed for validation and test rows.
    Observed lagged shares remain available because they precede each row in
    calendar time.
    """
    panel = arrays.panel.copy().sort_values(["store", "week"]).reset_index(drop=True)
    train_mask = panel["week"].isin(split["train_weeks"])
    train = panel.loc[train_mask]
    if train.empty:
        raise ValueError(f"No training rows for rolling window {split.get('window_idx')}.")

    global_share = train[arrays.share_cols].mean().to_numpy(dtype=np.float64)
    global_share = np.clip(global_share, 1e-8, None)
    global_share = global_share / global_share.sum()
    store_share = train.groupby("store")[arrays.share_cols].mean()
    context_columns: dict[str, pd.Series] = {}
    for idx, (share_col, store_col) in enumerate(zip(arrays.share_cols, arrays.store_mean_cols)):
        context_columns[store_col] = panel["store"].map(store_share[share_col]).fillna(float(global_share[idx]))
        lag_col = arrays.lag_share_cols[idx]
        context_columns[lag_col] = panel.groupby("store", sort=False)[share_col].shift(1).fillna(float(global_share[idx]))

        if arrays.history_share_cols:
            grouped = panel.groupby("store", sort=False)[share_col]
            context_columns[arrays.history_share_cols[0][idx]] = grouped.shift(2).fillna(float(global_share[idx]))
            context_columns[arrays.history_share_cols[1][idx]] = grouped.shift(4).fillna(float(global_share[idx]))
            rolling_mean = grouped.transform(lambda values: values.shift(1).rolling(4, min_periods=1).mean())
            rolling_std = grouped.transform(lambda values: values.shift(1).rolling(4, min_periods=2).std())
            context_columns[arrays.history_share_cols[2][idx]] = rolling_mean.fillna(float(global_share[idx]))
            context_columns[arrays.history_share_cols[3][idx]] = rolling_std.fillna(0.0)

    train_customer = train[["store", "customer_count"]].copy()
    store_customer = train_customer.groupby("store")["customer_count"].median()
    global_customer = float(train_customer["customer_count"].median())
    if not np.isfinite(global_customer):
        global_customer = 0.0
    customer_count_filled = (
        panel["customer_count"]
        .fillna(panel["store"].map(store_customer))
        .fillna(global_customer)
    )
    context_columns["customer_count_filled"] = customer_count_filled
    context_columns["log_customer_count"] = np.log1p(customer_count_filled.clip(lower=0.0))
    replace_columns = [column for column in context_columns if column in panel.columns]
    if replace_columns:
        panel = panel.drop(columns=replace_columns)
    panel = pd.concat([panel, pd.DataFrame(context_columns, index=panel.index)], axis=1)
    return panel


def _combine_alpha_components(
    *,
    alpha_mode: str,
    alpha_components: tuple[str, ...],
    dynamic_logits: torch.Tensor | None,
    mix_logits: torch.Tensor | None,
    store_mean_prior: torch.Tensor,
    lag_prior: torch.Tensor,
    prior_gate_max: float = 1.0,
) -> torch.Tensor:
    """Combine the active CES-weight branches on the probability simplex."""
    priors = {"store": store_mean_prior, "lag": lag_prior}
    if alpha_mode == "mixture":
        candidates = []
        for component in alpha_components:
            if component == "dynamic":
                if dynamic_logits is None:
                    raise RuntimeError("The dynamic alpha branch is active but has no logits.")
                candidates.append(torch.softmax(dynamic_logits, dim=1))
            else:
                candidates.append(priors[component])
        if len(candidates) == 1:
            alpha = candidates[0]
        else:
            if mix_logits is None or mix_logits.shape[1] != len(candidates):
                raise RuntimeError("Mixture logits do not match the active alpha components.")
            weights = torch.softmax(mix_logits, dim=1)
            alpha = sum(weights[:, idx : idx + 1] * value for idx, value in enumerate(candidates))
        return alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)

    if alpha_mode == "residual_gate":
        active_prior_names = [name for name in alpha_components if name != "dynamic"]
        if "dynamic" in alpha_components:
            if dynamic_logits is None:
                raise RuntimeError("The residual-gate dynamic branch has no logits.")
            combined_logits = dynamic_logits
            if active_prior_names:
                if mix_logits is None or mix_logits.shape[1] != len(active_prior_names):
                    raise RuntimeError("Residual prior gates do not match the active priors.")
                gates = float(prior_gate_max) * torch.sigmoid(mix_logits)
                for idx, name in enumerate(active_prior_names):
                    log_prior = torch.log(priors[name].clamp_min(1e-8))
                    centered_log_prior = log_prior - log_prior.mean(dim=1, keepdim=True)
                    combined_logits = combined_logits + gates[:, idx : idx + 1] * centered_log_prior
            return torch.softmax(combined_logits, dim=1)

        active_priors = [priors[name] for name in active_prior_names]
        if len(active_priors) == 1:
            return active_priors[0] / active_priors[0].sum(dim=1, keepdim=True).clamp_min(1e-8)
        if mix_logits is None or mix_logits.shape[1] != len(active_priors):
            raise RuntimeError("Prior-mixture logits do not match the no-dynamic residual-gate model.")
        weights = torch.softmax(mix_logits, dim=1)
        alpha = sum(weights[:, idx : idx + 1] * value for idx, value in enumerate(active_priors))
        return alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)

    active_priors = [priors[name] for name in alpha_components if name != "dynamic"]
    if active_priors:
        if len(active_priors) == 1:
            prior = active_priors[0]
        else:
            if mix_logits is None or mix_logits.shape[1] != len(active_priors):
                raise RuntimeError("Prior-mixture logits do not match the active prior components.")
            weights = torch.softmax(mix_logits, dim=1)
            prior = sum(weights[:, idx : idx + 1] * value for idx, value in enumerate(active_priors))
        prior = prior / prior.sum(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        prior = None

    if "dynamic" not in alpha_components:
        if prior is None:
            raise RuntimeError("Residual-logit model has neither a prior nor a dynamic branch.")
        return prior
    if dynamic_logits is None:
        raise RuntimeError("The dynamic residual branch is active but has no logits.")
    if prior is None:
        return torch.softmax(dynamic_logits, dim=1)
    return torch.softmax(torch.log(prior.clamp_min(1e-8)) + dynamic_logits, dim=1)


def _mix_output_dim(alpha_mode: str, alpha_components: tuple[str, ...]) -> int:
    if alpha_mode == "mixture":
        return len(alpha_components)
    if alpha_mode == "residual_gate":
        return sum(component != "dynamic" for component in alpha_components)
    return sum(component != "dynamic" for component in alpha_components)


def _needs_mix_head(alpha_mode: str, alpha_components: tuple[str, ...]) -> bool:
    outputs = _mix_output_dim(alpha_mode, alpha_components)
    if alpha_mode == "residual_gate" and "dynamic" in alpha_components:
        return outputs > 0
    return outputs > 1


class ContextualIndirectUtilityNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        hidden_dim_2: int,
        alpha_mode: str,
        alpha_components: tuple[str, ...],
        prior_gate_max: float,
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ):
        super().__init__()
        self.alpha_mode = alpha_mode
        self.alpha_components = alpha_components
        self.prior_gate_max = float(prior_gate_max)
        self.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32).view(1, -1))
        self.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32).view(1, -1))
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim_2),
            nn.ReLU(),
        )
        self.dynamic_head = nn.Linear(hidden_dim_2, output_dim) if "dynamic" in alpha_components else None
        mix_outputs = _mix_output_dim(alpha_mode, alpha_components)
        self.mix_head = (
            nn.Linear(hidden_dim_2, mix_outputs)
            if _needs_mix_head(alpha_mode, alpha_components)
            else None
        )

    def forward(self, x: torch.Tensor, store_mean_prior: torch.Tensor, lag_prior: torch.Tensor) -> torch.Tensor:
        x = (x - self.x_mean) / self.x_std
        h = self.backbone(x)
        return _combine_alpha_components(
            alpha_mode=self.alpha_mode,
            alpha_components=self.alpha_components,
            dynamic_logits=self.dynamic_head(h) if self.dynamic_head is not None else None,
            mix_logits=self.mix_head(h) if self.mix_head is not None else None,
            store_mean_prior=store_mean_prior,
            lag_prior=lag_prior,
            prior_gate_max=self.prior_gate_max,
        )

    def forward_diagnostics(
        self,
        x: torch.Tensor,
        store_mean_prior: torch.Tensor,
        lag_prior: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        """Return alpha components without changing the training forward path.

        This method is intended only for post-estimation diagnostics.  The
        locked paper model uses a dynamic-only output, so in that configuration
        ``final_alpha`` and ``dynamic_alpha`` are identical and mixture
        coefficients are not defined.
        """
        normalized_x = (x - self.x_mean) / self.x_std
        h = self.backbone(normalized_x)
        dynamic_logits = self.dynamic_head(h) if self.dynamic_head is not None else None
        mix_logits = self.mix_head(h) if self.mix_head is not None else None
        final_alpha = _combine_alpha_components(
            alpha_mode=self.alpha_mode,
            alpha_components=self.alpha_components,
            dynamic_logits=dynamic_logits,
            mix_logits=mix_logits,
            store_mean_prior=store_mean_prior,
            lag_prior=lag_prior,
            prior_gate_max=self.prior_gate_max,
        )
        mixture_coefficients = None
        if self.alpha_mode == "mixture" and mix_logits is not None:
            mixture_coefficients = torch.softmax(mix_logits, dim=1)
        return {
            "final_alpha": final_alpha,
            "dynamic_alpha": (
                torch.softmax(dynamic_logits, dim=1) if dynamic_logits is not None else None
            ),
            "store_prior": store_mean_prior / store_mean_prior.sum(dim=1, keepdim=True).clamp_min(1e-8),
            "lag_prior": lag_prior / lag_prior.sum(dim=1, keepdim=True).clamp_min(1e-8),
            "mixture_coefficients": mixture_coefficients,
        }


class TransformerCESNet(nn.Module):
    """Item-token Transformer that parameterizes CES weights.

    The Transformer only replaces the context-to-alpha network. Prices remain
    outside this network and enter through the CES demand formula, so the
    economic counterfactual keeps preferences fixed while varying prices.
    """

    GLOBAL_FEATURES = 5

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        use_cls: bool,
        alpha_mode: str,
        alpha_components: tuple[str, ...],
        prior_gate_max: float,
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ):
        super().__init__()
        item_feature_dim = input_dim - self.GLOBAL_FEATURES
        if item_feature_dim <= 0 or item_feature_dim % output_dim != 0:
            raise ValueError(
                f"TransformerCESNet cannot split {input_dim} features across {output_dim} items."
            )
        if d_model % num_heads != 0:
            raise ValueError("--transformer-d-model must be divisible by --transformer-heads.")

        self.output_dim = output_dim
        self.item_feature_groups = item_feature_dim // output_dim
        self.use_cls = bool(use_cls)
        self.alpha_mode = alpha_mode
        self.alpha_components = alpha_components
        self.prior_gate_max = float(prior_gate_max)
        self.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32).view(1, -1))
        self.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32).view(1, -1))
        token_input_dim = self.item_feature_groups + self.GLOBAL_FEATURES
        self.token_projection = nn.Sequential(
            nn.Linear(token_input_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.item_embedding = nn.Parameter(torch.zeros(1, output_dim, d_model))
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model)) if self.use_cls else None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dynamic_head = nn.Linear(d_model, 1) if "dynamic" in alpha_components else None
        mix_outputs = _mix_output_dim(alpha_mode, alpha_components)
        self.mix_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, mix_outputs))
            if _needs_mix_head(alpha_mode, alpha_components)
            else None
        )

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.x_mean) / self.x_std
        n = self.output_dim
        groups = [x[:, group * n : (group + 1) * n] for group in range(self.item_feature_groups)]
        global_context = x[:, self.item_feature_groups * n :].unsqueeze(1).expand(-1, n, -1)
        item_context = torch.stack(groups, dim=-1)
        return torch.cat([item_context, global_context], dim=-1)

    def forward(self, x: torch.Tensor, store_mean_prior: torch.Tensor, lag_prior: torch.Tensor) -> torch.Tensor:
        tokens = self.token_projection(self._tokens(x)) + self.item_embedding
        if self.use_cls:
            cls = self.cls_embedding.expand(tokens.shape[0], -1, -1)
            encoded_all = self.encoder(torch.cat([cls, tokens], dim=1))
            pooled = encoded_all[:, 0]
            encoded = encoded_all[:, 1:]
        else:
            encoded = self.encoder(tokens)
            pooled = encoded.mean(dim=1)
        return _combine_alpha_components(
            alpha_mode=self.alpha_mode,
            alpha_components=self.alpha_components,
            dynamic_logits=self.dynamic_head(encoded).squeeze(-1) if self.dynamic_head is not None else None,
            mix_logits=self.mix_head(pooled) if self.mix_head is not None else None,
            store_mean_prior=store_mean_prior,
            lag_prior=lag_prior,
            prior_gate_max=self.prior_gate_max,
        )

    def forward_diagnostics(
        self,
        x: torch.Tensor,
        store_mean_prior: torch.Tensor,
        lag_prior: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        """Return post-estimation alpha diagnostics without altering training.

        Attention matrices are deliberately not returned: the economically
        relevant diagnostic is the contextual CES weight vector, not an
        interpretation of attention as a structural substitution elasticity.
        """
        tokens = self.token_projection(self._tokens(x)) + self.item_embedding
        if self.use_cls:
            cls = self.cls_embedding.expand(tokens.shape[0], -1, -1)
            encoded_all = self.encoder(torch.cat([cls, tokens], dim=1))
            pooled = encoded_all[:, 0]
            encoded = encoded_all[:, 1:]
        else:
            encoded = self.encoder(tokens)
            pooled = encoded.mean(dim=1)
        dynamic_logits = (
            self.dynamic_head(encoded).squeeze(-1)
            if self.dynamic_head is not None
            else None
        )
        mix_logits = self.mix_head(pooled) if self.mix_head is not None else None
        final_alpha = _combine_alpha_components(
            alpha_mode=self.alpha_mode,
            alpha_components=self.alpha_components,
            dynamic_logits=dynamic_logits,
            mix_logits=mix_logits,
            store_mean_prior=store_mean_prior,
            lag_prior=lag_prior,
            prior_gate_max=self.prior_gate_max,
        )
        mixture_coefficients = None
        if self.alpha_mode == "mixture" and mix_logits is not None:
            mixture_coefficients = torch.softmax(mix_logits, dim=1)
        return {
            "final_alpha": final_alpha,
            "dynamic_alpha": (
                torch.softmax(dynamic_logits, dim=1) if dynamic_logits is not None else None
            ),
            "store_prior": store_mean_prior / store_mean_prior.sum(dim=1, keepdim=True).clamp_min(1e-8),
            "lag_prior": lag_prior / lag_prior.sum(dim=1, keepdim=True).clamp_min(1e-8),
            "mixture_coefficients": mixture_coefficients,
        }


def create_model(X_train: np.ndarray, output_dim: int, args, device: torch.device) -> nn.Module:
    x_mean = X_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_std = X_train.std(axis=0, dtype=np.float64).astype(np.float32)
    x_std[x_std < 1e-6] = 1.0
    backbone = getattr(args, "backbone", "transformer")
    alpha_components = parse_alpha_components(getattr(args, "alpha_components", "dynamic"))
    prior_gate_max = float(getattr(args, "prior_gate_max", 1.0))
    prior_gate_init = float(getattr(args, "prior_gate_init", 0.02))
    if prior_gate_max <= 0:
        raise ValueError("--prior-gate-max must be positive.")
    if prior_gate_init < 0 or prior_gate_init > prior_gate_max:
        raise ValueError("--prior-gate-init must be in [0, prior-gate-max].")
    if backbone == "transformer":
        model = TransformerCESNet(
            input_dim=X_train.shape[1],
            output_dim=output_dim,
            d_model=args.transformer_d_model,
            num_heads=args.transformer_heads,
            num_layers=args.transformer_layers,
            ff_dim=args.transformer_ff_dim,
            dropout=args.transformer_dropout,
            use_cls=args.transformer_use_cls,
            alpha_mode=args.alpha_mode,
            alpha_components=alpha_components,
            prior_gate_max=prior_gate_max,
            x_mean=x_mean,
            x_std=x_std,
        ).to(device)
    else:
        model = ContextualIndirectUtilityNet(
            input_dim=X_train.shape[1],
            output_dim=output_dim,
            hidden_dim=args.hidden_dim,
            hidden_dim_2=args.hidden_dim_2,
            alpha_mode=args.alpha_mode,
            alpha_components=alpha_components,
            prior_gate_max=prior_gate_max,
            x_mean=x_mean,
            x_std=x_std,
        ).to(device)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    if isinstance(model, TransformerCESNet):
        nn.init.normal_(model.item_embedding, mean=0.0, std=0.02)
        if model.cls_embedding is not None:
            nn.init.normal_(model.cls_embedding, mean=0.0, std=0.02)
        if model.alpha_mode == "residual_logit" and model.dynamic_head is not None:
            nn.init.zeros_(model.dynamic_head.weight)
            nn.init.zeros_(model.dynamic_head.bias)
    elif (
        isinstance(model, ContextualIndirectUtilityNet)
        and model.alpha_mode == "residual_logit"
        and model.dynamic_head is not None
    ):
        nn.init.zeros_(model.dynamic_head.weight)
        nn.init.zeros_(model.dynamic_head.bias)
    if (
        model.alpha_mode == "residual_gate"
        and "dynamic" in model.alpha_components
        and model.mix_head is not None
    ):
        fraction = np.clip(prior_gate_init / prior_gate_max, 1e-6, 1.0 - 1e-6)
        gate_bias = float(np.log(fraction / (1.0 - fraction)))
        gate_layer = model.mix_head[-1] if isinstance(model.mix_head, nn.Sequential) else model.mix_head
        nn.init.constant_(gate_layer.bias, gate_bias)
    return model


def build_optimizer_and_scheduler(model: nn.Module, args, steps_per_epoch: int):
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, int(args.epochs) * max(1, steps_per_epoch))
    warmup_steps = int(round(total_steps * max(0.0, args.warmup_fraction)))
    if warmup_steps <= 0:
        return optimizer, None

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-8, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_dataset_tensors(arrays: RealModelArrays, df: pd.DataFrame, device: torch.device) -> tuple[torch.Tensor, ...]:
    X = torch.tensor(df[arrays.feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    share = torch.tensor(df[arrays.share_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    qty = torch.tensor(df[arrays.qty_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    price = torch.tensor(df[arrays.price_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    expenditure = torch.tensor(df["category_expenditure"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    customer_count = torch.tensor(df["customer_count_filled"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    lag_prior = torch.tensor(df[arrays.lag_share_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    store_mean_prior = torch.tensor(df[arrays.store_mean_cols].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)
    return X, share, qty, price, expenditure, customer_count, lag_prior, store_mean_prior


def ces_share_from_alpha(alpha: torch.Tensor, price: torch.Tensor, sigma: float) -> torch.Tensor:
    numerator = alpha * torch.pow(price.clamp_min(1e-6), 1.0 - sigma)
    denominator = numerator.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return numerator / denominator


def indirect_utility_and_roy(
    model: nn.Module,
    X: torch.Tensor,
    price: torch.Tensor,
    expenditure: torch.Tensor,
    customer_count: torch.Tensor,
    lag_prior: torch.Tensor,
    store_mean_prior: torch.Tensor,
    sigma: float,
) -> dict:
    alpha = model(X, store_mean_prior, lag_prior)
    share_hat = ces_share_from_alpha(alpha, price, sigma)
    safe_exp = expenditure.clamp_min(1e-6)
    safe_price = price.clamp_min(1e-6)

    price_index = torch.pow(
        torch.sum(alpha * torch.pow(safe_price, 1.0 - sigma), dim=1).clamp_min(1e-8),
        1.0 / (1.0 - sigma),
    )
    utility = torch.log(safe_exp) - torch.log(price_index)

    grad_x = 1.0 / safe_exp.unsqueeze(1)
    grad_p = -share_hat / safe_price
    q_store_hat = share_hat * safe_exp.unsqueeze(1) / safe_price
    q_pc_hat = q_store_hat / customer_count.unsqueeze(1).clamp_min(1e-6)
    sales_hat = q_store_hat * safe_price
    sales_sum_hat = sales_hat.sum(dim=1)

    return {
        "utility": utility,
        "alpha": alpha,
        "share_hat": share_hat,
        "grad_p": grad_p,
        "grad_x": grad_x,
        "q_raw": q_pc_hat,
        "q_pc_hat": q_pc_hat,
        "q_store_hat": q_store_hat,
        "sales_sum_hat": sales_sum_hat,
    }


def evaluate_dataset(
    model: nn.Module,
    dataset_tensors: tuple[torch.Tensor, ...],
    sigma: float,
    batch_size: int,
) -> tuple[dict, pd.DataFrame]:
    X, share_true, qty_true, price_true, expenditure_true, customer_count, lag_prior, store_mean_prior = dataset_tensors
    share_pred_chunks = []
    qty_pred_chunks = []
    share_true_chunks = []
    qty_true_chunks = []
    expenditure_chunks = []
    utility_chunks = []

    model.eval()
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            end = min(start + batch_size, X.shape[0])
            outputs = indirect_utility_and_roy(
                model=model,
                X=X[start:end],
                price=price_true[start:end],
                expenditure=expenditure_true[start:end],
                customer_count=customer_count[start:end],
                lag_prior=lag_prior[start:end],
                store_mean_prior=store_mean_prior[start:end],
                sigma=sigma,
            )
            share_pred_chunks.append(outputs["share_hat"].cpu().numpy())
            qty_pred_chunks.append(outputs["q_store_hat"].cpu().numpy())
            share_true_chunks.append(share_true[start:end].cpu().numpy())
            qty_true_chunks.append(qty_true[start:end].cpu().numpy())
            expenditure_chunks.append(expenditure_true[start:end].cpu().numpy())
            utility_chunks.append(outputs["utility"].cpu().numpy())

    share_pred = np.concatenate(share_pred_chunks, axis=0)
    qty_pred = np.concatenate(qty_pred_chunks, axis=0)
    share_true_np = np.concatenate(share_true_chunks, axis=0)
    qty_true_np = np.concatenate(qty_true_chunks, axis=0)
    expenditure_np = np.concatenate(expenditure_chunks, axis=0)
    utility_np = np.concatenate(utility_chunks, axis=0)

    pred_df = pd.DataFrame(
        {
            "pred_top1_item": np.argmax(share_pred, axis=1),
            "actual_top1_item": np.argmax(share_true_np, axis=1),
            "utility_pred": utility_np,
            "expenditure": expenditure_np,
        }
    )
    for idx in range(share_pred.shape[1]):
        suffix = f"{idx + 1:02d}"
        pred_df[f"pred_share_{suffix}"] = share_pred[:, idx]
        pred_df[f"actual_share_{suffix}"] = share_true_np[:, idx]
        pred_df[f"pred_qty_{suffix}"] = qty_pred[:, idx]
        pred_df[f"actual_qty_{suffix}"] = qty_true_np[:, idx]
    metrics = metrics_from_prediction_frame(pred_df, share_pred.shape[1])
    return metrics, pred_df


def metrics_from_prediction_frame(pred_df: pd.DataFrame, item_count: int) -> dict:
    pred_share_cols = [f"pred_share_{idx:02d}" for idx in range(1, item_count + 1)]
    actual_share_cols = [f"actual_share_{idx:02d}" for idx in range(1, item_count + 1)]
    pred_qty_cols = [f"pred_qty_{idx:02d}" for idx in range(1, item_count + 1)]
    actual_qty_cols = [f"actual_qty_{idx:02d}" for idx in range(1, item_count + 1)]
    metrics = compute_metrics(
        y_share_true=pred_df[actual_share_cols].to_numpy(dtype=np.float64),
        y_share_pred=pred_df[pred_share_cols].to_numpy(dtype=np.float64),
        y_qty_true=pred_df[actual_qty_cols].to_numpy(dtype=np.float64),
        y_qty_pred=pred_df[pred_qty_cols].to_numpy(dtype=np.float64),
        expenditure=pred_df["expenditure"].to_numpy(dtype=np.float64),
    )
    metrics.update(
        {
            "price_mono_violation_rate": 0.0,
            "exp_mono_violation_rate": 0.0,
            "budget_rel_error": 0.0,
            "negative_raw_rate": 0.0,
            "homogeneity_error": 0.0,
            "utility_mean": float(pred_df["utility_pred"].mean()),
            "utility_std": float(pred_df["utility_pred"].std(ddof=0)),
        }
    )
    return metrics


def evaluate_test_block(
    model: nn.Module,
    arrays: RealModelArrays,
    test_df: pd.DataFrame,
    sigma: float,
    batch_size: int,
    device: torch.device,
    lag_mode: str,
) -> tuple[dict, pd.DataFrame]:
    test_df = test_df.sort_values(["week", "store"]).copy()
    item_count = len(arrays.share_cols)
    if lag_mode == "observed":
        metrics, pred_df = evaluate_dataset(
            model,
            build_dataset_tensors(arrays, test_df, device),
            sigma,
            batch_size,
        )
        pred_df.insert(0, "week", test_df["week"].to_numpy())
        pred_df.insert(0, "store", test_df["store"].to_numpy())
        return metrics, compact_prediction_frame(pred_df)
    if arrays.history_share_cols:
        raise ValueError(
            "Recursive test evaluation currently supports the locked model without --history-features. "
            "Use --test-lag-mode observed only for a clearly labeled online history-feature diagnostic."
        )

    previous_predictions: dict[object, np.ndarray] = {}
    prediction_frames = []
    for week in sorted(test_df["week"].unique()):
        week_df = test_df.loc[test_df["week"] == week].copy()
        if previous_predictions:
            for idx, lag_col in enumerate(arrays.lag_share_cols):
                recursive_values = week_df["store"].map(
                    lambda store: previous_predictions.get(store, np.array([]))[idx]
                    if store in previous_predictions
                    else np.nan
                )
                week_df[lag_col] = recursive_values.fillna(week_df[lag_col])

        _week_metrics, week_pred = evaluate_dataset(
            model,
            build_dataset_tensors(arrays, week_df, device),
            sigma,
            batch_size,
        )
        week_pred.insert(0, "week", week_df["week"].to_numpy())
        week_pred.insert(0, "store", week_df["store"].to_numpy())
        pred_share_cols = [f"pred_share_{idx:02d}" for idx in range(1, item_count + 1)]
        for store, values in zip(
            week_df["store"].to_numpy(),
            week_pred[pred_share_cols].to_numpy(dtype=np.float64),
        ):
            previous_predictions[store] = values
        prediction_frames.append(week_pred)

    pred_df = pd.concat(prediction_frames, ignore_index=True)
    metrics = metrics_from_prediction_frame(pred_df, item_count)
    return metrics, compact_prediction_frame(pred_df)


def compact_prediction_frame(pred_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in ["store", "week", "pred_top1_item", "actual_top1_item", "utility_pred"]
        if column in pred_df.columns
    ]
    return pred_df[columns].copy()


def build_markdown(summary_df: pd.DataFrame, output_dir: Path) -> str:
    row = summary_df.iloc[0]
    lines = [
        "# Neural-CES 真实数据实验报告",
        "",
        f"- 运行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 输出目录：`{output_dir}`",
        f"- 平均最优 sigma：`{row['sigma']:.4f}`",
        f"- Backbone：`{row.get('backbone', 'mlp')}`",
        "- 目标：从可观测上下文学习 CES 权重，再由同一结构恢复需求、效用和 COLI。",
        "",
        "## 测试集平均结果",
        "",
        "| 模型 | share_rmse | qty_wape | top1_acc | price_mono_violation | exp_mono_violation | budget_rel_error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {row['model']} | {row['test_share_rmse']:.4f} | {row['test_qty_wape']:.4f} | "
            f"{row['test_top1_accuracy']:.4f} | {row['test_price_mono_violation_rate']:.4f} | "
            f"{row['test_exp_mono_violation_rate']:.4f} | {row['test_budget_rel_error']:.4f} |"
        ),
        "",
        "## 解读",
        "",
        "- 神经网络只负责把上下文映射为 CES 权重；价格响应、需求、效用和 COLI 由 CES 结构给出。",
        "- 当前实现把上下文信息映射为价格指数参数，因此价格单调性、支出单调性、预算一致性和零次齐次性都由结构直接保证。",
        "- 如果这条线稳定，就可以作为真实数据上“效用模型先行”的主版本，而不只是 share predictor。",
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    sigma_grid = parse_sigma_grid(args.sigma_grid)
    alpha_components = parse_alpha_components(args.alpha_components)
    alpha_components_text = ",".join(alpha_components)
    set_seed(args.seed)
    device = get_device(args.device)
    runtime = configure_torch_runtime(args, device)

    arrays = build_real_model_arrays(
        args.panel_path,
        history_features=args.history_features,
        include_lag_context=not args.exclude_lag_context,
        include_store_context=not args.exclude_store_context,
    )
    splits = json.loads(Path(args.splits_path).read_text(encoding="utf-8"))
    if args.max_windows > 0:
        splits = splits[: args.max_windows]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_root)
        if args.output_root
        else REAL_EXPERIMENT_OUTPUTS_DIR
        / (
            f"dominicks_cereal_cesformer_{run_id}"
            if args.backbone == "transformer"
            else f"dominicks_cereal_mlp_ces_{run_id}"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    model_config = {
        "backbone": args.backbone,
        "hidden_dim": args.hidden_dim,
        "hidden_dim_2": args.hidden_dim_2,
        "transformer_d_model": args.transformer_d_model,
        "transformer_heads": args.transformer_heads,
        "transformer_layers": args.transformer_layers,
        "transformer_ff_dim": args.transformer_ff_dim,
        "transformer_dropout": args.transformer_dropout,
        "transformer_use_cls": args.transformer_use_cls,
        "alpha_mode": args.alpha_mode,
        "alpha_components": list(alpha_components),
        "prior_gate_max": args.prior_gate_max,
        "prior_gate_init": args.prior_gate_init,
        "sigma_grid": sigma_grid,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "warmup_fraction": args.warmup_fraction,
        "grad_clip": args.grad_clip,
        "patience": args.patience,
        "min_epochs": args.min_epochs,
        "causal_context": True,
        "history_features": args.history_features,
        "test_lag_mode": args.test_lag_mode,
        "include_lag_context": not args.exclude_lag_context,
        "include_store_context": not args.exclude_store_context,
        "seed": args.seed,
    }
    (output_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    print(
        f"[Runtime] device={runtime['device']} | torch_threads={runtime['torch_num_threads']} | "
        f"interop_threads={runtime['torch_num_interop_threads']} | num_workers={runtime['num_workers']}"
    )

    window_rows = []
    prediction_frames = []

    for split in splits:
        context_panel = apply_causal_context(arrays, split)
        train_df = context_panel.loc[context_panel["week"].isin(split["train_weeks"])].copy()
        val_df = context_panel.loc[context_panel["week"].isin(split["val_weeks"])].copy()
        test_df = context_panel.loc[context_panel["week"].isin(split["test_weeks"])].copy()

        train_tensors = build_dataset_tensors(arrays, train_df, device)
        val_tensors = build_dataset_tensors(arrays, val_df, device)
        test_tensors = build_dataset_tensors(arrays, test_df, device)
        train_loader = DataLoader(
            TensorDataset(*train_tensors),
            batch_size=args.batch_size,
            shuffle=True,
            **dataloader_kwargs(args, device),
        )

        best_sigma = None
        best_val_rmse = None
        best_epoch = None
        best_state = None
        best_model = None

        for sigma in sigma_grid:
            model = create_model(train_df[arrays.feature_cols].to_numpy(dtype=np.float32), len(arrays.share_cols), args, device)
            optimizer, scheduler = build_optimizer_and_scheduler(model, args, len(train_loader))
            local_best_val = None
            local_best_epoch = None
            local_best_state = None
            epochs_without_improvement = 0

            for epoch in range(args.epochs):
                model.train()
                for batch in train_loader:
                    batch_x, batch_share, _, batch_price, batch_exp, batch_customer, batch_lag, batch_store = batch
                    optimizer.zero_grad()
                    outputs = indirect_utility_and_roy(
                        model=model,
                        X=batch_x,
                        price=batch_price,
                        expenditure=batch_exp,
                        customer_count=batch_customer,
                        lag_prior=batch_lag,
                        store_mean_prior=batch_store,
                        sigma=sigma,
                    )
                    loss = torch.mean((outputs["share_hat"] - batch_share) ** 2)
                    # A single fixed-prior diagnostic (store-only or lag-only)
                    # has no trainable path to alpha. It is still a valid CES
                    # benchmark, so evaluate it without forcing a backward pass.
                    if loss.requires_grad:
                        loss.backward()
                        if args.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()

                val_metrics, _ = evaluate_dataset(model, val_tensors, sigma, args.batch_size)
                if local_best_val is None or val_metrics["share_rmse"] < local_best_val:
                    local_best_val = val_metrics["share_rmse"]
                    local_best_epoch = epoch + 1
                    local_best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if (
                    args.patience > 0
                    and epoch + 1 >= args.min_epochs
                    and epochs_without_improvement >= args.patience
                ):
                    break

            if best_val_rmse is None or local_best_val < best_val_rmse:
                best_val_rmse = local_best_val
                best_sigma = sigma
                best_epoch = local_best_epoch
                best_state = local_best_state
                best_model = model

        best_model.load_state_dict(best_state)
        train_metrics, _ = evaluate_dataset(best_model, train_tensors, best_sigma, args.batch_size)
        val_metrics, _ = evaluate_dataset(best_model, val_tensors, best_sigma, args.batch_size)
        test_metrics, pred_df = evaluate_test_block(
            best_model,
            arrays,
            test_df,
            best_sigma,
            args.batch_size,
            device,
            args.test_lag_mode,
        )

        model_name = "cesformer" if args.backbone == "transformer" else "mlp_ces"
        row = {
            "window_idx": split["window_idx"],
            "model": model_name,
            "backbone": args.backbone,
            "alpha_components": alpha_components_text,
            "sigma": best_sigma,
            "best_epoch": best_epoch,
            "test_lag_mode": args.test_lag_mode,
            "parameter_count": sum(parameter.numel() for parameter in best_model.parameters()),
        }
        for prefix, metric_dict in [("train", train_metrics), ("val", val_metrics), ("test", test_metrics)]:
            for metric_name, metric_value in metric_dict.items():
                row[f"{prefix}_{metric_name}"] = metric_value
        window_rows.append(row)

        pred_df["window_idx"] = split["window_idx"]
        pred_df["sigma"] = best_sigma
        prediction_frames.append(pred_df)

        pd.DataFrame(window_rows).to_csv(output_dir / "window_level_results_partial.csv", index=False)
        pd.concat(prediction_frames, ignore_index=True).to_csv(output_dir / "test_predictions_partial.csv", index=False)

        print(
            f"[Window {split['window_idx']:02d}] "
            f"sigma={best_sigma:.2f} | best_epoch={best_epoch} | val_share_rmse={best_val_rmse:.4f} | "
            f"test_share_rmse={test_metrics['share_rmse']:.4f}"
        )

    window_df = pd.DataFrame(window_rows)
    summary = {
        "model": "cesformer" if args.backbone == "transformer" else "mlp_ces",
        "backbone": args.backbone,
        "alpha_components": alpha_components_text,
    }
    for column in window_df.columns:
        if column not in {"window_idx", "model", "backbone", "alpha_components"}:
            summary[column] = float(window_df[column].mean())
    summary_df = pd.DataFrame([summary])

    window_df.to_csv(output_dir / "window_level_results.csv", index=False)
    summary_df.to_csv(output_dir / "model_summary.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "report.md").write_text(build_markdown(summary_df, output_dir), encoding="utf-8")

    print(f"[Saved] {output_dir}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
