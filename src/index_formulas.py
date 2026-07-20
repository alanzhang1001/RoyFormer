"""Conventional price-index formulas on a category--store--week panel.

Given a panel with per-item price/quantity columns (``item_XX_price`` and
``item_XX_qty``), compute standard index-number formulas relative to a chosen
base period, aggregated to the category level.

All indices are computed on category-level average prices and quantities per
week (averaged across stores), so a single index series per category results.
These are the conventional references the behavior-adjusted COLI is compared
against; they take no model and follow only from observed prices and quantities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def item_price_qty_columns(panel: pd.DataFrame) -> tuple[list[str], list[str]]:
    price_cols = sorted(c for c in panel.columns if c.endswith("_price") and c.startswith("item_"))
    qty_cols = sorted(c for c in panel.columns if c.endswith("_qty") and c.startswith("item_"))
    return price_cols, qty_cols


def weekly_price_qty(panel: pd.DataFrame) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    """Average price and total quantity per week across stores.

    Returns (weeks, P, Q) where P[t, i], Q[t, i] are the week-t price and
    quantity of item i. Price is a store-average; quantity is a store-sum so that
    expenditure shares match category totals.
    """
    price_cols, qty_cols = item_price_qty_columns(panel)
    grp = panel.groupby("week")
    P = grp[price_cols].mean().to_numpy(dtype=np.float64)
    Q = grp[qty_cols].sum().to_numpy(dtype=np.float64)
    weeks = grp[price_cols].mean().index
    # Guard against nonpositive prices/quantities.
    P = np.clip(P, 1e-8, None)
    Q = np.clip(Q, 0.0, None)
    return weeks, P, Q


def _expenditure_shares(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    exp = P * Q
    total = exp.sum(axis=1, keepdims=True)
    total = np.clip(total, 1e-12, None)
    return exp / total


def laspeyres(P: np.ndarray, Q: np.ndarray, base: int) -> np.ndarray:
    p0, q0 = P[base], Q[base]
    denom = np.dot(p0, q0)
    return (P @ q0) / max(denom, 1e-12)


def paasche(P: np.ndarray, Q: np.ndarray, base: int) -> np.ndarray:
    p0 = P[base]
    num = np.sum(P * Q, axis=1)
    denom = np.sum(p0[None, :] * Q, axis=1)
    return num / np.clip(denom, 1e-12, None)


def fisher(P: np.ndarray, Q: np.ndarray, base: int) -> np.ndarray:
    return np.sqrt(laspeyres(P, Q, base) * paasche(P, Q, base))


def tornqvist(P: np.ndarray, Q: np.ndarray, base: int) -> np.ndarray:
    """Tornqvist index: log index is a share-weighted average of log price ratios,
    with weights the average of base- and current-period expenditure shares."""
    S = _expenditure_shares(P, Q)
    s0 = S[base]
    p0 = P[base]
    log_ratio = np.log(np.clip(P / p0[None, :], 1e-12, None))
    w = 0.5 * (S + s0[None, :])
    log_index = np.sum(w * log_ratio, axis=1)
    return np.exp(log_index)


def all_conventional_indices(panel: pd.DataFrame, base_week: int | None = None) -> pd.DataFrame:
    """Return a tidy frame with one row per week and columns for each index.

    base_week: the week value used as the base period. If None, the earliest
    week in the panel is used.
    """
    weeks, P, Q = weekly_price_qty(panel)
    week_list = list(weeks)
    if base_week is None:
        base = 0
    else:
        base = week_list.index(base_week)
    out = pd.DataFrame({"week": week_list})
    out["laspeyres"] = laspeyres(P, Q, base)
    out["paasche"] = paasche(P, Q, base)
    out["fisher"] = fisher(P, Q, base)
    out["tornqvist"] = tornqvist(P, Q, base)
    out["base_week"] = week_list[base]
    return out


__all__ = [
    "item_price_qty_columns",
    "weekly_price_qty",
    "laspeyres",
    "paasche",
    "fisher",
    "tornqvist",
    "all_conventional_indices",
]
