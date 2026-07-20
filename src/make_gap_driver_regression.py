"""Gap-driver regressions for real-data COLI results.

This script reads fixed-base COLI series for the processed Dominick's categories
and estimates simple pre-specified regressions of index gaps on relative price
dispersion. It intentionally uses only NumPy/Pandas so it does not add a
statsmodels dependency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import REPO_ROOT


CATEGORY_DIRS = {
    "Cereal": "coli_cereal",
    "Soft drinks": "coli_sdr",
    "Salty snacks": "coli_sna",
}

CATEGORY_LABELS = {
    "analgesics": "Analgesics", "beer": "Beer",
    "bottled_juices": "Bottled juices", "cheeses": "Cheeses",
    "cigarettes": "Cigarettes", "cookies": "Cookies",
    "front_end_candies": "Front-end candies", "frozen_entrees": "Frozen entrees",
    "cereal": "Cereal", "sdr": "Soft drinks", "sna": "Salty snacks",
    "laundry": "Laundry detergents", "dish": "Dish detergent",
    "fabric": "Fabric softeners", "oatmeal": "Oatmeal", "soup": "Canned soup",
    "crackers": "Crackers", "frozen_dinners": "Frozen dinners",
    "frozen_juices": "Frozen juices", "grooming": "Grooming products",
    "bath": "Bath soap", "paper_towels": "Paper towels",
    "shampoos": "Shampoos", "soaps": "Soaps",
    "toothbrushes": "Toothbrushes", "canned_tuna": "Canned tuna",
    "toothpastes": "Toothpastes", "bathroom_tissues": "Bathroom tissues",
}


def discover_category_dirs(run_dir: Path) -> dict[str, str]:
    discovered = {}
    for path in sorted(run_dir.glob("coli_*/coli_fixed_base_series.csv")):
        key = path.parent.name.removeprefix("coli_")
        discovered[CATEGORY_LABELS.get(key, key.replace("_", " ").title())] = path.parent.name
    return discovered or CATEGORY_DIRS


def ols_hc1(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (resid ** 2)[:, None])
    k = X.shape[1]
    vcov = (n / max(1, n - k)) * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(vcov))
    yhat = X @ beta
    tss = float(np.sum((y - y.mean()) ** 2))
    rss = float(np.sum((y - yhat) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else np.nan
    return {
        "n": int(n),
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "intercept_se_hc1": float(se[0]),
        "slope_se_hc1": float(se[1]),
        "slope_t_hc1": float(beta[1] / se[1]) if se[1] > 0 else np.nan,
        "r2": float(r2),
    }


def build_rows(run_dir: Path) -> pd.DataFrame:
    rows = []
    category_dirs = discover_category_dirs(run_dir)
    for category, subdir in category_dirs.items():
        path = run_dir / subdir / "coli_fixed_base_series.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path).dropna(subset=["price_dispersion", "behavior_adjusted", "laspeyres"])
        gap = df["behavior_adjusted"] - df["laspeyres"]
        for outcome_name, outcome in [
            ("abs_gap_vs_laspeyres", gap.abs()),
            ("signed_gap_vs_laspeyres", gap),
        ]:
            result = ols_hc1(outcome.to_numpy(), df["price_dispersion"].to_numpy())
            result.update(
                {
                    "category": category,
                    "outcome": outcome_name,
                    "mean_outcome": float(np.mean(outcome)),
                    "mean_price_dispersion": float(df["price_dispersion"].mean()),
                }
            )
            rows.append(result)

    # Pooled regression with category fixed effects for absolute gap.
    pooled_parts = []
    for category, subdir in category_dirs.items():
        path = run_dir / subdir / "coli_fixed_base_series.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path).dropna(subset=["price_dispersion", "behavior_adjusted", "laspeyres"])
        df = df.copy()
        df["category"] = category
        df["abs_gap_vs_laspeyres"] = (df["behavior_adjusted"] - df["laspeyres"]).abs()
        pooled_parts.append(df)
    if pooled_parts:
        pooled = pd.concat(pooled_parts, ignore_index=True)
        y = pooled["abs_gap_vs_laspeyres"].to_numpy(dtype=np.float64)
        disp = pooled["price_dispersion"].to_numpy(dtype=np.float64)
        dummies = pd.get_dummies(pooled["category"], drop_first=True, dtype=float).to_numpy()
        X = np.column_stack([np.ones(len(pooled)), disp, dummies])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        xtx_inv = np.linalg.inv(X.T @ X)
        meat = X.T @ (X * (resid ** 2)[:, None])
        n, k = X.shape
        vcov = (n / max(1, n - k)) * xtx_inv @ meat @ xtx_inv
        se = np.sqrt(np.diag(vcov))
        rows.append(
            {
                "category": "Pooled + category FE",
                "outcome": "abs_gap_vs_laspeyres",
                "n": int(n),
                "intercept": float(beta[0]),
                "slope": float(beta[1]),
                "intercept_se_hc1": float(se[0]),
                "slope_se_hc1": float(se[1]),
                "slope_t_hc1": float(beta[1] / se[1]) if se[1] > 0 else np.nan,
                "r2": float(1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
                "mean_outcome": float(y.mean()),
                "mean_price_dispersion": float(disp.mean()),
            }
        )
    return pd.DataFrame(rows)


def write_latex(df: pd.DataFrame, out_path: Path) -> None:
    show = df[df["outcome"] == "abs_gap_vs_laspeyres"].copy()
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Gap-driver regressions. Outcome is $|$ours $-$ Laspeyres$|$;",
        r"  standard errors are HC1 robust.}",
        r"  \label{tab:gap-regression}",
        r"  \small",
        r"  \resizebox{\columnwidth}{!}{%",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Sample & slope on dispersion & robust s.e. & $R^2$ & weeks \\",
        r"    \midrule",
    ]
    for _, r in show.iterrows():
        lines.append(
            f"    {r['category']} & {r['slope']:.3f} & {r['slope_se_hc1']:.3f} & "
            f"{r['r2']:.2f} & {int(r['n'])} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(REPO_ROOT / "results/reproduction/full"))
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    df = build_rows(run_dir)
    metrics_path = run_dir / "metrics" / "gap_driver_regression.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metrics_path, index=False)
    print(f"[saved] {metrics_path}")
    write_latex(df, run_dir / "tables" / "tab_gap_driver_regression.tex")


if __name__ == "__main__":
    main()
