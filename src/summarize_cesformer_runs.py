"""Aggregate isolated CESFormer and matched MLP-CES experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize a CESFormer experiment output directory.")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def seed_from_name(path: Path) -> int:
    text = path.name
    return int(text.split("seed")[-1])


def aggregate_numeric(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    numeric = [column for column in df.select_dtypes(include="number").columns if column not in group_cols + ["seed"]]
    grouped = df.groupby(group_cols, dropna=False)[numeric].agg(["mean", "std", "count"]).reset_index()
    grouped.columns = [
        column if isinstance(column, str) else "_".join(value for value in column if value)
        for column in grouped.columns
    ]
    return grouped


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    synthetic_rows = []
    synthetic_paths = list(run_dir.glob("synthetic/recovery_summary.csv")) + list(
        run_dir.glob("synthetic_seed*/recovery_summary.csv")
    )
    for path in sorted(synthetic_paths):
        df = pd.read_csv(path)
        df["seed"] = 1234 if path.parent.name == "synthetic" else seed_from_name(path.parent)
        synthetic_rows.append(df)
    if synthetic_rows:
        synthetic = pd.concat(synthetic_rows, ignore_index=True)
        synthetic.to_csv(metrics_dir / "synthetic_all_seeds.csv", index=False)
        aggregate_numeric(synthetic, ["family", "utility_type", "substitutability", "estimator"]).to_csv(
            metrics_dir / "synthetic_summary.csv", index=False
        )

    demand_rows = []
    demand_paths = list(run_dir.glob("transformer_*/model_summary.csv"))
    for path in sorted(demand_paths):
        df = pd.read_csv(path)
        name = path.parent.name
        suffix = name.removeprefix("transformer_")
        if "_seed" in suffix:
            category, seed_text = suffix.rsplit("_seed", 1)
            seed = int(seed_text)
        else:
            category, seed = suffix, 1234
        df["category"] = category
        df["seed"] = seed
        demand_rows.append(df)
    if demand_rows:
        demand = pd.concat(demand_rows, ignore_index=True)
        demand.to_csv(metrics_dir / "real_demand_all_seeds.csv", index=False)
        aggregate_numeric(demand, ["category", "model", "backbone"]).to_csv(
            metrics_dir / "real_demand_summary.csv", index=False
        )

    mlp_rows = []
    for path in sorted(run_dir.glob("mlp_*/model_summary.csv")):
        df = pd.read_csv(path)
        suffix = path.parent.name.removeprefix("mlp_")
        if "_seed" in suffix:
            category, seed_text = suffix.rsplit("_seed", 1)
            seed = int(seed_text)
        else:
            category, seed = suffix, 1234
        df["category"] = category
        df["seed"] = seed
        mlp_rows.append(df)
    if mlp_rows:
        mlp = pd.concat(mlp_rows, ignore_index=True)
        mlp.to_csv(metrics_dir / "mlp_demand_all_seeds.csv", index=False)
        aggregate_numeric(mlp, ["category", "model", "backbone"]).to_csv(
            metrics_dir / "mlp_demand_summary.csv", index=False
        )

    if demand_rows and mlp_rows:
        t_arch = demand.groupby("category")["test_share_rmse"].agg(["mean", "std", "count"]).rename(
            columns={"mean": "cesformer_mean", "std": "cesformer_std", "count": "cesformer_seeds"}
        )
        m_arch = mlp.groupby("category")["test_share_rmse"].agg(["mean", "std", "count"]).rename(
            columns={"mean": "mlp_mean", "std": "mlp_std", "count": "mlp_seeds"}
        )
        architecture = t_arch.join(m_arch, how="inner").reset_index()
        architecture["cesformer_relative_gain_pct"] = 100.0 * (
            architecture["mlp_mean"] - architecture["cesformer_mean"]
        ) / architecture["mlp_mean"]
        architecture.to_csv(metrics_dir / "demand_category_comparison.csv", index=False)

    coli_rows = []
    for path in sorted(run_dir.glob("coli_*/coli_fixed_base_summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["category"] = path.parent.name.removeprefix("coli_")
        row["seed"] = 1234
        coli_rows.append(row)
    if coli_rows:
        coli = pd.DataFrame(coli_rows)
        coli.to_csv(metrics_dir / "coli_all_seeds.csv", index=False)
        aggregate_numeric(coli, ["category", "model", "backbone"]).to_csv(
            metrics_dir / "coli_summary.csv", index=False
        )

    base_rows = []
    for path in sorted(run_dir.glob("base_sensitivity/cereal_base*/coli_fixed_base_summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["base_label"] = str(row.get("base_week", path.parent.name.removeprefix("cereal_base")))
        base_rows.append(row)
    if base_rows:
        pd.DataFrame(base_rows).sort_values("base_week").to_csv(
            metrics_dir / "base_period_sensitivity.csv", index=False
        )

    comparison_rows = []
    categories = sorted(
        {path.parent.name.removeprefix("transformer_") for path in run_dir.glob("transformer_*/model_summary.csv")
         if "_seed" not in path.parent.name}
    )
    for category in categories:
        transformer_path = run_dir / f"transformer_{category}" / "model_summary.csv"
        if transformer_path.exists():
            row = pd.read_csv(transformer_path).iloc[0]
            comparison_rows.append({"category": category, "model": "CESFormer", "share_rmse": row["test_share_rmse"]})
        mlp_path = run_dir / f"mlp_{category}" / "model_summary.csv"
        if mlp_path.exists():
            row = pd.read_csv(mlp_path).iloc[0]
            comparison_rows.append({"category": category, "model": "MLP-CES", "share_rmse": row["test_share_rmse"]})
        baseline_path = run_dir / f"baselines_{category}" / "model_summary.csv"
        if baseline_path.exists():
            baseline = pd.read_csv(baseline_path)
            baseline = baseline[baseline["dataset"] == "test"]
            if not baseline.empty:
                row = baseline.loc[baseline["share_rmse"].idxmin()]
                comparison_rows.append({
                    "category": category,
                    "model": f"Best simple ({row['model']})",
                    "share_rmse": row["share_rmse"],
                })
        aids_path = run_dir / f"aids_{category}" / "model_summary.csv"
        if aids_path.exists():
            aids = pd.read_csv(aids_path)
            row = aids.iloc[0]
            comparison_rows.append({"category": category, "model": "FW-LA-AIDS", "share_rmse": row["share_rmse"]})
    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(metrics_dir / "demand_baseline_comparison.csv", index=False)

    print(f"[Saved] {metrics_dir}")


if __name__ == "__main__":
    main()
