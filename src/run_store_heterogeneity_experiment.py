"""Launch and summarize Store Heterogeneity and Cost-of-Living Measurement.

This is a descriptive store-market analysis.  Income is used only to form
fixed post-estimation groups.  The experiment preserves the locked CESFormer
model, chronological splits, validation-only sigma selection, and three seeds.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import shlex
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _paths import RAW_DIR, REPO_ROOT, RESULTS_DIR, SRC_DIR
from category_config import CATEGORIES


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


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default=str(RESULTS_DIR / "scientific_finding"),
    )
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--seeds", default="1234,2027,3407")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--base-week-offsets", default="0,-4,-8")
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--placebo-reps", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=20260725)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use cereal, beer, laundry; seed 1234; and one window unless explicitly overridden.",
    )
    return parser.parse_args()


def parse_devices(text: str) -> list[str]:
    devices = []
    for value in parse_csv(text):
        devices.append(value if value == "cpu" or value.startswith("cuda:") else f"cuda:{int(value)}")
    if not devices:
        raise ValueError("At least one device must be supplied with --gpus.")
    return devices


def load_demographics(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".dta")]
        if len(members) != 1:
            raise ValueError(f"Expected one Stata file in {path}, found {members}")
        data = pd.read_stata(io.BytesIO(archive.read(members[0])))
    required = {"store", "income"}
    if not required.issubset(data.columns):
        raise ValueError(f"Demographic data are missing {sorted(required.difference(data.columns))}")
    result = data[["store", "income"]].copy()
    result = result.dropna(subset=["store"])
    result["store"] = result["store"].astype(int)
    if result.groupby("store")["income"].nunique(dropna=True).max() > 1:
        raise ValueError("Income is not fixed within store in demo_stata.zip.")
    return result.drop_duplicates("store")


def audit_and_group_stores(output_root: Path) -> tuple[pd.DataFrame, dict]:
    demographics_path = RAW_DIR / "dominicks/demo_stata.zip"
    demo = load_demographics(demographics_path)
    panel_rows = []
    all_stores: set[int] = set()
    for category, root in CATEGORIES.items():
        panel_path = root / "category_store_week_panel.csv"
        header = pd.read_csv(panel_path, nrows=0).columns
        stores = set(pd.read_csv(panel_path, usecols=["store"])["store"].dropna().astype(int).unique())
        all_stores.update(stores)
        panel_rows.append(
            {
                "category": category,
                "category_label": CATEGORY_LABELS[category],
                "panel_path": str(panel_path),
                "panel_has_income_field": "income" in header,
                "panel_store_count": len(stores),
            }
        )
    groups = pd.DataFrame({"store": sorted(all_stores)}).merge(demo, on="store", how="left")
    groups = groups.rename(columns={"income": "income_value"})
    valid = groups["income_value"].notna()
    q1 = float(groups.loc[valid, "income_value"].quantile(0.25))
    q3 = float(groups.loc[valid, "income_value"].quantile(0.75))
    groups["income_group"] = "middle"
    groups.loc[~valid, "income_group"] = "missing"
    groups.loc[valid & (groups["income_value"] <= q1), "income_group"] = "low"
    groups.loc[valid & (groups["income_value"] >= q3), "income_group"] = "high"
    groups.to_csv(output_root / "store_income_groups.csv", index=False)

    audit = {
        "demographics_path": str(demographics_path),
        "income_field": "income",
        "income_field_interpretation": (
            "Raw Dominick's store-market income measure. Values appear log-scaled; "
            "the analysis uses the recorded monotone scale only for grouping and does not relabel it."
        ),
        "demographic_rows": int(len(demo)),
        "demographic_unique_stores": int(demo["store"].nunique()),
        "demographic_income_missing_fraction": float(demo["income"].isna().mean()),
        "panel_union_store_count": int(len(groups)),
        "panel_valid_income_store_count": int(valid.sum()),
        "panel_income_missing_fraction": float((~valid).mean()),
        "low_threshold_inclusive": q1,
        "high_threshold_inclusive": q3,
        "low_store_count": int((groups["income_group"] == "low").sum()),
        "high_store_count": int((groups["income_group"] == "high").sum()),
        "middle_store_count": int((groups["income_group"] == "middle").sum()),
        "missing_store_count": int((groups["income_group"] == "missing").sum()),
        "panels_with_income_field": int(sum(row["panel_has_income_field"] for row in panel_rows)),
        "panels_without_income_field": [
            row["category"] for row in panel_rows if not row["panel_has_income_field"]
        ],
        "panel_audit": panel_rows,
    }
    lines = [
        "# Store-income data quality report",
        "",
        f"- Adopted field: `income` from `{demographics_path}`.",
        f"- Demographic file: {audit['demographic_unique_stores']} unique stores; "
        f"income missingness {100 * audit['demographic_income_missing_fraction']:.2f}%.",
        f"- Stores appearing in the 28 panels: {audit['panel_union_store_count']}; "
        f"valid income for {audit['panel_valid_income_store_count']} "
        f"({100 * (1 - audit['panel_income_missing_fraction']):.2f}%).",
        f"- Fixed quartiles over all valid panel stores: low <= {q1:.6f}; high >= {q3:.6f}.",
        f"- Group counts: low {audit['low_store_count']}, high {audit['high_store_count']}, "
        f"middle {audit['middle_store_count']}, missing {audit['missing_store_count']}.",
        f"- The panel already contains `income` in {audit['panels_with_income_field']}/28 categories. "
        f"Missing panels are {', '.join(audit['panels_without_income_field'])}; grouping is merged "
        "from the raw store demographic table for every category to keep one common definition.",
        "- Income is not included in the model feature list and is attached only after prediction.",
        "- The raw field has no usable variable label in the Stata metadata. Its numerical scale "
        "appears logarithmic, so the experiment does not call it a dollar-valued median income.",
    ]
    (output_root / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return groups, audit


def job_output(output_root: Path, category: str, seed: int) -> Path:
    return output_root / "jobs" / category / f"seed{seed}"


def build_command(args: argparse.Namespace, category: str, seed: int, device: str) -> list[str]:
    root = CATEGORIES[category]
    output = job_output(Path(args.output_root), category, seed)
    return [
        args.python_bin,
        str(SRC_DIR / "run_store_heterogeneity_job.py"),
        "--category", category,
        "--panel-path", str(root / "category_store_week_panel.csv"),
        "--splits-path", str(root / "rolling_splits.json"),
        "--income-groups", str(Path(args.output_root) / "store_income_groups.csv"),
        "--output-dir", str(output),
        "--seed", str(seed),
        "--device", device,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--sigma-grid", args.sigma_grid,
        "--patience", str(args.patience),
        "--min-epochs", str(min(args.min_epochs, args.epochs)),
        "--base-week-offsets", args.base_week_offsets,
        "--torch-num-threads", str(args.torch_num_threads),
        "--torch-num-interop-threads", "1",
        "--max-windows", str(args.max_windows),
    ]


def run_jobs(args: argparse.Namespace, categories: list[str], seeds: list[int]) -> list[dict]:
    output_root = Path(args.output_root)
    devices = queue.Queue()
    for device in parse_devices(args.gpus):
        devices.put(device)
    planned = [{"category": category, "seed": seed} for category in categories for seed in seeds]

    def worker(item: dict) -> dict:
        device = devices.get()
        try:
            output = job_output(output_root, item["category"], item["seed"])
            expected = output / "job_summary.json"
            if args.skip_completed and expected.exists():
                return {**item, "device": device, "status": "skipped", "output": str(output)}
            command = build_command(args, item["category"], item["seed"], device)
            if args.dry_run:
                return {**item, "device": device, "status": "dry-run", "command": shlex.join(command)}
            output.mkdir(parents=True, exist_ok=True)
            log_path = output_root / "logs" / f"{item['category']}__seed{item['seed']}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            environment = os.environ.copy()
            for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
                environment[name] = str(args.torch_num_threads)
            with log_path.open("w", encoding="utf-8") as handle:
                handle.write(f"COMMAND={shlex.join(command)}\n\n")
                handle.flush()
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            return {
                **item,
                "device": device,
                "status": "complete" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "output": str(output),
                "log": str(log_path),
            }
        finally:
            devices.put(device)

    results = []
    with ThreadPoolExecutor(max_workers=devices.qsize()) as executor:
        futures = [executor.submit(worker, item) for item in planned]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[{len(results)}/{len(planned)}] {result['category']} seed={result['seed']} "
                f"{result['status']} on {result['device']}",
                flush=True,
            )
    return results


def concatenate_csv(paths: list[Path], output: Path) -> None:
    if output.exists():
        output.unlink()
    first = True
    for path in paths:
        frame = pd.read_csv(path)
        frame.to_csv(output, mode="w" if first else "a", header=first, index=False)
        first = False


def variance_decomposition(frame: pd.DataFrame) -> tuple[float, float, float]:
    vectors = np.vstack(frame["final_alpha"].map(json.loads).to_numpy())
    stores = frame["store"].to_numpy()
    grand = vectors.mean(axis=0)
    within_sum = np.zeros(vectors.shape[1])
    between_sum = np.zeros(vectors.shape[1])
    for store in np.unique(stores):
        values = vectors[stores == store]
        mean = values.mean(axis=0)
        within_sum += np.sum((values - mean) ** 2, axis=0)
        between_sum += len(values) * (mean - grand) ** 2
    within = float(np.mean(within_sum / len(vectors)))
    between = float(np.mean(between_sum / len(vectors)))
    share = between / (between + within) if between + within > 0 else np.nan
    return between, within, share


def descriptive_summary(alpha: pd.DataFrame, indices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = {
        "alpha_store_l1": (alpha, "alpha_store_l1"),
        "alpha_store_js": (alpha, "alpha_store_js"),
        "signed_correction": (indices, "signed_correction"),
        "absolute_correction": (indices, "absolute_correction"),
        "laspeyres_index_growth": (indices, "laspeyres"),
        "cesformer_index_growth": (indices, "cesformer_coli"),
    }
    keys = sorted(set(zip(alpha["category"], alpha["seed"])))
    for category, seed in keys:
        for metric, (source, column) in metrics.items():
            subset = source[(source["category"] == category) & (source["seed"] == seed)]
            subset = subset[subset["income_group"].isin(["low", "high"])]
            low = subset.loc[subset["income_group"] == "low", column]
            high = subset.loc[subset["income_group"] == "high", column]
            rows.append(
                {
                    "analysis": "group_comparison",
                    "category": category,
                    "seed": seed,
                    "metric": metric,
                    "low_mean": float(low.mean()),
                    "high_mean": float(high.mean()),
                    "difference_low_minus_high": float(low.mean() - high.mean()),
                    "low_store_count": int(subset.loc[subset["income_group"] == "low", "store"].nunique()),
                    "high_store_count": int(subset.loc[subset["income_group"] == "high", "store"].nunique()),
                }
            )
        subset_alpha = alpha[(alpha["category"] == category) & (alpha["seed"] == seed)]
        between, within, share = variance_decomposition(subset_alpha)
        rows.append(
            {
                "analysis": "alpha_variance_decomposition",
                "category": category,
                "seed": seed,
                "metric": "final_alpha",
                "between_store_variance": between,
                "within_store_time_variance": within,
                "between_store_share": share,
                "low_store_count": int(subset_alpha.loc[subset_alpha["income_group"] == "low", "store"].nunique()),
                "high_store_count": int(subset_alpha.loc[subset_alpha["income_group"] == "high", "store"].nunique()),
            }
        )

    result = pd.DataFrame(rows)
    comparison = result[result["analysis"] == "group_comparison"]
    for seed in sorted(comparison["seed"].dropna().unique()):
        for metric, values in comparison[comparison["seed"] == seed].groupby("metric"):
            rows.append(
                {
                    "analysis": "macro_category_mean",
                    "category": "__macro__",
                    "seed": seed,
                    "metric": metric,
                    "low_mean": float(values["low_mean"].mean()),
                    "high_mean": float(values["high_mean"].mean()),
                    "difference_low_minus_high": float(values["difference_low_minus_high"].mean()),
                }
            )
    return pd.DataFrame(rows)


def store_metric_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    data = frame[frame["income_group"].isin(["low", "high"])].copy()
    group_columns = ["category", "store", "income_group"]
    return data.groupby(group_columns, as_index=False)[column].mean().rename(columns={column: "value"})


def bootstrap_statistic(table: pd.DataFrame, sampled_low: np.ndarray, sampled_high: np.ndarray, macro: bool) -> float:
    def sampled_group_mean(ids: np.ndarray) -> pd.Series:
        counts = pd.Series(ids).value_counts().rename("weight")
        selected = table.merge(counts, left_on="store", right_index=True, how="inner")
        selected["weighted_value"] = selected["value"] * selected["weight"]
        by_category = selected.groupby("category").agg(
            weighted_sum=("weighted_value", "sum"), weight=("weight", "sum")
        )
        return by_category["weighted_sum"] / by_category["weight"]

    low = sampled_group_mean(sampled_low)
    high = sampled_group_mean(sampled_high)
    common = low.index.intersection(high.index)
    differences = low.loc[common] - high.loc[common]
    return float(differences.mean()) if macro else float(differences.iloc[0])


def cluster_bootstrap(
    alpha: pd.DataFrame,
    indices: pd.DataFrame,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metric_sources = {
        "alpha_store_l1_diff_low_high": store_metric_table(alpha, "alpha_store_l1"),
        "alpha_store_js_diff_low_high": store_metric_table(alpha, "alpha_store_js"),
        "signed_correction_diff_low_high": store_metric_table(indices, "signed_correction"),
        "laspeyres_gap_low_high": store_metric_table(indices, "laspeyres"),
        "cesformer_gap_low_high": store_metric_table(indices, "cesformer_coli"),
    }
    rows = []
    for metric, table in metric_sources.items():
        categories = sorted(table["category"].unique()) + ["__macro__"]
        for category in categories:
            subset = table if category == "__macro__" else table[table["category"] == category]
            low_ids = subset.loc[subset["income_group"] == "low", "store"].unique()
            high_ids = subset.loc[subset["income_group"] == "high", "store"].unique()
            if len(low_ids) < 2 or len(high_ids) < 2:
                continue
            observed = bootstrap_statistic(subset, low_ids, high_ids, category == "__macro__")
            draws = np.empty(reps)
            for index in range(reps):
                draws[index] = bootstrap_statistic(
                    subset,
                    rng.choice(low_ids, len(low_ids), replace=True),
                    rng.choice(high_ids, len(high_ids), replace=True),
                    category == "__macro__",
                )
            rows.append(
                {
                    "category": category,
                    "metric": metric,
                    "estimate": observed,
                    "ci_low": float(np.percentile(draws, 2.5)),
                    "ci_high": float(np.percentile(draws, 97.5)),
                    "bootstrap_reps": reps,
                    "cluster_unit": "store",
                    "low_store_count": len(low_ids),
                    "high_store_count": len(high_ids),
                }
            )
    result = pd.DataFrame(rows)
    macro_l = result[(result["category"] == "__macro__") & (result["metric"] == "laspeyres_gap_low_high")]
    macro_c = result[(result["category"] == "__macro__") & (result["metric"] == "cesformer_gap_low_high")]
    if not macro_l.empty and not macro_c.empty:
        correction = result[
            (result["category"] == "__macro__")
            & (result["metric"] == "signed_correction_diff_low_high")
        ].copy()
        correction["metric"] = "change_in_gap_cesformer_minus_laspeyres"
        result = pd.concat([result, correction], ignore_index=True)
    return result


def fixed_effect_regression(frame: pd.DataFrame, outcome: str) -> dict:
    data = frame[frame["income_group"].isin(["low", "high"])].copy()
    data = data.groupby(
        ["category", "store", "week", "window_idx", "income_group"], as_index=False
    )[outcome].mean()
    data["low"] = (data["income_group"] == "low").astype(float)
    data["fe"] = data["category"].astype(str) + "|" + data["week"].astype(str)
    data["y_within"] = data[outcome] - data.groupby("fe")[outcome].transform("mean")
    data["x_within"] = data["low"] - data.groupby("fe")["low"].transform("mean")
    denominator = float(np.sum(data["x_within"] ** 2))
    beta = float(np.sum(data["x_within"] * data["y_within"]) / denominator)
    data["residual"] = data["y_within"] - beta * data["x_within"]
    scores = data.groupby("store").apply(
        lambda group: float(np.sum(group["x_within"] * group["residual"])),
        include_groups=False,
    )
    groups = len(scores)
    n = len(data)
    correction = (groups / (groups - 1)) * ((n - 1) / max(1, n - 1)) if groups > 1 else np.nan
    variance = correction * float(np.sum(scores.to_numpy() ** 2)) / (denominator ** 2)
    se = float(np.sqrt(max(variance, 0.0)))
    return {
        "analysis": "category_week_fe_regression",
        "category": "__pooled__",
        "seed": "three_seed_mean",
        "metric": outcome,
        "difference_low_minus_high": beta,
        "cluster_se": se,
        "ci_low": beta - 1.96 * se,
        "ci_high": beta + 1.96 * se,
        "observations": n,
        "cluster_count": groups,
        "fixed_effects": "category-by-week",
    }


def placebo_analysis(
    alpha: pd.DataFrame,
    indices: pd.DataFrame,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sources = {
        "alpha_store_js_diff_low_high": store_metric_table(alpha, "alpha_store_js"),
        "signed_correction_diff_low_high": store_metric_table(indices, "signed_correction"),
        "laspeyres_gap_low_high": store_metric_table(indices, "laspeyres"),
        "cesformer_gap_low_high": store_metric_table(indices, "cesformer_coli"),
    }
    rows = []
    for metric, table in sources.items():
        labels = table[["store", "income_group"]].drop_duplicates("store")
        stores = labels["store"].to_numpy()
        original = labels.set_index("store")["income_group"]
        observed_table = table.copy()
        observed = observed_table.groupby(["category", "income_group"])["value"].mean().unstack()
        observed_value = float((observed["low"] - observed["high"]).mean())
        null_values = np.empty(reps)
        label_values = original.loc[stores].to_numpy().copy()
        for replicate in range(reps):
            shuffled = label_values.copy()
            rng.shuffle(shuffled)
            mapping = pd.Series(shuffled, index=stores)
            permuted = table.copy()
            permuted["permuted_group"] = permuted["store"].map(mapping)
            means = permuted.groupby(["category", "permuted_group"])["value"].mean().unstack()
            null_values[replicate] = float((means["low"] - means["high"]).mean())
            rows.append(
                {
                    "metric": metric,
                    "replicate": replicate,
                    "permuted_statistic": null_values[replicate],
                    "observed_statistic": observed_value,
                }
            )
        p_value = (1 + int(np.sum(np.abs(null_values) >= abs(observed_value)))) / (reps + 1)
        for row in rows[-reps:]:
            row["two_sided_permutation_p"] = p_value
            row["random_seed"] = seed
    return pd.DataFrame(rows)


def base_sensitivity_summary(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    data = pd.concat(frames, ignore_index=True)
    data = data[data["income_group"].isin(["low", "high"])]
    grouped = data.groupby(
        ["base_week_offset", "category", "seed", "income_group"], as_index=False
    ).agg(
        cesformer_coli=("cesformer_coli", "mean"),
        laspeyres=("laspeyres", "mean"),
        signed_correction=("signed_correction", "mean"),
        stores=("store", "nunique"),
    )
    rows = []
    for keys, subset in grouped.groupby(["base_week_offset", "category", "seed"]):
        indexed = subset.set_index("income_group")
        if not {"low", "high"}.issubset(indexed.index):
            continue
        offset, category, seed = keys
        laspeyres_gap = float(indexed.loc["low", "laspeyres"] - indexed.loc["high", "laspeyres"])
        ces_gap = float(indexed.loc["low", "cesformer_coli"] - indexed.loc["high", "cesformer_coli"])
        rows.append(
            {
                "base_week_offset": offset,
                "category": category,
                "seed": seed,
                "low_signed_correction": float(indexed.loc["low", "signed_correction"]),
                "high_signed_correction": float(indexed.loc["high", "signed_correction"]),
                "signed_correction_diff_low_high": float(indexed.loc["low", "signed_correction"] - indexed.loc["high", "signed_correction"]),
                "laspeyres_gap_low_high": laspeyres_gap,
                "cesformer_gap_low_high": ces_gap,
                "change_in_gap": ces_gap - laspeyres_gap,
            }
        )
    return pd.DataFrame(rows)


def make_figures(
    output_root: Path,
    alpha: pd.DataFrame,
    indices: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> None:
    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    alpha_store = store_metric_table(alpha, "alpha_store_js")
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    values = [
        alpha_store.loc[alpha_store["income_group"] == group, "value"].to_numpy()
        for group in ["low", "high"]
    ]
    ax.boxplot(
        values,
        tick_labels=["Low-income stores", "High-income stores"],
        showfliers=False,
    )
    ax.set_ylabel("JS distance: final alpha vs. store prior")
    ax.set_title("Contextual-weight adjustment by neighborhood-income group")
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_contextual_weight_adjustment.pdf")
    fig.savefig(figure_dir / "fig_contextual_weight_adjustment.png", dpi=220)
    plt.close(fig)

    path_data = indices[indices["income_group"].isin(["low", "high"])].copy()
    path_data = path_data.groupby(["week", "income_group"], as_index=False)[["cesformer_coli", "laspeyres"]].mean()
    fig, ax = plt.subplots(figsize=(6.2, 2.65))
    colors = {"low": "#2f6bb2", "high": "#d55e00"}
    for group in ["low", "high"]:
        subset = path_data[path_data["income_group"] == group]
        ax.plot(subset["week"], subset["cesformer_coli"], color=colors[group], lw=1.3, label=f"{group}: CESFormer")
        ax.plot(subset["week"], subset["laspeyres"], color=colors[group], lw=1.0, ls="--", label=f"{group}: Laspeyres")
    ax.set_xlabel("Week")
    ax.set_ylabel("Normalized index growth")
    ax.set_title("Model-implied and fixed-basket index paths by store group")
    ax.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_group_index_paths.pdf")
    fig.savefig(figure_dir / "fig_group_index_paths.png", dpi=220)
    plt.close(fig)

    category_ci = bootstrap[
        (bootstrap["metric"] == "signed_correction_diff_low_high")
        & (bootstrap["category"] != "__macro__")
    ].sort_values("estimate")
    fig, ax = plt.subplots(figsize=(5.4, max(3.6, 0.16 * len(category_ci))))
    y = np.arange(len(category_ci))
    ax.errorbar(
        category_ci["estimate"], y,
        xerr=[category_ci["estimate"] - category_ci["ci_low"], category_ci["ci_high"] - category_ci["estimate"]],
        fmt="o", ms=3, color="#5b3f9b", ecolor="#8f79bd", elinewidth=0.8,
    )
    ax.axvline(0, color="#777777", lw=0.7)
    ax.set_yticks(y, [CATEGORY_LABELS.get(value, value) for value in category_ci["category"]])
    ax.set_xlabel("Low-high substitution-correction difference")
    ax.set_title("Category estimates with store-cluster bootstrap 95% CIs")
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_category_correction_differences.pdf")
    fig.savefig(figure_dir / "fig_category_correction_differences.png", dpi=220)
    plt.close(fig)

    store_index = indices[indices["income_group"].isin(["low", "high"])].groupby(
        ["category", "store", "income_group"], as_index=False
    )[["laspeyres", "cesformer_coli"]].mean()
    group_means = store_index.groupby(["category", "income_group"])[["laspeyres", "cesformer_coli"]].mean().unstack()
    las_gap = group_means[("laspeyres", "low")] - group_means[("laspeyres", "high")]
    ces_gap = group_means[("cesformer_coli", "low")] - group_means[("cesformer_coli", "high")]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.scatter(las_gap, ces_gap, s=22, color="#3978bf")
    lower = float(min(las_gap.min(), ces_gap.min()))
    upper = float(max(las_gap.max(), ces_gap.max()))
    ax.plot([lower, upper], [lower, upper], color="#555555", ls="--", lw=0.8)
    ax.set_xlabel("Laspeyres low-high index-growth gap")
    ax.set_ylabel("CESFormer low-high index-growth gap")
    ax.set_title("How substitution adjustment changes the group gap")
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_group_gap_comparison.pdf")
    fig.savefig(figure_dir / "fig_group_gap_comparison.png", dpi=220)
    plt.close(fig)


def write_report(
    output_root: Path,
    audit: dict,
    group_summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    placebo: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    macro = bootstrap[bootstrap["category"] == "__macro__"].set_index("metric")

    def metric_line(metric: str, label: str) -> str:
        if metric not in macro.index:
            return f"- {label}: unavailable."
        row = macro.loc[metric]
        return f"- {label}: {row['estimate']:+.5f}, 95% CI [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]."

    placebo_p = placebo.groupby("metric")["two_sided_permutation_p"].first().to_dict()
    seed_rows = group_summary[
        (group_summary["analysis"] == "macro_category_mean")
        & (group_summary["metric"] == "signed_correction")
    ]
    seed_values = seed_rows["difference_low_minus_high"].dropna().to_numpy()
    sensitivity_macro = sensitivity.groupby("base_week_offset")["change_in_gap"].mean() if not sensitivity.empty else pd.Series(dtype=float)
    lines = [
        "# Store Heterogeneity and Cost-of-Living Measurement",
        "",
        "## What was estimated",
        "",
        "The analysis compares stores in the bottom and top quartiles of the recorded neighborhood-income field. Income is not a model input. The locked CESFormer configuration is fitted separately by category and rolling window, and all reported outcomes use test weeks.",
        "",
        "The selected sigma is shared by all stores in a category-window. Therefore, group differences describe contextual product importance and model-implied substitution corrections under a common CES parameter; they do not estimate store-specific elasticities.",
        "",
        "The locked model has a dynamic-only alpha output. Final alpha therefore equals dynamic Transformer alpha. Store and lag priors are diagnostic comparison vectors, and mixture coefficients are not defined.",
        "",
        "## Data quality",
        "",
        f"The grouping uses {audit['panel_valid_income_store_count']} stores with valid income. Low and high thresholds are fixed at {audit['low_threshold_inclusive']:.6f} and {audit['high_threshold_inclusive']:.6f}. The groups contain {audit['low_store_count']} and {audit['high_store_count']} stores.",
        "",
        "## Main descriptive results",
        "",
        metric_line("alpha_store_js_diff_low_high", "Low-high difference in contextual-weight adjustment"),
        metric_line("signed_correction_diff_low_high", "Low-high substitution-correction difference"),
        metric_line("laspeyres_gap_low_high", "Laspeyres low-high normalized index-growth gap"),
        metric_line("cesformer_gap_low_high", "CESFormer low-high normalized index-growth gap"),
        metric_line("change_in_gap_cesformer_minus_laspeyres", "Change in the measured group gap"),
        "",
        "The substitution-correction difference and the change in the group gap are the same algebraic contrast, reported under the two research-question interpretations.",
        "",
        "## Stability checks",
        "",
        f"Across the {len(seed_values)} evaluated seed{'s' if len(seed_values) != 1 else ''}, "
        f"the macro low-high substitution-correction differences are: "
        f"{', '.join(f'{value:+.5f}' for value in seed_values)}.",
        f"Across base-week offsets, the mean changes in the group gap are: {', '.join(f'{int(key)}: {value:+.5f}' for key, value in sensitivity_macro.items())}.",
        f"Permutation placebo p-values are: {', '.join(f'{key}={value:.4f}' for key, value in placebo_p.items())}.",
        "",
        "## Interpretation limits",
        "",
        "- The results describe neighborhood-income associations in aggregate store markets.",
        "- A normalized low-high index gap compares cumulative index growth from each store's own base, not absolute price levels or personal welfare.",
        "- Contextual alpha is product importance inside the maintained CES system. Attention values are not treated as structural elasticities.",
        "- The scanner data aggregate many shoppers, and store labels should not be assigned to particular households.",
        "- The real-data COLI remains conditional on the CES specification and the validation-selected sigma.",
    ]
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(output_root: Path, categories: list[str], seeds: list[int], args: argparse.Namespace, audit: dict) -> None:
    job_dirs = [job_output(output_root, category, seed) for category in categories for seed in seeds]
    missing = [str(path) for path in job_dirs if not (path / "job_summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"Cannot analyze incomplete jobs: {missing[:5]}")
    row_paths = [path / "row_level_alpha_test.csv" for path in job_dirs]
    index_paths = [path / "store_level_indices_test.csv" for path in job_dirs]
    sensitivity_paths = [path / "base_week_sensitivity_rows.csv" for path in job_dirs]
    concatenate_csv(row_paths, output_root / "row_level_alpha_test.csv")
    concatenate_csv(index_paths, output_root / "store_level_indices_test.csv")

    alpha_parts = []
    for path in row_paths:
        alpha_parts.append(
            pd.read_csv(
                path,
                usecols=[
                    "category", "store", "week", "window_idx", "seed",
                    "income_value", "income_group", "final_alpha",
                    "alpha_store_l1", "alpha_store_js", "alpha_lag_l1", "alpha_lag_js",
                ],
            )
        )
    alpha = pd.concat(alpha_parts, ignore_index=True)
    indices = pd.concat([pd.read_csv(path) for path in index_paths], ignore_index=True)
    group_summary = descriptive_summary(alpha, indices)
    for outcome, source in [
        ("alpha_store_l1", alpha),
        ("alpha_store_js", alpha),
        ("signed_correction", indices),
        ("laspeyres", indices),
        ("cesformer_coli", indices),
    ]:
        group_summary = pd.concat(
            [group_summary, pd.DataFrame([fixed_effect_regression(source, outcome)])],
            ignore_index=True,
        )
    group_summary.to_csv(output_root / "group_summary.csv", index=False)

    bootstrap = cluster_bootstrap(alpha, indices, args.bootstrap_reps, args.random_seed)
    bootstrap.to_csv(output_root / "bootstrap_results.csv", index=False)
    placebo = placebo_analysis(alpha, indices, args.placebo_reps, args.random_seed + 1)
    placebo.to_csv(output_root / "placebo_results.csv", index=False)
    sensitivity = base_sensitivity_summary(sensitivity_paths)
    sensitivity.to_csv(output_root / "base_week_sensitivity.csv", index=False)
    make_figures(output_root, alpha, indices, bootstrap)
    write_report(output_root, audit, group_summary, bootstrap, placebo, sensitivity)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    groups, audit = audit_and_group_stores(output_root)
    del groups

    categories = parse_csv(args.categories)
    seeds = [int(value) for value in parse_csv(args.seeds)]
    if args.smoke_test:
        categories = ["cereal", "beer", "laundry"]
        if args.seeds == "1234,2027,3407":
            seeds = [1234]
        if args.max_windows == 0:
            args.max_windows = 1
    unknown = sorted(set(categories).difference(CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}")

    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "objective": "descriptive store-market heterogeneity and normalized conditional index growth",
        "categories": categories,
        "seeds": seeds,
        "income_field": "income",
        "income_used_as_model_input": False,
        "group_definition": "global bottom/top quartiles across all valid panel stores",
        "splits": "40 train / 6 validation / 6 test rolling chronological windows",
        "test_only_main_analysis": True,
        "model": {
            "name": "CESFormer",
            "transformer_layers": 2,
            "d_model": 64,
            "attention_heads": 4,
            "feedforward_dim": 128,
            "dropout": 0.1,
            "alpha_components": ["dynamic"],
            "mixture_coefficients": "N/A",
            "sigma_scope": "category-window; common across stores",
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "Adam",
            "grad_clip": 1.0,
            "patience": args.patience,
            "min_epochs": min(args.min_epochs, args.epochs),
            "sigma_grid": parse_csv(args.sigma_grid),
        },
        "base_week_offsets": [int(value) for value in parse_csv(args.base_week_offsets)],
        "bootstrap": {"reps": args.bootstrap_reps, "cluster_unit": "store"},
        "placebo": {"reps": args.placebo_reps, "permutation_unit": "store"},
        "fixed_effects": "category-by-week",
        "random_seed": args.random_seed,
        "data_audit": audit,
    }
    (output_root / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    if args.analyze_only:
        analyze(output_root, categories, seeds, args, audit)
        return
    results = run_jobs(args, categories, seeds)
    (output_root / "launcher_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    if args.dry_run:
        return
    failed = [result for result in results if result["status"] == "failed"]
    if failed:
        raise RuntimeError(f"{len(failed)} jobs failed; inspect launcher_results.json and logs.")
    analyze(output_root, categories, seeds, args, audit)


if __name__ == "__main__":
    main()
