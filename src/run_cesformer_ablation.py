"""Run a clean context ablation for CESFormer.

The old component ablation removed direct prior branches but kept lagged share
and causal store mean in every Transformer token.  It therefore measured the
cost of injecting duplicated priors into the output, not the information value
of those contexts.  This runner defines the full model as the dynamic
CESFormer and removes context groups from its input for matched ablations.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import REPO_ROOT, RESULTS_DIR, SRC_DIR
from category_config import CATEGORIES


def parse_csv(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


VARIANTS = {
    "full": {
        "backbone": "transformer",
        "alpha_components": "dynamic",
        "extra": [],
        "description": "Full CESFormer with lag and causal store context.",
    },
    "no_store_context": {
        "backbone": "transformer",
        "alpha_components": "dynamic",
        "extra": ["--exclude-store-context"],
        "description": "Remove causal store-mean token features.",
    },
    "no_lag_context": {
        "backbone": "transformer",
        "alpha_components": "dynamic",
        "extra": ["--exclude-lag-context"],
        "description": "Remove one-week lagged-share token features.",
    },
    "no_store_lag_context": {
        "backbone": "transformer",
        "alpha_components": "dynamic",
        "extra": ["--exclude-store-context", "--exclude-lag-context"],
        "description": "Remove both store-mean and lagged-share token features.",
    },
    "mlp_ces": {
        "backbone": "mlp",
        "alpha_components": "dynamic",
        "extra": [],
        "description": "Replace the Transformer with an MLP under identical CES and context inputs.",
    },
    "no_dynamic_weights": {
        "backbone": "transformer",
        "alpha_components": "store,lag",
        "extra": [],
        "description": "Remove item-level Transformer-generated CES weights.",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        default=str(RESULTS_DIR / f"reproduction/cesformer_ablation_{datetime.now():%Y%m%d_%H%M%S}"),
    )
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seeds", default="1234,2027,3407")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument(
        "--reference-dir",
        default="",
        help="Optional prior run containing compatible full and no-dynamic outputs.",
    )
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_devices(text_value: str) -> list[str]:
    return [value if value == "cpu" or value.startswith("cuda:") else f"cuda:{int(value)}"
            for value in parse_csv(text_value)]


def local_output(run_dir: Path, variant: str, category: str, seed: int) -> Path:
    return run_dir / "runs" / variant / category / f"seed{seed}"


def reference_output(reference_dir: Path, variant: str, category: str, seed: int) -> Path | None:
    old_name = {"full": "dynamic_only", "no_dynamic_weights": "no_dynamic"}.get(variant)
    if old_name is None:
        return None
    return reference_dir / "runs" / old_name / category / f"seed{seed}"


def is_reusable_reference(path: Path | None, variant: str, max_windows: int) -> bool:
    if path is None:
        return False
    config_path = path / "model_config.json"
    window_path = path / "window_level_results.csv"
    if not config_path.exists() or not window_path.exists():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_components = ["dynamic"] if variant == "full" else ["store", "lag"]
    matched = (
        config.get("backbone") == "transformer"
        and config.get("alpha_mode") == "mixture"
        and config.get("alpha_components") == expected_components
        and int(config.get("epochs", -1)) == 30
        and int(config.get("batch_size", -1)) == 512
        and float(config.get("learning_rate", -1)) == 0.001
        and config.get("history_features") is False
    )
    if not matched:
        return False
    return max_windows <= 0 or len(pd.read_csv(window_path)) >= max_windows


def make_command(args, variant_name: str, category: str, seed: int, output: Path) -> list[str]:
    variant = VARIANTS[variant_name]
    panel_root = CATEGORIES[category]
    cmd = [
        args.python_bin,
        str(SRC_DIR / "train_cesformer.py"),
        "--panel-path", str(panel_root / "category_store_week_panel.csv"),
        "--splits-path", str(panel_root / "rolling_splits.json"),
        "--output-root", str(output),
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", "0.001",
        "--sigma-grid", args.sigma_grid,
        "--backbone", variant["backbone"],
        "--alpha-mode", "mixture",
        "--alpha-components", variant["alpha_components"],
        "--optimizer", "adam",
        "--grad-clip", "1.0",
        "--patience", "6",
        "--min-epochs", "10",
        "--transformer-d-model", "64",
        "--transformer-heads", "4",
        "--transformer-layers", "2",
        "--transformer-ff-dim", "128",
        "--transformer-dropout", "0.1",
        *variant["extra"],
    ]
    if args.max_windows > 0:
        cmd.extend(["--max-windows", str(args.max_windows)])
    return cmd


def run_job(job: dict, devices: queue.Queue, run_dir: Path, args) -> dict:
    device = devices.get()
    try:
        expected = Path(job["output"]) / "model_summary.csv"
        if args.skip_completed and expected.exists():
            return {**job, "device": device, "status": "skipped"}
        cmd = [*job["cmd"], "--device", device]
        if args.dry_run:
            return {**job, "device": device, "status": "dry-run", "command": shlex.join(cmd)}
        log_path = run_dir / "logs" / f"{job['variant']}__{job['category']}__seed{job['seed']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write(f"DEVICE={device}\nCOMMAND={shlex.join(cmd)}\n\n")
            handle.flush()
            completed = subprocess.run(cmd, cwd=REPO_ROOT, env=os.environ.copy(),
                                       stdout=handle, stderr=subprocess.STDOUT)
        return {**job, "device": device,
                "status": "complete" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode, "log": str(log_path)}
    finally:
        devices.put(device)


def paired_ttest(full_values: np.ndarray, variant_values: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(variant_values, float) - np.asarray(full_values, float)
    if len(diff) < 2 or diff.std(ddof=1) <= 0:
        return float("nan"), float("nan")
    t_stat = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
    try:
        from scipy.stats import t as student_t
        p_value = float(2 * student_t.sf(abs(t_stat), df=len(diff) - 1))
    except ImportError:
        p_value = float("nan")
    return t_stat, p_value


def summarize(run_dir: Path, planned: list[dict], max_windows: int) -> None:
    rows = []
    for item in planned:
        frame = pd.read_csv(Path(item["source_dir"]) / "window_level_results.csv")
        if max_windows > 0:
            frame = frame.sort_values("window_idx").head(max_windows)
        rows.append({
            "variant": item["variant"],
            "category": item["category"],
            "seed": item["seed"],
            "share_rmse": float(frame["test_share_rmse"].mean()),
            "val_share_rmse": float(frame["val_share_rmse"].mean()),
            "windows": len(frame),
            "source": item["source"],
        })
    detail = pd.DataFrame(rows)
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(metrics_dir / "category_seed_detail.csv", index=False)
    category = detail.groupby(["variant", "category"], as_index=False).agg(
        share_rmse=("share_rmse", "mean"),
        share_rmse_std=("share_rmse", "std"),
        val_share_rmse=("val_share_rmse", "mean"),
    )
    category.to_csv(metrics_dir / "category_summary.csv", index=False)
    macro = category.groupby("variant", as_index=False).agg(
        macro_rmse=("share_rmse", "mean"),
        macro_val_rmse=("val_share_rmse", "mean"),
        categories=("category", "nunique"),
    ).sort_values("macro_rmse")
    full = category[category["variant"] == "full"].set_index("category")["share_rmse"]
    comparisons = []
    for variant in macro["variant"]:
        current = category[category["variant"] == variant].set_index("category")["share_rmse"]
        common = full.index.intersection(current.index)
        gain = 100 * (current.loc[common] - full.loc[common]) / current.loc[common]
        t_stat, p_value = paired_ttest(full.loc[common].to_numpy(), current.loc[common].to_numpy())
        comparisons.append({
            "variant": variant,
            "full_gain_pct": float(100 * (current.loc[common].mean() - full.loc[common].mean())
                                   / current.loc[common].mean()),
            "full_wins": int((gain > 0.1).sum()),
            "ties": int((gain.abs() <= 0.1).sum()),
            "full_losses": int((gain < -0.1).sum()),
            "paired_t_stat": t_stat,
            "paired_p_value": p_value,
        })
    comparison = pd.DataFrame(comparisons)
    macro = macro.merge(comparison, on="variant", how="left")
    macro.to_csv(metrics_dir / "macro_summary.csv", index=False)
    (metrics_dir / "summary.json").write_text(
        json.dumps(macro.replace({np.nan: None}).to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    print(macro.to_string(index=False), flush=True)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    categories = parse_csv(args.categories)
    variants = parse_csv(args.variants)
    seeds = [int(value) for value in parse_csv(args.seeds)]
    unknown_variants = sorted(set(variants) - set(VARIANTS))
    unknown_categories = sorted(set(categories) - set(CATEGORIES))
    if unknown_variants or unknown_categories:
        raise ValueError(f"Unknown variants={unknown_variants}; categories={unknown_categories}")
    reference_dir = Path(args.reference_dir) if args.reference_dir else None
    planned = []
    jobs = []
    for variant in variants:
        for category in categories:
            for seed in seeds:
                reference = reference_output(reference_dir, variant, category, seed) if reference_dir else None
                if is_reusable_reference(reference, variant, args.max_windows):
                    planned.append({"variant": variant, "category": category, "seed": seed,
                                    "source": "reference", "source_dir": str(reference)})
                    continue
                output = local_output(run_dir, variant, category, seed)
                planned.append({"variant": variant, "category": category, "seed": seed,
                                "source": "local", "source_dir": str(output)})
                jobs.append({"variant": variant, "category": category, "seed": seed,
                             "output": str(output),
                             "cmd": make_command(args, variant, category, seed, output)})
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "selection_uses_test": False,
        "args": vars(args),
        "variants": {name: VARIANTS[name] for name in variants},
        "planned": planned,
        "jobs": jobs,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    devices_list = parse_devices(args.gpus)
    print(f"[Plan] local_jobs={len(jobs)} reused={len(planned)-len(jobs)} devices={devices_list}", flush=True)
    device_pool = queue.Queue()
    for device in devices_list:
        device_pool.put(device)
    results = []
    with ThreadPoolExecutor(max_workers=len(devices_list)) as executor:
        futures = [executor.submit(run_job, job, device_pool, run_dir, args) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"[{row['status']}] {row['variant']}/{row['category']}/seed{row['seed']} {row['device']}", flush=True)
    (run_dir / "launcher_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = [row for row in results if row["status"] == "failed"]
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed")
    if not args.dry_run:
        summarize(run_dir, planned, args.max_windows)


if __name__ == "__main__":
    main()
