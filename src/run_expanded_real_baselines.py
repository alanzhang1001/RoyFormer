"""Run predictive and LA-AIDS baselines for all prepared categories."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _paths import REAL_DIR, SRC_DIR
from category_config import CATEGORIES


def parse_csv(text):
    return [value.strip() for value in text.split(",") if value.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Run expanded real-data baselines with bounded CPU parallelism.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--stages", default="baseline,aids")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--threads-per-job", type=int, default=8)
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--test-lag-mode", choices=["recursive", "observed"], default="recursive")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_jobs(args):
    run_dir = Path(args.run_dir)
    stages = set(parse_csv(args.stages))
    jobs = []
    for category in parse_csv(args.categories):
        root = CATEGORIES[category]
        panel = root / "category_store_week_panel.csv"
        splits = root / "rolling_splits.json"
        if not panel.exists() or not splits.exists():
            print(f"[Skip missing] {category}: {root}", flush=True)
            continue
        common = ["--panel-path", str(panel), "--splits-path", str(splits)]
        if "baseline" in stages:
            cmd = [args.python_bin, str(SRC_DIR / "run_real_data_baselines.py"), *common,
                   "--output-root", str(run_dir / f"baselines_{category}"),
                   "--test-lag-mode", args.test_lag_mode]
            if args.skip_mlp:
                cmd.append("--skip-mlp")
            jobs.append((f"baseline_{category}", cmd))
        if "aids" in stages:
            jobs.append((
                f"aids_{category}",
                [args.python_bin, str(SRC_DIR / "run_aids_baseline.py"), *common,
                 "--output-root", str(run_dir / f"aids_{category}")],
            ))
    return jobs


def run_job(name, cmd, args):
    log_dir = Path(args.run_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    if args.dry_run:
        return {"name": name, "status": "dry-run", "cmd": cmd}
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        env[key] = str(args.threads_per_job)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return {"name": name, "status": "complete" if result.returncode == 0 else "failed", "log": str(log_path)}


def main():
    args = parse_args()
    jobs = build_jobs(args)
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [executor.submit(run_job, name, cmd, args) for name, cmd in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{result['status']}] {result['name']}", flush=True)
    out = Path(args.run_dir) / "baseline_launcher_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if any(result["status"] == "failed" for result in results):
        raise SystemExit("One or more baseline jobs failed.")


if __name__ == "__main__":
    main()
