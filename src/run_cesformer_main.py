"""Run the locked CESFormer paper protocol."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from _paths import REPO_ROOT, RESULTS_DIR, SRC_DIR
from category_config import CATEGORIES


LOCKED_CONFIG = {
    "epochs": 30,
    "lr": 1e-3,
    "optimizer": "adam",
    "weight_decay": 0.0,
    "warmup": 0.0,
    "d_model": 64,
    "heads": 4,
    "layers": 2,
    "ff_dim": 128,
    "dropout": 0.1,
    "use_cls": False,
    "history": False,
    "alpha_mode": "mixture",
    "alpha_components": "dynamic",
    "test_lag_mode": "recursive",
}


def parse_csv(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        default=str(RESULTS_DIR / f"reproduction/cesformer_main_{datetime.now():%Y%m%d_%H%M%S}"),
    )
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--seeds", default="1234,2027,3407")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--stages", default="synthetic,demand,coli,consistency,base_sensitivity")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sigma-grid", default="0.3,0.5,0.8,1.2,1.5,2.0,3.0,5.0")
    parser.add_argument("--include-mlp", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def training_args(cfg: dict, args, backbone: str) -> list[str]:
    values = [
        "--epochs", str(cfg["epochs"]), "--batch-size", str(args.batch_size),
        "--learning-rate", str(cfg["lr"]), "--sigma-grid", args.sigma_grid,
        "--backbone", backbone, "--optimizer", cfg["optimizer"],
        "--weight-decay", str(cfg["weight_decay"]), "--warmup-fraction", str(cfg["warmup"]),
        "--grad-clip", "1.0", "--patience", "6", "--min-epochs", "10",
        "--alpha-mode", cfg["alpha_mode"], "--alpha-components", cfg["alpha_components"],
        "--test-lag-mode", cfg["test_lag_mode"],
        "--transformer-d-model", str(cfg["d_model"]), "--transformer-heads", str(cfg["heads"]),
        "--transformer-layers", str(cfg["layers"]), "--transformer-ff-dim", str(cfg["ff_dim"]),
        "--transformer-dropout", str(cfg["dropout"]),
    ]
    if cfg["use_cls"]:
        values.append("--transformer-use-cls")
    if cfg.get("history", False):
        values.append("--history-features")
    return values


def output_for_seed(run_dir: Path, prefix: str, category: str, seed: int) -> Path:
    return run_dir / (f"{prefix}_{category}" if seed == 1234 else f"{prefix}_{category}_seed{seed}")


def analysis_week_at_position(panel_root: Path, position: int) -> int:
    splits = json.loads((panel_root / "rolling_splits.json").read_text(encoding="utf-8"))
    weeks = sorted(
        {
            int(week)
            for split in splits
            for key in ("train_weeks", "val_weeks", "test_weeks")
            for week in split[key]
        }
    )
    if position <= 0 or position > len(weeks):
        raise ValueError(f"Analysis-week position {position} is unavailable in {panel_root}.")
    return weeks[position - 1]


def build_jobs(args, run_dir: Path, cfg: dict) -> list[dict]:
    jobs = []
    stages = set(parse_csv(args.stages))
    seeds = [int(x) for x in parse_csv(args.seeds)]
    categories = parse_csv(args.categories)

    if "synthetic" in stages:
        for seed in seeds:
            output = run_dir / ("synthetic" if seed == 1234 else f"synthetic_seed{seed}")
            cmd = [
                args.python_bin, str(SRC_DIR / "build_synthetic_cesformer_recovery.py"),
                "--out-dir", str(output), "--seed", str(seed),
                *training_args(cfg, args, "transformer"),
            ]
            jobs.append({"name": f"synthetic_seed{seed}", "cmd": cmd, "expected": str(output / "recovery_summary.csv")})

    for category in categories:
        root = CATEGORIES[category]
        common = ["--panel-path", str(root / "category_store_week_panel.csv"),
                  "--splits-path", str(root / "rolling_splits.json")]
        if "demand" in stages:
            for seed in seeds:
                t_out = output_for_seed(run_dir, "transformer", category, seed)
                jobs.append({
                    "name": f"demand_{category}_transformer_seed{seed}",
                    "cmd": [args.python_bin, str(SRC_DIR / "train_cesformer.py"), *common,
                            "--output-root", str(t_out), "--seed", str(seed),
                            *training_args(cfg, args, "transformer")],
                    "expected": str(t_out / "model_summary.csv"),
                })
                if args.include_mlp:
                    m_out = output_for_seed(run_dir, "mlp", category, seed)
                    jobs.append({
                        "name": f"demand_{category}_mlp_seed{seed}",
                        "cmd": [args.python_bin, str(SRC_DIR / "train_cesformer.py"), *common,
                                "--output-root", str(m_out), "--seed", str(seed),
                                *training_args(cfg, args, "mlp")],
                        "expected": str(m_out / "model_summary.csv"),
                    })
        if "coli" in stages:
            out = run_dir / f"coli_{category}"
            jobs.append({
                "name": f"coli_{category}",
                "cmd": [args.python_bin, str(SRC_DIR / "coli_cesformer.py"), *common,
                        "--output-root", str(out), "--seed", "1234", "--base-mode", "fixed",
                        *training_args(cfg, args, "transformer")],
                "expected": str(out / "coli_fixed_base_summary.json"),
            })
        if "consistency" in stages:
            out = run_dir / f"coli_{category}" / "consistency.json"
            jobs.append({
                "name": f"consistency_{category}",
                "cmd": [args.python_bin, str(SRC_DIR / "check_cesformer_consistency.py"), *common,
                        "--output-json", str(out), "--seed", "1234",
                        *training_args(cfg, args, "transformer")],
                "expected": str(out),
            })

    if "base_sensitivity" in stages:
        root = CATEGORIES["cereal"]
        common = ["--panel-path", str(root / "category_store_week_panel.csv"),
                  "--splits-path", str(root / "rolling_splits.json")]
        for position in [40, 80, 120]:
            week = analysis_week_at_position(root, position)
            out = run_dir / "base_sensitivity" / f"cereal_basepos{position}_week{week}"
            jobs.append({
                "name": f"base_sensitivity_cereal_pos{position}_week{week}",
                "cmd": [args.python_bin, str(SRC_DIR / "coli_cesformer.py"), *common,
                        "--output-root", str(out), "--seed", "1234", "--base-mode", "fixed",
                        "--fixed-base-week", str(week), *training_args(cfg, args, "transformer")],
                "expected": str(out / "coli_fixed_base_summary.json"),
            })
    return jobs


def run_job(job: dict, pool: queue.Queue, run_dir: Path, args):
    gpu = pool.get()
    try:
        if args.skip_completed and Path(job["expected"]).exists():
            return {"name": job["name"], "gpu": gpu, "status": "skipped"}
        cmd = [*job["cmd"], "--device", f"cuda:{gpu}"]
        if args.dry_run:
            return {"name": job["name"], "gpu": gpu, "status": "dry-run", "command": cmd}
        log = run_dir / "logs" / f"{job['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(cmd, cwd=REPO_ROOT, env=os.environ.copy(), stdout=handle, stderr=subprocess.STDOUT)
        return {"name": job["name"], "gpu": gpu,
                "status": "complete" if result.returncode == 0 else "failed", "log": str(log)}
    finally:
        pool.put(gpu)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_name, cfg = "cesformer_locked", LOCKED_CONFIG
    jobs = build_jobs(args, run_dir, cfg)
    stage_tag = "_".join(parse_csv(args.stages))
    gpus = [int(x) for x in parse_csv(args.gpus)]
    pool = queue.Queue()
    for gpu in gpus:
        pool.put(gpu)
    manifest = {"args": vars(args), "selected_config": config_name, "config": cfg, "jobs": jobs}
    (run_dir / f"manifest_{stage_tag}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Plan] config={config_name} jobs={len(jobs)} GPUs={gpus}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(run_job, job, pool, run_dir, args) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"[{row['status']}] {row['name']} GPU={row['gpu']}", flush=True)
    (run_dir / f"launcher_results_{stage_tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = [x for x in results if x["status"] == "failed"]
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed")
    if not args.dry_run:
        subprocess.run([args.python_bin, str(SRC_DIR / "summarize_cesformer_runs.py"),
                        "--run-dir", str(run_dir)], cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
