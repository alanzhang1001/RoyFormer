"""Parallel launcher for base-alpha recovery and descriptive channel cells."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _paths import REPO_ROOT, SRC_DIR
from category_config import CATEGORIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "results/reproduction/store_heterogeneity_channels"),
    )
    parser.add_argument(
        "--locked-root", default=str(REPO_ROOT / "results/scientific_finding")
    )
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--seeds", default="1234,2027,3407")
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--skip-completed", action="store_true")
    return parser.parse_args()


def parse_csv(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    locked_root = Path(args.locked_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "logs").mkdir(exist_ok=True)
    devices: queue.Queue[str] = queue.Queue()
    for value in parse_csv(args.gpus):
        devices.put(value if value.startswith("cuda:") else f"cuda:{value}")
    categories = parse_csv(args.categories)
    seeds = [int(value) for value in parse_csv(args.seeds)]
    jobs = [(category, seed) for category in categories for seed in seeds]

    def worker(item: tuple[str, int]) -> dict:
        category, seed = item
        device = devices.get()
        try:
            category_root = CATEGORIES[category]
            output_dir = output_root / "jobs" / category / f"seed{seed}"
            summary = output_dir / "summary.json"
            if args.skip_completed and summary.exists():
                return {"category": category, "seed": seed, "device": device, "status": "skipped"}
            output_dir.mkdir(parents=True, exist_ok=True)
            command = [
                args.python_bin,
                str(SRC_DIR / "run_store_heterogeneity_channel_job.py"),
                "--category", category,
                "--panel-path", str(category_root / "category_store_week_panel.csv"),
                "--splits-path", str(category_root / "rolling_splits.json"),
                "--income-groups", str(locked_root / "store_income_groups.csv"),
                "--locked-job-dir", str(locked_root / "jobs" / category / f"seed{seed}"),
                "--output-dir", str(output_dir),
                "--seed", str(seed),
                "--device", device,
                "--torch-num-threads", str(args.torch_num_threads),
                "--torch-num-interop-threads", "1",
            ]
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(SRC_DIR)
            for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
                environment[name] = str(args.torch_num_threads)
            log_path = output_root / "logs" / f"{category}__seed{seed}.log"
            with log_path.open("w", encoding="utf-8") as handle:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            return {
                "category": category,
                "seed": seed,
                "device": device,
                "status": "complete" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "log": str(log_path),
            }
        finally:
            devices.put(device)

    results = []
    with ThreadPoolExecutor(max_workers=devices.qsize()) as executor:
        futures = [executor.submit(worker, item) for item in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[{len(results)}/{len(jobs)}] {result['category']} seed={result['seed']} "
                f"{result['status']} on {result['device']}",
                flush=True,
            )
    (output_root / "launcher_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    failures = [row for row in results if row["status"] == "failed"]
    if failures:
        raise RuntimeError(f"{len(failures)} channel recovery jobs failed")


if __name__ == "__main__":
    main()
