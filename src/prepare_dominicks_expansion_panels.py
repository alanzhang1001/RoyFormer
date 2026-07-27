"""Sequentially prepare the newly downloaded Dominick's category panels."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from _paths import RAW_DIR, REAL_DIR, SRC_DIR
from category_config import CATEGORY_SPECS


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare expanded Dominick's top-20 panels sequentially.")
    parser.add_argument("--categories", default=",".join(CATEGORY_SPECS))
    parser.add_argument("--top-n-items", type=int, default=20)
    parser.add_argument("--min-week-coverage", type=float, default=0.60)
    parser.add_argument("--design-window-size", type=int, default=52)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--python-bin", default=sys.executable)
    return parser.parse_args()


def main():
    args = parse_args()
    selected = [value.strip() for value in args.categories.split(",") if value.strip()]
    unknown = [value for value in selected if value not in CATEGORY_SPECS]
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}")
    raw = RAW_DIR / "dominicks"
    for key in selected:
        code, label = CATEGORY_SPECS[key]
        output = REAL_DIR / f"dominicks/{code}_top{args.top_n_items}"
        if args.skip_completed and (output / "metadata.json").exists():
            print(f"[Skip] {label}: {output}", flush=True)
            continue
        cmd = [
            args.python_bin, str(SRC_DIR / "prepare_dominicks_category_panel.py"),
            "--movement-path", str(raw / f"w{code}.zip"),
            "--upc-path", str(raw / f"upc{code}.csv"),
            "--customer-count-path", str(raw / "ccount_stata.zip"),
            "--demographics-path", str(raw / "demo_stata.zip"),
            "--output-dir", str(output),
            "--top-n-items", str(args.top_n_items),
            "--min-week-coverage", str(args.min_week_coverage),
            "--design-window-size", str(args.design_window_size),
            "--train-window-size", "40", "--val-window-size", "6",
            "--test-window-size", "6", "--step-size", "26",
        ]
        print(f"[Prepare] {label} -> {output}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
