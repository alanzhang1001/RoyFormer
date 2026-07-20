"""Download Dominick's category movement and UPC files from the official host."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from _paths import RAW_DIR
from category_config import CATEGORY_SPECS


BASE = "https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download official Dominick's movement and UPC files for selected categories."
    )
    parser.add_argument("--categories", default=",".join(CATEGORY_SPECS))
    parser.add_argument("--destination", default=str(RAW_DIR / "dominicks"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def download(url: str, target: Path, overwrite: bool) -> None:
    if target.exists() and target.stat().st_size > 0 and not overwrite:
        print(f"[skip] {target}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"[download] {url} -> {target}", flush=True)
    urllib.request.urlretrieve(url, partial)
    partial.replace(target)


def main():
    args = parse_args()
    selected = [value.strip() for value in args.categories.split(",") if value.strip()]
    unknown = sorted(set(selected) - set(CATEGORY_SPECS))
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}")
    destination = Path(args.destination)
    for category in selected:
        code, _ = CATEGORY_SPECS[category]
        movement_source = "wana_csv.zip" if code == "ana" else f"w{code}.zip"
        download(
            f"{BASE}/movement_csv-files/{movement_source}",
            destination / f"w{code}.zip",
            args.overwrite,
        )
        download(
            f"{BASE}/upc_csv-files/upc{code}.csv",
            destination / f"upc{code}.csv",
            args.overwrite,
        )
    print(
        "[note] Download ccount_stata.zip and demo_stata.zip from the official "
        "Dominick's data page and place them in the same directory.",
        flush=True,
    )


if __name__ == "__main__":
    main()

