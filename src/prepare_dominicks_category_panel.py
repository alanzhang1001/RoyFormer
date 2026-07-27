import argparse
from datetime import datetime
from pathlib import Path

from _paths import REPO_ROOT
from data_prep.dominicks_preprocessing import (
    coerce_numeric_columns,
    filter_upc_table,
    normalize_columns,
    read_table_auto,
    run_full_preprocessing,
    write_artifacts,
)


def portable_input_path(value: str) -> str:
    """Record a reproducible path without leaking a user's home directory."""
    if not value:
        return ""
    path = Path(value)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare a Dominick's category-store-week panel for CESFormer."
    )
    parser.add_argument("--movement-path", required=True)
    parser.add_argument("--upc-path", default="")
    parser.add_argument("--customer-count-path", default="")
    parser.add_argument("--demographics-path", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--item-col", default="upc")
    parser.add_argument("--store-col", default="store")
    parser.add_argument("--week-col", default="week")
    parser.add_argument("--upc-filter-col", default="")
    parser.add_argument("--upc-filter-value", default="")
    parser.add_argument("--top-n-items", type=int, default=20)
    parser.add_argument("--min-week-coverage", type=float, default=0.6)
    parser.add_argument(
        "--design-window-size",
        type=int,
        default=52,
        help="Earliest pre-evaluation weeks used once to fix UPC/store universes and price fallbacks.",
    )
    parser.add_argument("--train-window-size", type=int, default=40)
    parser.add_argument("--val-window-size", type=int, default=6)
    parser.add_argument("--test-window-size", type=int, default=6)
    parser.add_argument("--step-size", type=int, default=26)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    item_col = args.item_col.lower()
    store_col = args.store_col.lower()
    week_col = args.week_col.lower()

    movement_df = coerce_numeric_columns(normalize_columns(read_table_auto(args.movement_path)))
    upc_df = None
    if args.upc_path:
        upc_df = normalize_columns(read_table_auto(args.upc_path))
        if args.upc_filter_col and args.upc_filter_value:
            upc_df = filter_upc_table(upc_df, args.upc_filter_col, args.upc_filter_value)

    ccount_df = None
    if args.customer_count_path:
        ccount_df = coerce_numeric_columns(normalize_columns(read_table_auto(args.customer_count_path)))

    demo_df = None
    if args.demographics_path:
        demo_df = coerce_numeric_columns(normalize_columns(read_table_auto(args.demographics_path)))

    artifacts = run_full_preprocessing(
        movement_df=movement_df,
        upc_df=upc_df,
        ccount_df=ccount_df,
        demo_df=demo_df,
        item_col=item_col,
        store_col=store_col,
        week_col=week_col,
        top_n_items=args.top_n_items,
        min_week_coverage=args.min_week_coverage,
        design_window_size=args.design_window_size,
        train_window_size=args.train_window_size,
        val_window_size=args.val_window_size,
        test_window_size=args.test_window_size,
        step_size=args.step_size,
    )

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "movement_path": portable_input_path(args.movement_path),
        "upc_path": portable_input_path(args.upc_path),
        "customer_count_path": portable_input_path(args.customer_count_path),
        "demographics_path": portable_input_path(args.demographics_path),
        "item_col": item_col,
        "store_col": store_col,
        "week_col": week_col,
        "top_n_items": args.top_n_items,
        "min_week_coverage": args.min_week_coverage,
        "design_window_size": args.design_window_size,
        "design_start_week": int(artifacts.design_weeks[0]),
        "design_end_week": int(artifacts.design_weeks[-1]),
        "analysis_start_week": int(artifacts.analysis_weeks[0]),
        "item_universe_scope": "pre_evaluation_design_period",
        "item_ranking_metric": "design_period_total_sales_after_week_coverage_filter",
        "store_universe_scope": "pre_evaluation_design_period",
        "price_imputation": "historical_ffill_then_design_period_median",
        "future_backfill_enabled": False,
        "train_window_size": args.train_window_size,
        "val_window_size": args.val_window_size,
        "test_window_size": args.test_window_size,
        "step_size": args.step_size,
        "num_selected_items": int(len(artifacts.selected_items)),
        "num_selected_stores": int(len(artifacts.selected_stores)),
        "num_store_weeks": int(len(artifacts.category_panel)),
        "num_rolling_windows": int(len(artifacts.rolling_splits)),
    }

    write_artifacts(output_dir=output_dir, artifacts=artifacts, metadata=metadata)

    print(f"[Saved] {output_dir}")
    print(
        "[Summary] "
        f"items={metadata['num_selected_items']} | "
        f"store_weeks={metadata['num_store_weeks']} | "
        f"rolling_windows={metadata['num_rolling_windows']}"
    )
    print(
        "[Diagnostics] "
        f"mean_share_sum={artifacts.diagnostics['share_sum'].mean():.6f} | "
        f"mean_observed_items={artifacts.diagnostics['observed_item_count'].mean():.2f} | "
        f"mean_imputed_prices={artifacts.diagnostics['imputed_price_count'].mean():.2f}"
    )


if __name__ == "__main__":
    main()
