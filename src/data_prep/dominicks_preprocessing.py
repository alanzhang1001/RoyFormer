import csv
import json
import zipfile
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


NUMERIC_FALLBACK_COLUMNS = {
    "week",
    "store",
    "move",
    "price",
    "qty",
    "profit",
    "sale",
    "ok",
    "custcoun",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    return df


def _read_delimited_bytes(payload: bytes, suffix: str) -> pd.DataFrame:
    text = payload.decode("utf-8", errors="replace")
    sample = text[:4096]
    separators = [",", "\t", "|", ";"]
    chosen_sep = None
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(separators))
        chosen_sep = dialect.delimiter
    except csv.Error:
        for separator in separators:
            if separator in sample:
                chosen_sep = separator
                break

    if chosen_sep is not None:
        return pd.read_csv(StringIO(text), sep=chosen_sep)
    return pd.read_csv(StringIO(text), sep=r"\s+", engine="python")


def read_table_auto(path_like: str | Path) -> pd.DataFrame:
    path = Path(path_like)
    suffixes = [suffix.lower() for suffix in path.suffixes]

    if suffixes and suffixes[-1] == ".parquet":
        return normalize_columns(pd.read_parquet(path))
    if suffixes and suffixes[-1] == ".dta":
        return normalize_columns(pd.read_stata(path))
    if suffixes and suffixes[-1] in {".sas7bdat", ".xpt"}:
        return normalize_columns(pd.read_sas(path))
    if suffixes and suffixes[-1] in {".csv", ".txt", ".dat", ".tsv"}:
        payload = path.read_bytes()
        return normalize_columns(_read_delimited_bytes(payload, suffixes[-1]))
    if suffixes and suffixes[-1] == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [
                name
                for name in archive.namelist()
                if not name.endswith("/")
                and Path(name).suffix.lower() in {".csv", ".txt", ".dat", ".tsv", ".dta", ".sas7bdat", ".xpt"}
            ]
            if not members:
                raise FileNotFoundError(f"No supported data files found inside zip archive: {path}")
            member = members[0]
            payload = archive.read(member)
            member_suffix = Path(member).suffix.lower()
            if member_suffix in {".csv", ".txt", ".dat", ".tsv"}:
                return normalize_columns(_read_delimited_bytes(payload, member_suffix))
            if member_suffix == ".dta":
                return normalize_columns(pd.read_stata(BytesIO(payload)))
            return normalize_columns(pd.read_sas(BytesIO(payload)))

    raise ValueError(f"Unsupported input format: {path}")


def coerce_numeric_columns(df: pd.DataFrame, extra_columns: Iterable[str] = ()) -> pd.DataFrame:
    df = df.copy()
    for column in set(NUMERIC_FALLBACK_COLUMNS).union(extra_columns):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def ensure_columns(df: pd.DataFrame, required_columns: Iterable[str], table_name: str) -> None:
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def filter_upc_table(
    upc_df: pd.DataFrame,
    filter_column: str | None,
    filter_value: str | None,
) -> pd.DataFrame:
    if not filter_column or filter_value is None:
        return upc_df.copy()
    filter_column = filter_column.lower()
    if filter_column not in upc_df.columns:
        raise ValueError(f"UPC table does not contain filter column `{filter_column}`.")
    return upc_df.loc[upc_df[filter_column].astype(str) == str(filter_value)].copy()


def aggregate_customer_counts(
    ccount_df: pd.DataFrame,
    store_col: str = "store",
    week_col: str = "week",
    customer_count_col: str = "custcoun",
) -> pd.DataFrame:
    ensure_columns(ccount_df, [store_col, week_col, customer_count_col], "customer-count table")
    ccount_df = ccount_df.copy()
    sales_columns = [
        column
        for column in ccount_df.columns
        if column not in {store_col, week_col, "date"} and pd.api.types.is_numeric_dtype(ccount_df[column])
    ]
    grouped = (
        ccount_df.groupby([store_col, week_col], as_index=False)[sales_columns]
        .sum(min_count=1)
        .rename(columns={customer_count_col: "customer_count"})
    )
    return grouped


def build_item_universe(
    movement_df: pd.DataFrame,
    item_col: str,
    week_col: str,
    sales_col: str,
    top_n: int,
    min_week_coverage: float,
) -> pd.DataFrame:
    item_stats = (
        movement_df.groupby(item_col)
        .agg(
            total_sales=(sales_col, "sum"),
            active_weeks=(week_col, "nunique"),
        )
        .reset_index()
    )
    total_weeks = movement_df[week_col].nunique()
    item_stats["week_coverage"] = item_stats["active_weeks"] / max(1, total_weeks)
    stable = item_stats.loc[item_stats["week_coverage"] >= min_week_coverage].copy()
    if stable.empty:
        raise ValueError(
            "No items met the week coverage threshold. Lower `min_week_coverage` or inspect the raw category data."
        )
    stable = stable.sort_values(["total_sales", item_col], ascending=[False, True]).reset_index(drop=True)
    selected = stable.head(top_n).copy()
    if len(selected) < top_n:
        raise ValueError(
            f"Only {len(selected)} items met the design-period coverage threshold; "
            f"{top_n} are required for a fixed item universe."
        )
    return selected


def fill_dense_prices(
    dense_df: pd.DataFrame,
    design_weeks: Iterable[int],
    item_col: str,
    store_col: str,
    week_col: str,
    price_col: str,
) -> pd.DataFrame:
    dense_df = dense_df.copy()
    design_weeks = sorted(int(week) for week in design_weeks)
    if not design_weeks:
        raise ValueError("At least one design week is required for causal price imputation.")
    design_end_week = int(design_weeks[-1])
    dense_df["price_missing_raw"] = dense_df[price_col].isna().astype(np.int8)
    design_mask = dense_df[week_col].isin(design_weeks)
    design_prices = dense_df.loc[design_mask & dense_df[price_col].notna(), [item_col, price_col]]
    item_medians = design_prices.groupby(item_col)[price_col].median()
    global_median = float(design_prices[price_col].median())
    if not np.isfinite(global_median):
        raise ValueError("The design period contains no valid prices for fallback imputation.")

    dense_df = dense_df.sort_values([item_col, store_col, week_col]).reset_index(drop=True)
    filled_groups = []
    for (item_value, _store_value), group in dense_df.groupby([item_col, store_col], sort=False):
        fallback = float(item_medians.get(item_value, np.nan))
        fallback_method = "design_item_median"
        if not np.isfinite(fallback):
            fallback = global_median
            fallback_method = "design_global_median"
        group = group.copy()
        raw_observed = group[price_col].notna()
        source_week = group[week_col].where(raw_observed).ffill()
        group[price_col] = group[price_col].ffill()

        historical_fill = ~raw_observed & group[price_col].notna()
        fallback_fill = group[price_col].isna()
        group.loc[fallback_fill, price_col] = fallback
        source_week.loc[fallback_fill] = design_end_week

        method = pd.Series("observed", index=group.index, dtype="object")
        method.loc[historical_fill] = "historical_ffill"
        method.loc[fallback_fill] = fallback_method
        group["price_imputation_method"] = method
        group["price_source_max_week"] = source_week.astype(np.int64)
        filled_groups.append(group)

    dense_df = pd.concat(filled_groups, ignore_index=True)
    dense_df["price_imputed"] = dense_df["price_missing_raw"].astype(np.int8)
    analysis_mask = ~dense_df[week_col].isin(design_weeks)
    if (dense_df.loc[analysis_mask, "price_source_max_week"] > dense_df.loc[analysis_mask, week_col]).any():
        raise AssertionError("Causal price imputation used a future source week.")
    return dense_df


def densify_store_week_item_panel(
    movement_df: pd.DataFrame,
    selected_items: pd.DataFrame,
    item_col: str,
    store_col: str,
    week_col: str,
    stores: Iterable | None = None,
    weeks: Iterable[int] | None = None,
) -> pd.DataFrame:
    if stores is None:
        stores = movement_df[store_col].dropna().unique()
    if weeks is None:
        weeks = movement_df[week_col].dropna().unique()
    stores = np.sort(np.asarray(list(stores)))
    weeks = np.sort(np.asarray(list(weeks)))
    items = selected_items[item_col].tolist()

    dense_index = pd.MultiIndex.from_product(
        [stores, weeks, items],
        names=[store_col, week_col, item_col],
    )
    base = pd.DataFrame(index=dense_index).reset_index()
    dense_df = base.merge(
        movement_df,
        on=[store_col, week_col, item_col],
        how="left",
        validate="one_to_one",
    )
    return dense_df


def aggregate_movement(
    movement_df: pd.DataFrame,
    item_col: str,
    store_col: str,
    week_col: str,
) -> pd.DataFrame:
    ensure_columns(movement_df, [item_col, store_col, week_col, "move", "price", "qty"], "movement table")
    movement_df = movement_df.copy()
    if "ok" in movement_df.columns:
        movement_df = movement_df.loc[movement_df["ok"].fillna(1) != 0].copy()

    movement_df["bundle_size"] = pd.to_numeric(movement_df["qty"], errors="coerce")
    movement_df = movement_df.loc[movement_df["bundle_size"] > 0].copy()
    movement_df["units_sold"] = pd.to_numeric(movement_df["move"], errors="coerce").fillna(0.0)
    movement_df["price_bundle"] = pd.to_numeric(movement_df["price"], errors="coerce")
    movement_df["unit_price_raw"] = movement_df["price_bundle"] / movement_df["bundle_size"]
    movement_df["sales"] = movement_df["unit_price_raw"] * movement_df["units_sold"]

    movement_df = movement_df.loc[movement_df["sales"].notna()].copy()

    grouped = (
        movement_df.groupby([item_col, store_col, week_col], as_index=False)
        .agg(
            units_sold=("units_sold", "sum"),
            sales=("sales", "sum"),
            bundle_size=("bundle_size", "median"),
            observations=("units_sold", "size"),
            sale_flag=("sale", "max") if "sale" in movement_df.columns else ("units_sold", lambda s: np.nan),
        )
    )
    grouped["unit_price"] = grouped["sales"] / grouped["units_sold"].replace(0.0, np.nan)
    grouped.loc[grouped["units_sold"] <= 0, "unit_price"] = np.nan
    return grouped


def build_category_panel(
    dense_df: pd.DataFrame,
    selected_items: pd.DataFrame,
    item_col: str,
    store_col: str,
    week_col: str,
    include_customer_count: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    item_order = selected_items[item_col].tolist()
    records = []
    diagnostics = []

    dense_df = dense_df.sort_values([store_col, week_col, item_col]).reset_index(drop=True)

    for (store_value, week_value), group in dense_df.groupby([store_col, week_col], sort=False):
        group = group.set_index(item_col).reindex(item_order)
        price_vec = group["unit_price"].to_numpy(dtype=np.float64)
        qty_vec = group["units_sold"].fillna(0.0).to_numpy(dtype=np.float64)
        sales_vec = group["sales"].fillna(0.0).to_numpy(dtype=np.float64)
        observed_vec = (group["observations"].fillna(0.0).to_numpy(dtype=np.float64) > 0).astype(np.int8)
        price_imputed_vec = group["price_imputed"].fillna(0).to_numpy(dtype=np.int8)

        expenditure = float(np.nansum(sales_vec))
        shares = sales_vec / expenditure if expenditure > 0 else np.zeros_like(sales_vec)

        row = {
            store_col: store_value,
            week_col: int(week_value),
            "category_expenditure": expenditure,
            "observed_item_count": int(observed_vec.sum()),
            "imputed_price_count": int(price_imputed_vec.sum()),
        }
        if include_customer_count and "customer_count" in group.columns:
            customer_count = float(group["customer_count"].dropna().iloc[0]) if group["customer_count"].notna().any() else np.nan
            row["customer_count"] = customer_count
            row["category_expenditure_per_customer"] = (
                expenditure / customer_count if pd.notna(customer_count) and customer_count > 0 else np.nan
            )

        for idx, item_value in enumerate(item_order, start=1):
            column_stub = f"item_{idx:02d}"
            row[f"{column_stub}_id"] = item_value
            row[f"{column_stub}_price"] = float(price_vec[idx - 1])
            row[f"{column_stub}_qty"] = float(qty_vec[idx - 1])
            row[f"{column_stub}_share"] = float(shares[idx - 1])
            row[f"{column_stub}_observed"] = int(observed_vec[idx - 1])
            row[f"{column_stub}_price_imputed"] = int(price_imputed_vec[idx - 1])

        records.append(row)

        diagnostics.append(
            {
                store_col: store_value,
                week_col: int(week_value),
                "category_expenditure": expenditure,
                "share_sum": float(shares.sum()),
                "observed_item_count": int(observed_vec.sum()),
                "imputed_price_count": int(price_imputed_vec.sum()),
            }
        )

    return pd.DataFrame(records), pd.DataFrame(diagnostics)


def build_rolling_splits(
    panel_df: pd.DataFrame,
    week_col: str,
    train_window_size: int,
    val_window_size: int,
    test_window_size: int,
    step_size: int,
) -> list[dict]:
    all_weeks = sorted(int(week) for week in panel_df[week_col].dropna().unique())
    splits = []
    max_start = len(all_weeks) - train_window_size - val_window_size - test_window_size + 1
    for start in range(0, max(0, max_start), step_size):
        train_weeks = all_weeks[start : start + train_window_size]
        val_weeks = all_weeks[start + train_window_size : start + train_window_size + val_window_size]
        test_weeks = all_weeks[
            start + train_window_size + val_window_size : start + train_window_size + val_window_size + test_window_size
        ]
        splits.append(
            {
                "window_idx": len(splits) + 1,
                "train_weeks": train_weeks,
                "val_weeks": val_weeks,
                "test_weeks": test_weeks,
            }
        )
    return splits


@dataclass
class PrepArtifacts:
    movement_clean: pd.DataFrame
    selected_items: pd.DataFrame
    selected_stores: pd.DataFrame
    dense_panel: pd.DataFrame
    category_panel: pd.DataFrame
    diagnostics: pd.DataFrame
    price_imputation_audit: pd.DataFrame
    rolling_splits: list[dict]
    design_weeks: list[int]
    analysis_weeks: list[int]


def run_full_preprocessing(
    movement_df: pd.DataFrame,
    upc_df: pd.DataFrame | None,
    ccount_df: pd.DataFrame | None,
    demo_df: pd.DataFrame | None,
    item_col: str,
    store_col: str,
    week_col: str,
    top_n_items: int,
    min_week_coverage: float,
    design_window_size: int,
    train_window_size: int,
    val_window_size: int,
    test_window_size: int,
    step_size: int,
) -> PrepArtifacts:
    movement_df = aggregate_movement(
        movement_df=movement_df,
        item_col=item_col,
        store_col=store_col,
        week_col=week_col,
    )

    if upc_df is not None and item_col in upc_df.columns:
        upc_columns = [column for column in upc_df.columns if column != item_col]
        movement_df = movement_df.merge(
            upc_df[[item_col] + upc_columns].drop_duplicates(subset=[item_col]),
            on=item_col,
            how="left",
        )

    all_weeks = sorted(int(week) for week in movement_df[week_col].dropna().unique())
    minimum_required = design_window_size + train_window_size + val_window_size + test_window_size
    if design_window_size <= 0:
        raise ValueError("design_window_size must be positive.")
    if len(all_weeks) < minimum_required:
        raise ValueError(
            f"Need at least {minimum_required} unique weeks for design and one rolling split; "
            f"found {len(all_weeks)}."
        )
    design_weeks = all_weeks[:design_window_size]
    analysis_weeks = all_weeks[design_window_size:]
    design_movement = movement_df.loc[movement_df[week_col].isin(design_weeks)].copy()

    selected_items = build_item_universe(
        movement_df=design_movement,
        item_col=item_col,
        week_col=week_col,
        sales_col="sales",
        top_n=top_n_items,
        min_week_coverage=min_week_coverage,
    )
    selected_items = selected_items.rename(
        columns={
            "total_sales": "design_total_sales",
            "active_weeks": "design_active_weeks",
            "week_coverage": "design_week_coverage",
        }
    )
    selected_items["selection_start_week"] = int(design_weeks[0])
    selected_items["selection_end_week"] = int(design_weeks[-1])
    selected_items["selection_week_count"] = int(len(design_weeks))

    design_selected = design_movement.loc[design_movement[item_col].isin(selected_items[item_col])].copy()
    selected_store_values = np.sort(design_selected[store_col].dropna().unique())
    if len(selected_store_values) == 0:
        raise ValueError("No stores carried the selected items during the design period.")
    selected_stores = pd.DataFrame({store_col: selected_store_values})

    movement_selected = movement_df.loc[
        movement_df[item_col].isin(selected_items[item_col])
        & movement_df[store_col].isin(selected_store_values)
    ].copy()
    dense_df = densify_store_week_item_panel(
        movement_df=movement_selected,
        selected_items=selected_items,
        item_col=item_col,
        store_col=store_col,
        week_col=week_col,
        stores=selected_store_values,
        weeks=all_weeks,
    )
    dense_df = fill_dense_prices(
        dense_df=dense_df,
        design_weeks=design_weeks,
        item_col=item_col,
        store_col=store_col,
        week_col=week_col,
        price_col="unit_price",
    )

    if ccount_df is not None:
        weekly_counts = aggregate_customer_counts(ccount_df, store_col=store_col, week_col=week_col)
        dense_df = dense_df.merge(weekly_counts, on=[store_col, week_col], how="left")

    dense_df = dense_df.loc[dense_df[week_col].isin(analysis_weeks)].copy()
    price_imputation_audit = (
        dense_df.groupby("price_imputation_method", as_index=False)
        .agg(
            rows=("unit_price", "size"),
            earliest_row_week=(week_col, "min"),
            latest_row_week=(week_col, "max"),
            latest_source_week=("price_source_max_week", "max"),
        )
    )

    category_panel, diagnostics = build_category_panel(
        dense_df=dense_df,
        selected_items=selected_items,
        item_col=item_col,
        store_col=store_col,
        week_col=week_col,
        include_customer_count=ccount_df is not None,
    )

    if demo_df is not None and store_col in demo_df.columns:
        demo_cols = [column for column in demo_df.columns if column != store_col]
        category_panel = category_panel.merge(
            demo_df[[store_col] + demo_cols].drop_duplicates(subset=[store_col]),
            on=store_col,
            how="left",
        )

    rolling_splits = build_rolling_splits(
        panel_df=category_panel,
        week_col=week_col,
        train_window_size=train_window_size,
        val_window_size=val_window_size,
        test_window_size=test_window_size,
        step_size=step_size,
    )

    return PrepArtifacts(
        movement_clean=movement_selected,
        selected_items=selected_items,
        selected_stores=selected_stores,
        dense_panel=dense_df,
        category_panel=category_panel,
        diagnostics=diagnostics,
        price_imputation_audit=price_imputation_audit,
        rolling_splits=rolling_splits,
        design_weeks=design_weeks,
        analysis_weeks=analysis_weeks,
    )


def write_artifacts(output_dir: str | Path, artifacts: PrepArtifacts, metadata: dict) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts.movement_clean.to_csv(output_dir / "movement_clean_selected_items.csv", index=False)
    artifacts.selected_items.to_csv(output_dir / "selected_items.csv", index=False)
    artifacts.selected_stores.to_csv(output_dir / "selected_stores.csv", index=False)
    artifacts.dense_panel.to_csv(output_dir / "dense_store_week_item_panel.csv", index=False)
    artifacts.category_panel.to_csv(output_dir / "category_store_week_panel.csv", index=False)
    artifacts.diagnostics.to_csv(output_dir / "panel_diagnostics.csv", index=False)
    artifacts.price_imputation_audit.to_csv(output_dir / "price_imputation_audit.csv", index=False)
    (output_dir / "rolling_splits.json").write_text(json.dumps(artifacts.rolling_splits, indent=2), encoding="utf-8")
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
