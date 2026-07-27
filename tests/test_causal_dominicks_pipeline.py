import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data_prep.dominicks_preprocessing import run_full_preprocessing, write_artifacts
from run_real_data_baselines import PanelArrays, recursive_delta_predictions
from train_cesformer import RealModelArrays, evaluate_test_block


class CausalDominicksPreprocessingTest(unittest.TestCase):
    def build_movement(self) -> pd.DataFrame:
        rows = []
        for week in range(1, 13):
            if week != 5:
                rows.append(
                    {
                        "upc": 101,
                        "store": 1,
                        "week": week,
                        "move": 10,
                        "price": 10 if week <= 4 else 99,
                        "qty": 1,
                    }
                )
            rows.append(
                {"upc": 101, "store": 2, "week": week, "move": 5, "price": 11, "qty": 1}
            )
            rows.append(
                {"upc": 202, "store": 1, "week": week, "move": 8, "price": 5, "qty": 1}
            )
            if week >= 6:
                rows.append(
                    {"upc": 202, "store": 2, "week": week, "move": 7, "price": 77, "qty": 1}
                )
            if week >= 5:
                rows.append(
                    {"upc": 303, "store": 1, "week": week, "move": 1000, "price": 20, "qty": 1}
                )
        return pd.DataFrame(rows)

    def test_design_period_selection_and_causal_price_fill(self):
        artifacts = run_full_preprocessing(
            movement_df=self.build_movement(),
            upc_df=None,
            ccount_df=None,
            demo_df=None,
            item_col="upc",
            store_col="store",
            week_col="week",
            top_n_items=2,
            min_week_coverage=0.75,
            design_window_size=4,
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=2,
        )

        self.assertEqual(set(artifacts.selected_items["upc"]), {101, 202})
        self.assertNotIn(303, set(artifacts.selected_items["upc"]))
        self.assertEqual(artifacts.design_weeks, [1, 2, 3, 4])
        self.assertEqual(int(artifacts.category_panel["week"].min()), 5)
        self.assertEqual(artifacts.rolling_splits[0]["train_weeks"], [5, 6])

        dense = artifacts.dense_panel
        historical = dense.loc[
            (dense["store"] == 1) & (dense["week"] == 5) & (dense["upc"] == 101)
        ].iloc[0]
        self.assertEqual(float(historical["unit_price"]), 10.0)
        self.assertEqual(historical["price_imputation_method"], "historical_ffill")
        self.assertEqual(int(historical["price_source_max_week"]), 4)

        fallback = dense.loc[
            (dense["store"] == 2) & (dense["week"] == 5) & (dense["upc"] == 202)
        ].iloc[0]
        self.assertEqual(float(fallback["unit_price"]), 5.0)
        self.assertEqual(fallback["price_imputation_method"], "design_item_median")
        self.assertEqual(int(fallback["price_source_max_week"]), 4)
        self.assertTrue((dense["price_source_max_week"] <= dense["week"]).all())

        with tempfile.TemporaryDirectory() as temp_dir:
            write_artifacts(temp_dir, artifacts, {"test": True})
            self.assertTrue((Path(temp_dir) / "selected_stores.csv").exists())
            self.assertTrue((Path(temp_dir) / "price_imputation_audit.csv").exists())


class RecursiveTestLagTest(unittest.TestCase):
    def test_recursive_mode_does_not_read_prior_test_outcomes(self):
        arrays = PanelArrays(
            panel=pd.DataFrame(),
            item_ids=["a", "b"],
            price_cols=[],
            qty_cols=[],
            share_cols=["share_a", "share_b"],
            observed_cols=[],
            price_imputed_cols=[],
            lag_share_cols=["lag_a", "lag_b"],
            lag_price_cols=[],
            store_dummy_cols=[],
            feature_cols=[],
        )
        test_df = pd.DataFrame(
            {
                "store": [1, 1, 1],
                "week": [10, 11, 12],
                "lag_a": [0.25, 0.90, 0.10],
                "lag_b": [0.75, 0.10, 0.90],
            }
        )
        recursive = recursive_delta_predictions(
            test_df,
            arrays,
            fallback_share=np.array([0.5, 0.5]),
            lag_mode="recursive",
        )
        observed = recursive_delta_predictions(
            test_df,
            arrays,
            fallback_share=np.array([0.5, 0.5]),
            lag_mode="observed",
        )
        np.testing.assert_allclose(recursive, np.array([[0.25, 0.75]] * 3))
        np.testing.assert_allclose(observed[1], np.array([0.90, 0.10]))

    def test_cesformer_recursive_test_block_uses_predictions(self):
        class LagModel(torch.nn.Module):
            def forward(self, _x, _store_mean_prior, lag_prior):
                return lag_prior / lag_prior.sum(dim=1, keepdim=True)

        arrays = RealModelArrays(
            panel=pd.DataFrame(),
            item_ids=["a", "b"],
            price_cols=["price_a", "price_b"],
            qty_cols=["qty_a", "qty_b"],
            share_cols=["share_a", "share_b"],
            lag_share_cols=["lag_a", "lag_b"],
            store_mean_cols=["store_a", "store_b"],
            history_share_cols=[],
            feature_cols=["lag_a", "lag_b"],
        )
        test_df = pd.DataFrame(
            {
                "store": [1, 1, 1],
                "week": [10, 11, 12],
                "price_a": [1.0, 1.0, 1.0],
                "price_b": [1.0, 1.0, 1.0],
                "qty_a": [0.25, 0.90, 0.10],
                "qty_b": [0.75, 0.10, 0.90],
                "share_a": [0.25, 0.90, 0.10],
                "share_b": [0.75, 0.10, 0.90],
                "lag_a": [0.25, 0.90, 0.10],
                "lag_b": [0.75, 0.10, 0.90],
                "store_a": [0.5, 0.5, 0.5],
                "store_b": [0.5, 0.5, 0.5],
                "category_expenditure": [1.0, 1.0, 1.0],
                "customer_count_filled": [1.0, 1.0, 1.0],
            }
        )
        _metrics, predictions = evaluate_test_block(
            LagModel(),
            arrays,
            test_df,
            sigma=2.0,
            batch_size=8,
            device=torch.device("cpu"),
            lag_mode="recursive",
        )
        np.testing.assert_array_equal(predictions["pred_top1_item"].to_numpy(), np.array([1, 1, 1]))


if __name__ == "__main__":
    unittest.main()
