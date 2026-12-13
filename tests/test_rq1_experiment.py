import unittest

import pandas as pd

from wind_turbine_anomaly.rq1_experiment import (
    DEFAULT_CONFIG,
    choose_action,
    simulate_dataset,
)


class ConstantModel:
    def predict(self, features):
        return [0.0] * len(features)


class PolicyDecisionTests(unittest.TestCase):
    def test_static_never_retrains(self):
        self.assertEqual(
            choose_action("static", True, 5.0, False, True, True, DEFAULT_CONFIG),
            "none",
        )

    def test_fixed_schedule_ignores_drift(self):
        self.assertEqual(
            choose_action("fixed_schedule", False, 0.0, False, True, True, DEFAULT_CONFIG),
            "none",
        )
        self.assertEqual(
            choose_action("fixed_schedule", True, 0.0, True, False, False, DEFAULT_CONFIG),
            "retrain",
        )

    def test_naive_policy_ignores_fault_guard_and_cost_gate(self):
        self.assertEqual(
            choose_action("drift_triggered", False, 1.0, True, True, False, DEFAULT_CONFIG),
            "retrain",
        )

    def test_proposed_policy_requires_severity_guard_budget_and_cooldown(self):
        self.assertEqual(
            choose_action("fault_aware_cost_aware", False, 1.4, False, True, True, DEFAULT_CONFIG),
            "below_cost_gate",
        )
        self.assertEqual(
            choose_action("fault_aware_cost_aware", False, 1.5, True, True, True, DEFAULT_CONFIG),
            "blocked_fault_guard",
        )
        self.assertEqual(
            choose_action("fault_aware_cost_aware", False, 1.5, False, True, False, DEFAULT_CONFIG),
            "blocked_cost_budget",
        )
        self.assertEqual(
            choose_action("fault_aware_cost_aware", False, 1.5, False, False, True, DEFAULT_CONFIG),
            "blocked_cooldown",
        )
        self.assertEqual(
            choose_action("fault_aware_cost_aware", False, 1.5, False, True, True, DEFAULT_CONFIG),
            "retrain",
        )

    def test_prediction_rows_with_downtime_status_are_scored(self):
        frame = pd.DataFrame({
            "dataset_id": [10] * 13,
            "row": range(13),
            "ts": pd.date_range("2023-01-01", periods=13, freq="10min"),
            "split": ["train"] * 10 + ["prediction"] * 3,
            "status": [0] * 10 + [4] * 3,
            "is_normal_op": [True] * 10 + [False] * 3,
            "sensor": [1.0] * 13,
        })
        bundle = {
            "models": {"sensor": ConstantModel()},
            "feats": {"sensor": []},
            "targets": ["sensor"],
            "features": ["sensor"],
            "mu": {"sensor": 0.0},
            "sd": {"sensor": 1.0},
            "thr": 10.0,
            "window": 2,
            "residual_history": {"sensor": [1.0]},
            "train_frac": 0.5,
            "cal_frac": 0.2,
            "subsample": 1,
            "thr_mult": 1.2,
            "k_floor": 3.0,
            "input_mu": {"sensor": 1.0},
            "input_sd": {"sensor": 1.0},
        }

        updates = []
        scores, _, _ = simulate_dataset(
            frame, bundle, "static", DEFAULT_CONFIG, on_update=updates.append
        )
        prediction_scores = scores[scores.split == "prediction"]

        self.assertEqual(len(prediction_scores), 3)
        self.assertTrue((prediction_scores.status == 4).all())
        self.assertTrue(any(update["type"] == "day" for update in updates))


if __name__ == "__main__":
    unittest.main()
