import unittest
from unittest.mock import patch

import pandas as pd

from wind_turbine_anomaly.rq1_experiment import (
    DEFAULT_CONFIG,
    choose_action,
    fit_bundle,
    input_drift_z,
    simulate_dataset,
)
from wind_turbine_anomaly.scaling import (
    is_near_constant,
    relative_std_floor,
    std_with_floor,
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
        config = {**DEFAULT_CONFIG, "drift_trigger_threshold": 1.2}
        self.assertEqual(
            choose_action("drift_triggered", False, 1.0, True, True, False, config),
            "none",
        )
        self.assertEqual(
            choose_action("drift_triggered", False, 1.2, True, True, False, config),
            "retrain",
        )

    def test_scale_floor_tracks_reference_range_and_detects_constant_targets(self):
        self.assertAlmostEqual(relative_std_floor(pd.Series([0.0, 10.0])), 0.1)
        self.assertAlmostEqual(
            std_with_floor(pd.Series([1.0, 1.0]), pd.Series([0.0, 10.0])),
            0.1,
        )
        self.assertTrue(is_near_constant(pd.Series([2.0, 2.0, 2.0])))
        self.assertFalse(is_near_constant(pd.Series([0.0, 10.0])))

    def test_input_drift_uses_average_of_top_three_feature_shifts(self):
        bundle = {
            "features": ["a", "b", "c", "d"],
            "input_mu": dict.fromkeys(["a", "b", "c", "d"], 0.0),
            "input_sd": dict.fromkeys(["a", "b", "c", "d"], 1.0),
        }
        batch = pd.DataFrame({"a": [10.0], "b": [8.0], "c": [6.0], "d": [0.0]})

        self.assertAlmostEqual(input_drift_z(bundle, batch), 8.0)

    def test_input_drift_ignores_near_constant_features(self):
        bundle = {
            "features": ["constant", "a", "b", "c"],
            "drift_features": ["a", "b", "c"],
            "input_mu": {"constant": 0.0, "a": 0.0, "b": 0.0, "c": 0.0},
            "input_sd": {"constant": 1e-12, "a": 1.0, "b": 1.0, "c": 1.0},
        }
        batch = pd.DataFrame({
            "constant": [100.0],
            "a": [1.0],
            "b": [1.0],
            "c": [1.0],
        })

        self.assertAlmostEqual(input_drift_z(bundle, batch), 1.0)

    def test_refit_drops_near_constant_targets_and_uses_range_floor(self):
        x = pd.Series(range(1200), dtype=float)
        history = pd.DataFrame({
            "x": x,
            "constant": [4.0] * len(x),
            "variable": x * 0.1,
        })
        template = {
            "targets": ["constant", "variable"],
            "feats": {"constant": ["x"], "variable": ["x"]},
            "models": {
                "constant": ConstantModel(),
                "variable": ConstantModel(),
            },
            "mu": {"constant": 0.0, "variable": 0.0},
            "sd": {"constant": 1.0, "variable": 1.0},
            "features": ["x"],
            "window": 10,
        }

        updated = fit_bundle(history, template, 0.7, 1, 1.2, 3.0, 1000)

        self.assertEqual(updated["targets"], ["variable"])
        self.assertGreaterEqual(
            updated["sd"]["variable"],
            relative_std_floor(history.iloc[:840:1]["variable"]),
        )
        self.assertGreater(updated["prior_model_calibration_z"], 5.0)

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

    def test_partial_day_below_minimum_rows_skips_policy_decision(self):
        frame = pd.DataFrame({
            "dataset_id": [10] * 145,
            "row": range(145),
            "ts": list(pd.date_range("2023-01-01", periods=144, freq="10min"))
                  + [pd.Timestamp("2023-01-03")],
            "split": ["train"] * 144 + ["prediction"],
            "status": [0] * 145,
            "is_normal_op": [True] * 145,
            "sensor": [1.0] * 145,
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

        _, _, decisions = simulate_dataset(
            frame, bundle, "drift_triggered", DEFAULT_CONFIG
        )

        self.assertTrue((decisions.loc[decisions.normal_rows < 72, "action"]
                         == "insufficient_daily_rows").all())

    def test_downtime_rows_do_not_trigger_normal_operation_fault_guard(self):
        timestamps = list(pd.date_range("2023-01-01", periods=144, freq="10min"))
        timestamps += list(pd.date_range("2023-01-02", periods=144, freq="10min"))
        frame = pd.DataFrame({
            "dataset_id": [10] * 288,
            "row": range(288),
            "ts": timestamps,
            "split": ["train"] * 144 + ["prediction"] * 144,
            "status": [0] * 216 + [4] * 72,
            "is_normal_op": [True] * 216 + [False] * 72,
            "sensor": [1.0] * 216 + [100.0] * 72,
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

        _, _, decisions = simulate_dataset(
            frame, bundle, "fault_aware_cost_aware", DEFAULT_CONFIG
        )
        prediction_day = decisions[decisions.day == pd.Timestamp("2023-01-02")].iloc[0]

        self.assertEqual(prediction_day.normal_rows, 72)
        self.assertFalse(prediction_day.fault_guard_active)
        self.assertLess(prediction_day.residual_drift_z, DEFAULT_CONFIG["fault_guard_z"])

    def test_developing_fault_veto_uses_prior_model_and_applies_only_to_proposed_policy(self):
        size = 1200
        x = pd.Series([float(i % 20) for i in range(size)])
        fault = pd.Series([0.0] * 840 + list(pd.Series(range(360), dtype=float) / 359 * 10))
        history = pd.DataFrame({
            "x": x,
            "sensor": x * 0.1 + fault,
            "drift": 0.0,
        })
        calibration_template = {
            "targets": ["sensor"],
            "feats": {"sensor": ["x"]},
            "models": {"sensor": ConstantModel()},
            "mu": {"sensor": 0.0},
            "sd": {"sensor": 1.0},
            "features": ["x", "drift"],
            "window": 10,
        }
        candidate = fit_bundle(
            history, calibration_template, 0.7, 1, 1.2, 3.0, 1000
        )
        self.assertIsNotNone(candidate)
        self.assertLess(candidate["candidate_calibration_fault_z"], DEFAULT_CONFIG["fault_guard_z"])
        self.assertGreaterEqual(candidate["prior_model_calibration_z"], DEFAULT_CONFIG["fault_guard_z"])

        size = 5000
        frame = pd.DataFrame({
            "dataset_id": [10] * size,
            "row": range(size),
            "ts": pd.date_range("2023-01-01", periods=size, freq="10min"),
            "split": ["train"] * size,
            "status": [0] * size,
            "is_normal_op": [True] * size,
            "sensor": [1.0] * size,
            "x": [float(i % 20) for i in range(size)],
            "drift": [100.0] * size,
        })
        bundle = {
            "models": {"sensor": ConstantModel()},
            "feats": {"sensor": []},
            "targets": ["sensor"],
            "features": ["x", "drift"],
            "drift_features": ["drift"],
            "mu": {"sensor": 0.0},
            "sd": {"sensor": 1.0},
            "thr": 10.0,
            "window": 2,
            "residual_history": {"sensor": [1.0]},
            "train_frac": 0.6,
            "cal_frac": 0.1,
            "subsample": 1,
            "thr_mult": 1.2,
            "k_floor": 3.0,
            "input_mu": {"drift": 0.0},
            "input_sd": {"drift": 1.0},
        }

        for policy, expected_status, veto_applied in (
            ("fault_aware_cost_aware", "rejected_calibration_fault", True),
            ("drift_triggered", "retrained", False),
        ):
            updates = []
            with patch(
                "wind_turbine_anomaly.rq1_experiment.fit_bundle",
                return_value=candidate,
            ):
                _, retrains, _ = simulate_dataset(
                    frame, bundle, policy, DEFAULT_CONFIG, on_update=updates.append
                )

            self.assertEqual(retrains.status.tolist(), [expected_status])
            self.assertTrue(retrains.iloc[0].calibration_veto_applied == veto_applied)
            self.assertTrue(retrains.iloc[0].calibration_guard_miss)
            self.assertEqual(
                retrains.iloc[0].candidate_calibration_fault_z,
                candidate["candidate_calibration_fault_z"],
            )
            self.assertEqual(
                retrains.iloc[0].prior_model_calibration_z,
                candidate["prior_model_calibration_z"],
            )
            self.assertEqual(
                retrains.iloc[0].calibration_fault_z,
                candidate["prior_model_calibration_z"],
            )
            self.assertEqual(
                any(update["type"] == "retraining_complete" for update in updates),
                not veto_applied,
            )

        separate_threshold_config = {
            **DEFAULT_CONFIG,
            "fault_guard_z": 4.0,
            "calibration_veto_z": 6.0,
        }
        near_threshold_candidate = {
            **candidate,
            "calibration_fault_z": 5.5,
            "prior_model_calibration_z": 5.5,
        }
        with patch(
            "wind_turbine_anomaly.rq1_experiment.fit_bundle",
            return_value=near_threshold_candidate,
        ):
            _, retrains, _ = simulate_dataset(
                frame,
                bundle,
                "fault_aware_cost_aware",
                separate_threshold_config,
            )

        self.assertEqual(retrains.status.tolist(), ["retrained"])
        self.assertFalse(retrains.iloc[0].calibration_fault_suspected)
        self.assertEqual(retrains.iloc[0].fault_guard_z, 4.0)
        self.assertEqual(retrains.iloc[0].calibration_veto_z, 6.0)


if __name__ == "__main__":
    unittest.main()
