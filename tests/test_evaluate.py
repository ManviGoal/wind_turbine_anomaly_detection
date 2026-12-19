import unittest

import pandas as pd

from wind_turbine_anomaly.evaluate import evaluate_dataset, exclude_downtime_rows


class AlarmPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.event = pd.Series({"event_label": "normal"})

    def scores(self, rows):
        return pd.DataFrame({
            "row": rows,
            "ts": pd.date_range("2023-01-01", periods=len(rows), freq="10min"),
            "score": [2.0] * len(rows),
            "thr": [1.0] * len(rows),
        })

    def test_alarm_requires_contiguous_source_rows(self):
        result = evaluate_dataset(self.scores([0, 2]), self.event, persist=2)
        self.assertEqual(result["false_alarms"], 0)

    def test_alarm_fires_after_persistent_contiguous_exceedances(self):
        result = evaluate_dataset(self.scores([0, 1]), self.event, persist=2)
        self.assertEqual(result["false_alarms"], 1)

    def test_summary_reports_alarm_metrics_without_downtime(self):
        from wind_turbine_anomaly.evaluate import summarise

        scored = self.scores([0, 1, 2])
        scored["status"] = [0, 4, 0]
        all_rows = evaluate_dataset(scored, self.event, persist=2)
        no_downtime = evaluate_dataset(
            scored[scored.status != 4], self.event, persist=2
        )
        row = {
            "event_label": "normal",
            **all_rows,
            **{f"without_downtime_{key}": value for key, value in no_downtime.items()},
        }

        summary = summarise(pd.DataFrame([row]))

        self.assertEqual(summary["false_alarms"], 1)
        self.assertEqual(summary["without_downtime_false_alarms"], 0)

    def test_downtime_exclusion_keeps_service_rows(self):
        scored = self.scores([0, 1])
        scored["status"] = [3, 4]

        filtered = exclude_downtime_rows(scored)

        self.assertEqual(filtered.status.tolist(), [3])


if __name__ == "__main__":
    unittest.main()
