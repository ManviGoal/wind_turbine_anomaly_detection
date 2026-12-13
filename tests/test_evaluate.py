import unittest

import pandas as pd

from wind_turbine_anomaly.evaluate import evaluate_dataset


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


if __name__ == "__main__":
    unittest.main()
