import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "model-trainer"))

from model_metrics import best_model_name, percentile, regression_metrics  # noqa: E402


class ModelMetricsTest(unittest.TestCase):
    def test_distance_metrics_use_euclidean_meters(self) -> None:
        metrics, distances = regression_metrics([[0, 0], [0, 0]], [[3, 4], [6, 8]])
        self.assertEqual(distances, [5.0, 10.0])
        self.assertEqual(metrics["mean_distance_m"], 7.5)
        self.assertEqual(metrics["median_distance_m"], 7.5)
        self.assertAlmostEqual(metrics["rmse_x_m"], math.sqrt(22.5))
        self.assertAlmostEqual(metrics["rmse_y_m"], math.sqrt(40.0))

    def test_percentile_uses_linear_interpolation(self) -> None:
        self.assertEqual(percentile([0, 10], 0.90), 9.0)

    def test_metrics_do_not_require_sequence_truth_value(self) -> None:
        class AmbiguousSequence(list):
            def __bool__(self):
                raise ValueError("ambiguous truth value")

        metrics, distances = regression_metrics(
            AmbiguousSequence([[0.0, 0.0]]),
            AmbiguousSequence([[3.0, 4.0]]),
        )
        self.assertEqual(distances, [5.0])
        self.assertEqual(metrics["mean_distance_m"], 5.0)

    def test_best_model_uses_validation_mean_distance(self) -> None:
        metrics = {
            "first": {"mean_distance_m": 900.0},
            "second": {"mean_distance_m": 500.0},
        }
        self.assertEqual(best_model_name(metrics), "second")


if __name__ == "__main__":
    unittest.main()
