import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "dashboard"))

from inference_core import build_feature_record, distance_m, local_to_geo  # noqa: E402


class InferenceCoreTest(unittest.TestCase):
    def test_feature_record_follows_training_schema(self) -> None:
        sensors = [
            {"sensor_id": "S01", "pm25_mean": 10.5},
            {"sensor_id": "S02", "pm25_mean": 21.0},
        ]
        scenario = {
            "wind_speed_m_s": 3.0,
            "wind_direction_sin": -0.5,
            "wind_direction_cos": 0.866,
            "temperature_c": 22.0,
            "humidity_pct": 60.0,
        }
        names = [
            "pm25_S01_mean",
            "pm25_S02_mean",
            "wind_speed_m_s",
            "wind_direction_sin",
            "wind_direction_cos",
            "temperature_c",
            "humidity_pct",
        ]

        record = build_feature_record(sensors, scenario, names)

        self.assertEqual(list(record), names)
        self.assertEqual(record["pm25_S01_mean"], 10.5)
        self.assertEqual(record["wind_direction_sin"], -0.5)

    def test_missing_sensor_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing sensor feature: S02"):
            build_feature_record(
                [{"sensor_id": "S01", "pm25_mean": 10.0}],
                {},
                ["pm25_S02_mean"],
            )

    def test_local_coordinates_convert_to_configured_corners(self) -> None:
        area = {
            "nominal_width_m": 8000,
            "nominal_height_m": 6000,
            "bounds": {"west": -58.483, "east": -58.3955, "south": -34.6445, "north": -34.5905},
        }
        self.assertEqual(local_to_geo(area, 0, 0), (-34.6445, -58.483))
        north, east = local_to_geo(area, 8000, 6000)
        self.assertAlmostEqual(north, -34.5905)
        self.assertAlmostEqual(east, -58.3955)

    def test_error_is_euclidean_distance_in_meters(self) -> None:
        self.assertEqual(distance_m(0, 0, 300, 400), 500)
        self.assertTrue(math.isfinite(distance_m(1000, 2000, 1200, 2300)))


if __name__ == "__main__":
    unittest.main()
