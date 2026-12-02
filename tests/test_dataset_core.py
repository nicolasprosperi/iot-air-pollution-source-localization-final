import sys
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "sensor-simulator"))
sys.path.insert(0, str(ROOT / "services" / "dataset-builder"))

from dataset_core import generate_records, split_labels  # noqa: E402
from simulation import load_area  # noqa: E402


class DatasetCoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.area = load_area(ROOT / "config" / "area.json")

    def test_split_is_reproducible_and_has_expected_proportions(self) -> None:
        first = split_labels(100, 42)
        second = split_labels(100, 42)
        self.assertEqual(first, second)
        self.assertEqual(Counter(first), {"train": 70, "validation": 15, "test": 15})

    def test_generated_dataset_is_reproducible(self) -> None:
        first, first_roles = generate_records(self.area, 10, 2, 42, "test")
        second, second_roles = generate_records(self.area, 10, 2, 42, "test")
        self.assertEqual(first, second)
        self.assertEqual(first_roles, second_roles)

    def test_schema_separates_features_diagnostics_and_targets(self) -> None:
        records, roles = generate_records(self.area, 10, 1, 42, "test")
        sensor_features = [name for name in roles["features"] if name.startswith("pm25_")]

        self.assertEqual(len(sensor_features), 48)
        self.assertIn("wind_direction_sin", roles["features"])
        self.assertIn("wind_direction_cos", roles["features"])
        self.assertNotIn("wind_direction_deg", roles["features"])
        self.assertNotIn("source_intensity", roles["features"])
        self.assertEqual(roles["targets"], ["source_x_m", "source_y_m"])
        self.assertEqual(len({record["scenario_id"] for record in records}), len(records))

    def test_values_respect_physical_and_spatial_limits(self) -> None:
        records, roles = generate_records(self.area, 20, 3, 7, "limits")
        sensor_features = [name for name in roles["features"] if name.startswith("pm25_")]
        x_min = self.area["nominal_width_m"] * 0.15
        x_max = self.area["nominal_width_m"] * 0.85
        y_min = self.area["nominal_height_m"] * 0.15
        y_max = self.area["nominal_height_m"] * 0.85

        for record in records:
            self.assertTrue(all(record[name] >= 0 for name in sensor_features))
            self.assertGreaterEqual(record["source_x_m"], x_min)
            self.assertLessEqual(record["source_x_m"], x_max)
            self.assertGreaterEqual(record["source_y_m"], y_min)
            self.assertLessEqual(record["source_y_m"], y_max)


if __name__ == "__main__":
    unittest.main()
