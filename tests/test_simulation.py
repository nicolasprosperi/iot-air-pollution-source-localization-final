import csv
import math
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "sensor-simulator"))

from simulation import generate_sensors, load_area, new_scenario  # noqa: E402


class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.area = load_area(ROOT / "config" / "area.json")
        cls.sensors = generate_sensors(cls.area)

    def test_grid_has_expected_unique_sensors(self) -> None:
        expected = self.area["grid"]["rows"] * self.area["grid"]["columns"]
        self.assertEqual(len(self.sensors), expected)
        self.assertEqual(len({sensor.sensor_id for sensor in self.sensors}), expected)

    def test_grid_covers_configured_corners(self) -> None:
        north_west = self.sensors[0]
        south_east = self.sensors[-1]
        self.assertEqual((north_west.latitude, north_west.longitude), (-34.5905, -58.483))
        self.assertEqual((north_west.x_m, north_west.y_m), (0.0, 6000.0))
        self.assertEqual((south_east.latitude, south_east.longitude), (-34.6445, -58.3955))
        self.assertEqual((south_east.x_m, south_east.y_m), (8000.0, 0.0))

    def test_sensor_spacing_is_regular(self) -> None:
        x_values = sorted({sensor.x_m for sensor in self.sensors})
        y_values = sorted({sensor.y_m for sensor in self.sensors})
        self.assertEqual(x_values, [0.0, 1142.86, 2285.71, 3428.57, 4571.43, 5714.29, 6857.14, 8000.0])
        self.assertEqual(y_values, [0.0, 1200.0, 2400.0, 3600.0, 4800.0, 6000.0])

    def test_documented_sensor_csv_matches_generated_grid(self) -> None:
        with (ROOT / "config" / "sensors.csv").open(encoding="utf-8", newline="") as file:
            documented = list(csv.DictReader(file))
        self.assertEqual(len(documented), len(self.sensors))
        for generated, row in zip(self.sensors, documented, strict=True):
            self.assertEqual(generated.sensor_id, row["sensor_id"])
            self.assertEqual(generated.grid_row, int(row["grid_row"]))
            self.assertEqual(generated.grid_column, int(row["grid_column"]))
            self.assertAlmostEqual(generated.x_m, float(row["x_m"]), places=2)
            self.assertAlmostEqual(generated.y_m, float(row["y_m"]), places=2)
            self.assertAlmostEqual(generated.latitude, float(row["latitude"]), places=7)
            self.assertAlmostEqual(generated.longitude, float(row["longitude"]), places=7)

    def test_wind_encoding_is_unit_circle(self) -> None:
        scenario = new_scenario(self.area, random.Random(42))
        norm = scenario.wind_direction_sin**2 + scenario.wind_direction_cos**2
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_sources_keep_fifteen_percent_margin(self) -> None:
        rng = random.Random(42)
        width = self.area["nominal_width_m"]
        height = self.area["nominal_height_m"]
        for _ in range(100):
            scenario = new_scenario(self.area, rng)
            self.assertGreaterEqual(scenario.source_x_m, width * 0.15)
            self.assertLessEqual(scenario.source_x_m, width * 0.85)
            self.assertGreaterEqual(scenario.source_y_m, height * 0.15)
            self.assertLessEqual(scenario.source_y_m, height * 0.85)


if __name__ == "__main__":
    unittest.main()
