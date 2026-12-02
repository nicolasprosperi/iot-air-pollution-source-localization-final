import json
import math
import random
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Sensor:
    sensor_id: str
    grid_row: int
    grid_column: int
    x_m: float
    y_m: float
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    started_at: str
    source_x_m: float
    source_y_m: float
    source_latitude: float
    source_longitude: float
    source_intensity: float
    wind_speed_m_s: float
    wind_direction_deg: float
    wind_direction_sin: float
    wind_direction_cos: float
    temperature_c: float
    humidity_pct: float


def load_area(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def local_to_geo(area: dict[str, Any], x_m: float, y_m: float) -> tuple[float, float]:
    bounds = area["bounds"]
    width = area["nominal_width_m"]
    height = area["nominal_height_m"]
    longitude = bounds["west"] + (x_m / width) * (bounds["east"] - bounds["west"])
    latitude = bounds["south"] + (y_m / height) * (bounds["north"] - bounds["south"])
    return round(latitude, 7), round(longitude, 7)


def generate_sensors(area: dict[str, Any]) -> list[Sensor]:
    columns = area["grid"]["columns"]
    rows = area["grid"]["rows"]
    width = area["nominal_width_m"]
    height = area["nominal_height_m"]
    sensors: list[Sensor] = []
    sensor_number = 1

    for row in range(1, rows + 1):
        y_m = height * (rows - row) / (rows - 1)
        for column in range(1, columns + 1):
            x_m = width * (column - 1) / (columns - 1)
            latitude, longitude = local_to_geo(area, x_m, y_m)
            sensors.append(
                Sensor(
                    sensor_id=f"S{sensor_number:02d}",
                    grid_row=row,
                    grid_column=column,
                    x_m=round(x_m, 2),
                    y_m=round(y_m, 2),
                    latitude=latitude,
                    longitude=longitude,
                )
            )
            sensor_number += 1
    return sensors


def new_scenario(area: dict[str, Any], rng: random.Random) -> Scenario:
    width = area["nominal_width_m"]
    height = area["nominal_height_m"]
    source_x_m = rng.uniform(width * 0.15, width * 0.85)
    source_y_m = rng.uniform(height * 0.15, height * 0.85)
    source_latitude, source_longitude = local_to_geo(area, source_x_m, source_y_m)
    direction = rng.uniform(0.0, 360.0)
    direction_rad = math.radians(direction)

    return Scenario(
        scenario_id=str(uuid.uuid4()),
        started_at=datetime.now(timezone.utc).isoformat(),
        source_x_m=round(source_x_m, 2),
        source_y_m=round(source_y_m, 2),
        source_latitude=source_latitude,
        source_longitude=source_longitude,
        source_intensity=round(rng.uniform(60.0, 220.0), 2),
        wind_speed_m_s=round(rng.uniform(0.5, 8.0), 2),
        wind_direction_deg=round(direction, 2),
        wind_direction_sin=round(math.sin(direction_rad), 6),
        wind_direction_cos=round(math.cos(direction_rad), 6),
        temperature_c=round(rng.uniform(12.0, 32.0), 2),
        humidity_pct=round(rng.uniform(35.0, 90.0), 2),
    )


def calculate_pm25(sensor: Sensor, scenario: Scenario, rng: random.Random) -> float:
    dx = sensor.x_m - scenario.source_x_m
    dy = sensor.y_m - scenario.source_y_m
    direction_from_rad = math.radians(scenario.wind_direction_deg)

    # Meteorological direction states where wind comes from. These components
    # point toward the transport direction in the local east/north plane.
    transport_east = -math.sin(direction_from_rad)
    transport_north = -math.cos(direction_from_rad)
    downwind_m = dx * transport_east + dy * transport_north
    crosswind_m = abs(dx * transport_north - dy * transport_east)
    distance_m = math.hypot(dx, dy)

    if downwind_m <= 0:
        plume = scenario.source_intensity * 0.03 * math.exp(-distance_m / 600.0)
    else:
        plume_width_m = 250.0 + 0.22 * downwind_m
        lateral_factor = math.exp(-(crosswind_m**2) / (2.0 * plume_width_m**2))
        distance_factor = math.exp(-downwind_m / 5500.0) / (1.0 + downwind_m / 1200.0)
        wind_factor = 1.0 / math.sqrt(max(scenario.wind_speed_m_s, 0.5))
        plume = scenario.source_intensity * lateral_factor * distance_factor * wind_factor

    baseline = 8.0
    humidity_bias = max(0.0, scenario.humidity_pct - 50.0) * 0.03
    noise = rng.gauss(0.0, 0.8)
    return round(max(0.0, baseline + humidity_bias + plume + noise), 2)


def build_measurement(sensor: Sensor, scenario: Scenario, rng: random.Random, observed_at: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "observed_at": observed_at,
        "sensor": asdict(sensor),
        "measurement": {
            "pollutant": "PM2.5",
            "value": calculate_pm25(sensor, scenario, rng),
            "unit": "ug/m3",
        },
        "weather": {
            "temperature_c": scenario.temperature_c,
            "humidity_pct": scenario.humidity_pct,
            "wind_speed_m_s": scenario.wind_speed_m_s,
            "wind_direction_deg": scenario.wind_direction_deg,
            "wind_direction_sin": scenario.wind_direction_sin,
            "wind_direction_cos": scenario.wind_direction_cos,
        },
        "ground_truth": {
            "scenario_id": scenario.scenario_id,
            "started_at": scenario.started_at,
            "source_x_m": scenario.source_x_m,
            "source_y_m": scenario.source_y_m,
            "source_latitude": scenario.source_latitude,
            "source_longitude": scenario.source_longitude,
            "source_intensity": scenario.source_intensity,
        },
    }
