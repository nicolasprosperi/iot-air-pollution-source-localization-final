from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

from simulation import calculate_pm25, generate_sensors, new_scenario


DATASET_SCHEMA_VERSION = 1
SIMULATION_MODEL_VERSION = "synthetic_plume_v1"


def split_labels(scenario_count: int, seed: int) -> list[str]:
    if scenario_count < 3:
        raise ValueError("scenario_count must be at least 3")

    indices = list(range(scenario_count))
    random.Random(seed + 1).shuffle(indices)
    train_count = int(scenario_count * 0.70)
    validation_count = int(scenario_count * 0.15)
    labels = ["test"] * scenario_count

    for index in indices[:train_count]:
        labels[index] = "train"
    for index in indices[train_count : train_count + validation_count]:
        labels[index] = "validation"
    return labels


def column_roles(sensor_ids: Iterable[str]) -> dict[str, list[str]]:
    sensor_features = [f"pm25_{sensor_id}_mean" for sensor_id in sensor_ids]
    weather_features = [
        "wind_speed_m_s",
        "wind_direction_sin",
        "wind_direction_cos",
        "temperature_c",
        "humidity_pct",
    ]
    return {
        "identifier": ["scenario_id", "split"],
        "features": sensor_features + weather_features,
        "diagnostics_excluded_from_training": ["wind_direction_deg", "source_intensity"],
        "targets": ["source_x_m", "source_y_m"],
    }


def generate_records(
    area: dict[str, Any],
    scenario_count: int,
    cycles_per_scenario: int,
    seed: int,
    dataset_version: str,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    if cycles_per_scenario < 1:
        raise ValueError("cycles_per_scenario must be at least 1")

    rng = random.Random(seed)
    sensors = generate_sensors(area)
    labels = split_labels(scenario_count, seed)
    roles = column_roles(sensor.sensor_id for sensor in sensors)
    records: list[dict[str, Any]] = []

    for scenario_index in range(scenario_count):
        scenario = new_scenario(area, rng)
        sensor_totals = {sensor.sensor_id: 0.0 for sensor in sensors}

        for _ in range(cycles_per_scenario):
            for sensor in sensors:
                sensor_totals[sensor.sensor_id] += calculate_pm25(sensor, scenario, rng)

        record: dict[str, Any] = {
            "scenario_id": f"{dataset_version}-{scenario_index + 1:07d}",
            "split": labels[scenario_index],
        }
        for sensor in sensors:
            record[f"pm25_{sensor.sensor_id}_mean"] = round(
                sensor_totals[sensor.sensor_id] / cycles_per_scenario,
                6,
            )
        record.update(
            {
                "wind_speed_m_s": scenario.wind_speed_m_s,
                "wind_direction_sin": scenario.wind_direction_sin,
                "wind_direction_cos": scenario.wind_direction_cos,
                "temperature_c": scenario.temperature_c,
                "humidity_pct": scenario.humidity_pct,
                "wind_direction_deg": scenario.wind_direction_deg,
                "source_intensity": scenario.source_intensity,
                "source_x_m": scenario.source_x_m,
                "source_y_m": scenario.source_y_m,
            }
        )
        records.append(record)

    return records, roles

