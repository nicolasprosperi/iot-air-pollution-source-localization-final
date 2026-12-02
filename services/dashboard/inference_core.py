from __future__ import annotations

import math
from typing import Any


WEATHER_FEATURES = {
    "wind_speed_m_s",
    "wind_direction_sin",
    "wind_direction_cos",
    "temperature_c",
    "humidity_pct",
}


def build_feature_record(
    sensor_averages: list[dict[str, Any]],
    scenario: dict[str, Any],
    feature_names: list[str],
) -> dict[str, float]:
    pm25_by_sensor = {
        str(sensor["sensor_id"]): float(sensor["pm25_mean"])
        for sensor in sensor_averages
    }
    record: dict[str, float] = {}

    for feature_name in feature_names:
        if feature_name.startswith("pm25_") and feature_name.endswith("_mean"):
            sensor_id = feature_name.removeprefix("pm25_").removesuffix("_mean")
            if sensor_id not in pm25_by_sensor:
                raise ValueError(f"missing sensor feature: {sensor_id}")
            record[feature_name] = pm25_by_sensor[sensor_id]
        elif feature_name in WEATHER_FEATURES:
            if scenario.get(feature_name) is None:
                raise ValueError(f"missing weather feature: {feature_name}")
            record[feature_name] = float(scenario[feature_name])
        else:
            raise ValueError(f"unsupported model feature: {feature_name}")

    return record


def local_to_geo(area: dict[str, Any], x_m: float, y_m: float) -> tuple[float, float]:
    bounds = area["bounds"]
    longitude = bounds["west"] + (x_m / area["nominal_width_m"]) * (bounds["east"] - bounds["west"])
    latitude = bounds["south"] + (y_m / area["nominal_height_m"]) * (bounds["north"] - bounds["south"])
    return latitude, longitude


def distance_m(actual_x_m: float, actual_y_m: float, predicted_x_m: float, predicted_y_m: float) -> float:
    return math.hypot(predicted_x_m - actual_x_m, predicted_y_m - actual_y_m)
