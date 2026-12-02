from __future__ import annotations

import math
from collections.abc import Sequence


METRIC_ORDER = [
    "mean_distance_m",
    "median_distance_m",
    "p90_distance_m",
    "rmse_x_m",
    "rmse_y_m",
    "within_500m_pct",
    "within_1000m_pct",
]


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")

    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def regression_metrics(
    actual: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
) -> tuple[dict[str, float], list[float]]:
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("actual and predicted must have the same non-zero length")

    distances: list[float] = []
    squared_x: list[float] = []
    squared_y: list[float] = []
    for actual_row, predicted_row in zip(actual, predicted, strict=True):
        if len(actual_row) != 2 or len(predicted_row) != 2:
            raise ValueError("each coordinate row must contain X and Y")
        error_x = float(predicted_row[0]) - float(actual_row[0])
        error_y = float(predicted_row[1]) - float(actual_row[1])
        squared_x.append(error_x**2)
        squared_y.append(error_y**2)
        distances.append(math.hypot(error_x, error_y))

    count = len(distances)
    metrics = {
        "mean_distance_m": sum(distances) / count,
        "median_distance_m": percentile(distances, 0.50),
        "p90_distance_m": percentile(distances, 0.90),
        "rmse_x_m": math.sqrt(sum(squared_x) / count),
        "rmse_y_m": math.sqrt(sum(squared_y) / count),
        "within_500m_pct": 100 * sum(distance <= 500 for distance in distances) / count,
        "within_1000m_pct": 100 * sum(distance <= 1000 for distance in distances) / count,
    }
    return metrics, distances


def best_model_name(metrics_by_model: dict[str, dict[str, float]]) -> str:
    if not metrics_by_model:
        raise ValueError("metrics_by_model must not be empty")
    return min(metrics_by_model, key=lambda name: metrics_by_model[name]["mean_distance_m"])
