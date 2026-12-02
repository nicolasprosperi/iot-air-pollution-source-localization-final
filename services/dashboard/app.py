from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

import joblib
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from psycopg.rows import dict_row

from inference_core import build_feature_record, distance_m, local_to_geo
from least_squares_core import solve_source


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("dashboard")
STATIC_DIR = Path(__file__).resolve().parent / "static"
AREA_CONFIG_PATH = Path(os.getenv("AREA_CONFIG_PATH", "/app/config/area.json"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))
MODEL_RUN_VERSION = os.getenv("MODEL_RUN_VERSION", "baseline-v001")
INFERENCE_CYCLES = int(os.getenv("INFERENCE_CYCLES", "3"))

app = FastAPI(
    title="Air Quality Thesis POC",
    description="API local para validar escenarios simulados y la estimación del foco mediante Machine Learning.",
    version="7.0.0",
)


def database_config() -> dict[str, Any]:
    return {
        "host": os.getenv("POSTGRES_HOST", "postgres"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "air_quality"),
        "user": os.getenv("POSTGRES_USER", "thesis"),
        "password": os.getenv("POSTGRES_PASSWORD", "thesis_dev"),
        "row_factory": dict_row,
    }


@lru_cache(maxsize=1)
def area_config() -> dict[str, Any]:
    with AREA_CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    config["expected_sensor_count"] = config["grid"]["rows"] * config["grid"]["columns"]
    return config


@lru_cache(maxsize=1)
def model_runtime() -> dict[str, Any]:
    report_path = ARTIFACTS_DIR / "reports" / MODEL_RUN_VERSION / "report.json"
    if not report_path.exists():
        LOGGER.warning("ML report not found: %s", report_path)
        return {"available": False, "reason": "report_not_found", "run_version": MODEL_RUN_VERSION}

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        feature_names = report["feature_names"]
        sensor_feature_count = sum(
            name.startswith("pm25_") and name.endswith("_mean")
            for name in feature_names
        )
        if sensor_feature_count != area_config()["expected_sensor_count"]:
            LOGGER.warning(
                "Model expects %s sensor features but area config expects %s sensors",
                sensor_feature_count,
                area_config()["expected_sensor_count"],
            )
            return {
                "available": False,
                "reason": "model_area_mismatch",
                "run_version": MODEL_RUN_VERSION,
            }
        definitions = report.get("model_files")
        if definitions is None:
            selected_file = report["selected_model_file"]
            definitions = {
                report["selected_model"]: {
                    "kind": "area_center" if selected_file.endswith(".json") else "joblib",
                    "file": selected_file,
                }
            }

        models: dict[str, dict[str, Any]] = {}
        models_dir = ARTIFACTS_DIR / "models" / MODEL_RUN_VERSION
        for model_name, definition in definitions.items():
            model_path = models_dir / definition["file"]
            if not model_path.exists():
                LOGGER.warning("ML model not found: %s", model_path)
                continue
            if definition["kind"] == "area_center":
                payload = json.loads(model_path.read_text(encoding="utf-8"))
                models[model_name] = {
                    "kind": "area_center",
                    "coordinates_m": payload["coordinates_m"],
                }
            elif definition["kind"] == "joblib":
                models[model_name] = {"kind": "joblib", "model": joblib.load(model_path)}
            else:
                LOGGER.warning("Unsupported model kind %s for %s", definition["kind"], model_name)

        if not models:
            return {"available": False, "reason": "model_not_found", "run_version": MODEL_RUN_VERSION}
        selected_model = report["selected_model"]
        if selected_model not in models:
            selected_model = next(iter(models))
        LOGGER.info("Loaded %s models from run %s", len(models), MODEL_RUN_VERSION)
        return {
            "available": True,
            "run_version": MODEL_RUN_VERSION,
            "selected_model": selected_model,
            "model_names": [*models, "least_squares"],
            "feature_names": feature_names,
            "models": models,
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        LOGGER.exception("Could not load ML model")
        return {
            "available": False,
            "reason": "model_load_error",
            "run_version": MODEL_RUN_VERSION,
            "detail": str(error),
        }


def inference_status() -> dict[str, Any]:
    runtime = model_runtime()
    return {
        key: value
        for key, value in runtime.items()
        if key not in {"models", "feature_names", "detail"}
    }


def predict_sources(
    scenario: dict[str, Any],
    sensor_averages: list[dict[str, Any]],
    cycle_count: int,
    sensors: list[dict[str, Any]],
) -> dict[str, Any]:
    runtime = model_runtime()
    if not runtime["available"]:
        return {"status": "unavailable", **inference_status()}
    if cycle_count < INFERENCE_CYCLES:
        return {
            "status": "pending",
            "reason": "insufficient_complete_cycles",
            "complete_cycles": cycle_count,
            "required_cycles": INFERENCE_CYCLES,
            "run_version": runtime["run_version"],
            "selected_model": runtime["selected_model"],
            "model_names": runtime["model_names"],
        }
    if len(sensor_averages) != area_config()["expected_sensor_count"]:
        return {
            "status": "pending",
            "reason": "incomplete_sensor_set",
            "sensor_count": len(sensor_averages),
            "required_sensors": area_config()["expected_sensor_count"],
        }

    try:
        record = build_feature_record(sensor_averages, scenario, runtime["feature_names"])
        frame = pd.DataFrame([record], columns=runtime["feature_names"])
        predictions = []
        for model_name, model_runtime_entry in runtime["models"].items():
            if model_runtime_entry["kind"] == "area_center":
                predicted = model_runtime_entry["coordinates_m"]
            else:
                predicted = model_runtime_entry["model"].predict(frame)[0]
            predicted_x_m = float(predicted[0])
            predicted_y_m = float(predicted[1])
            latitude, longitude = local_to_geo(area_config(), predicted_x_m, predicted_y_m)
            predictions.append({
                "model_name": model_name,
                "selected": model_name == runtime["selected_model"],
                "source_x_m": predicted_x_m,
                "source_y_m": predicted_y_m,
                "source_latitude": latitude,
                "source_longitude": longitude,
                "error_m": distance_m(
                    float(scenario["source_x_m"]),
                    float(scenario["source_y_m"]),
                    predicted_x_m,
                    predicted_y_m,
                ),
            })
        # El inversor recibe solo mediciones, geometría y meteorología.
        # La ubicación verdadera se utiliza después, únicamente para medir el error.
        try:
            coordinates = {str(s["sensor_id"]): (float(s["x_m"]), float(s["y_m"])) for s in sensors}
            ordered = sorted(sensor_averages, key=lambda s: str(s["sensor_id"]))
            area = area_config()
            x, y, intensity = solve_source(
                [coordinates[str(s["sensor_id"])] for s in ordered],
                [float(s["pm25_mean"]) for s in ordered],
                float(scenario["wind_speed_m_s"]), float(scenario["wind_direction_deg"]),
                float(scenario["humidity_pct"]), float(area["nominal_width_m"]), float(area["nominal_height_m"]),
            )
            latitude, longitude = local_to_geo(area, x, y)
            predictions.append({
                "model_name": "least_squares", "selected": False,
                "source_x_m": x, "source_y_m": y,
                "source_latitude": latitude, "source_longitude": longitude,
                "estimated_intensity": intensity,
                "error_m": distance_m(float(scenario["source_x_m"]), float(scenario["source_y_m"]), x, y),
            })
        except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as error:
            LOGGER.exception("Could not calculate least-squares prediction: %s", error)
        return {
            "status": "available",
            "run_version": runtime["run_version"],
            "selected_model": runtime["selected_model"],
            "input_complete_cycles": cycle_count,
            "predictions": predictions,
        }
    except (ValueError, KeyError, TypeError) as error:
        LOGGER.exception("Could not calculate ML prediction")
        return {"status": "error", "reason": "prediction_error", "detail": str(error)}


def fetch_scenarios(limit: int) -> list[dict[str, Any]]:
    expected_sensors = area_config()["expected_sensor_count"]
    query = """
        WITH complete_cycles AS (
            SELECT scenario_id, observed_at
            FROM measurements
            GROUP BY scenario_id, observed_at
            HAVING count(DISTINCT sensor_id) = %s
        )
        SELECT
            s.scenario_id::text AS scenario_id,
            s.started_at,
            max(c.observed_at) AS last_observed_at,
            (SELECT count(*) FROM measurements m WHERE m.scenario_id = s.scenario_id) AS measurement_count
        FROM simulation_scenarios s
        JOIN complete_cycles c ON c.scenario_id = s.scenario_id
        GROUP BY s.scenario_id, s.started_at
        ORDER BY last_observed_at DESC
        LIMIT %s
    """
    with psycopg.connect(**database_config()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (expected_sensors, limit))
            return list(cursor.fetchall())


def fetch_scenario(scenario_id: UUID) -> dict[str, Any] | None:
    expected_sensors = area_config()["expected_sensor_count"]
    scenario_query = """
        SELECT
            scenario_id::text AS scenario_id,
            started_at,
            source_x_m,
            source_y_m,
            ST_Y(source_location::geometry) AS source_latitude,
            ST_X(source_location::geometry) AS source_longitude,
            source_intensity,
            wind_speed_m_s,
            wind_direction_deg,
            wind_direction_sin,
            wind_direction_cos,
            temperature_c,
            humidity_pct
        FROM simulation_scenarios
        WHERE scenario_id = %s
    """
    measurements_query = """
        WITH latest_cycle AS (
            SELECT observed_at
            FROM measurements
            WHERE scenario_id = %s
            GROUP BY observed_at
            HAVING count(DISTINCT sensor_id) = %s
            ORDER BY observed_at DESC
            LIMIT 1
        )
        SELECT
            m.sensor_id,
            s.grid_row,
            s.grid_column,
            s.x_m,
            s.y_m,
            ST_Y(m.location::geometry) AS latitude,
            ST_X(m.location::geometry) AS longitude,
            m.pm25_ug_m3,
            m.observed_at
        FROM measurements m
        JOIN sensors s ON s.sensor_id = m.sensor_id
        JOIN latest_cycle c ON c.observed_at = m.observed_at
        WHERE m.scenario_id = %s
        ORDER BY s.grid_row, s.grid_column
    """
    inference_query = """
        WITH recent_complete_cycles AS (
            SELECT observed_at
            FROM measurements
            WHERE scenario_id = %s
            GROUP BY observed_at
            HAVING count(DISTINCT sensor_id) = %s
            ORDER BY observed_at DESC
            LIMIT %s
        )
        SELECT
            m.sensor_id,
            avg(m.pm25_ug_m3) AS pm25_mean,
            (SELECT count(*) FROM recent_complete_cycles) AS cycle_count
        FROM measurements m
        JOIN recent_complete_cycles c ON c.observed_at = m.observed_at
        WHERE m.scenario_id = %s
        GROUP BY m.sensor_id
        ORDER BY m.sensor_id
    """

    with psycopg.connect(**database_config()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(scenario_query, (scenario_id,))
            scenario = cursor.fetchone()
            if scenario is None:
                return None
            cursor.execute(measurements_query, (scenario_id, expected_sensors, scenario_id))
            sensors = list(cursor.fetchall())
            cursor.execute(
                inference_query,
                (scenario_id, expected_sensors, INFERENCE_CYCLES, scenario_id),
            )
            sensor_averages = list(cursor.fetchall())

    values = [float(sensor["pm25_ug_m3"]) for sensor in sensors]
    summary = {
        "sensor_count": len(sensors),
        "pm25_min": min(values) if values else None,
        "pm25_max": max(values) if values else None,
        "pm25_avg": sum(values) / len(values) if values else None,
    }
    inference = predict_sources(
        scenario,
        sensor_averages,
        int(sensor_averages[0]["cycle_count"]) if sensor_averages else 0,
        sensors,
    )
    selected_prediction = None
    if inference.get("status") == "available":
        selected_item = next(
            (item for item in inference["predictions"] if item["selected"]),
            inference["predictions"][0],
        )
        selected_prediction = {
            "status": "available",
            "run_version": inference["run_version"],
            "input_complete_cycles": inference["input_complete_cycles"],
            **selected_item,
        }
    else:
        selected_prediction = inference
    return {
        "scenario": scenario,
        "observed_at": sensors[0]["observed_at"] if sensors else None,
        "summary": summary,
        "sensors": sensors,
        "inference": inference,
        "prediction": selected_prediction,
    }


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    try:
        with psycopg.connect(**database_config()) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
    except psycopg.Error as error:
        LOGGER.warning("Database health check failed: %s", error)
        raise HTTPException(status_code=503, detail="database unavailable") from error
    return {"status": "ok"}


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {**area_config(), "model": inference_status(), "inference_cycles": INFERENCE_CYCLES}


@app.get("/api/model")
def model_status() -> dict[str, Any]:
    return {**inference_status(), "inference_cycles": INFERENCE_CYCLES}


@app.get("/api/scenarios")
def scenarios(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    try:
        return {"scenarios": fetch_scenarios(limit)}
    except psycopg.Error as error:
        LOGGER.exception("Could not load scenarios")
        raise HTTPException(status_code=503, detail="database unavailable") from error


@app.get("/api/scenarios/latest")
def latest_scenario() -> dict[str, Any]:
    try:
        available = fetch_scenarios(1)
        if not available:
            raise HTTPException(status_code=404, detail="no scenarios with measurements")
        result = fetch_scenario(UUID(available[0]["scenario_id"]))
        if result is None:
            raise HTTPException(status_code=404, detail="scenario not found")
        return result
    except psycopg.Error as error:
        LOGGER.exception("Could not load latest scenario")
        raise HTTPException(status_code=503, detail="database unavailable") from error


@app.get("/api/scenarios/{scenario_id}")
def scenario(scenario_id: UUID) -> dict[str, Any]:
    try:
        result = fetch_scenario(scenario_id)
        if result is None:
            raise HTTPException(status_code=404, detail="scenario not found")
        return result
    except psycopg.Error as error:
        LOGGER.exception("Could not load scenario %s", scenario_id)
        raise HTTPException(status_code=503, detail="database unavailable") from error
