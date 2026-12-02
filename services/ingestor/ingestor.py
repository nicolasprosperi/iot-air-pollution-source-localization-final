from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import paho.mqtt.client as mqtt
import psycopg


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("ingestor")
DB_CONNECTION: psycopg.Connection | None = None


def database_config() -> dict[str, Any]:
    return {
        "host": os.getenv("POSTGRES_HOST", "postgres"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "air_quality"),
        "user": os.getenv("POSTGRES_USER", "thesis"),
        "password": os.getenv("POSTGRES_PASSWORD", "thesis_dev"),
    }


def connect_database() -> psycopg.Connection:
    while True:
        try:
            connection = psycopg.connect(**database_config())
            connection.autocommit = False
            LOGGER.info("Connected to PostgreSQL/PostGIS")
            return connection
        except psycopg.Error as error:
            LOGGER.warning("PostgreSQL unavailable (%s). Retrying in 3 seconds.", error)
            time.sleep(3)


def persist_measurement(connection: psycopg.Connection, payload: dict[str, Any]) -> None:
    sensor = payload["sensor"]
    weather = payload["weather"]
    ground_truth = payload["ground_truth"]
    measurement = payload["measurement"]

    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported schema_version")
    if measurement.get("pollutant") != "PM2.5" or measurement.get("unit") != "ug/m3":
        raise ValueError("Only PM2.5 measurements in ug/m3 are accepted")

    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO sensors (
                sensor_id, grid_row, grid_column, x_m, y_m, location
            ) VALUES (
                %(sensor_id)s, %(grid_row)s, %(grid_column)s, %(x_m)s, %(y_m)s,
                ST_SetSRID(ST_MakePoint(%(longitude)s, %(latitude)s), 4326)::geography
            )
            ON CONFLICT (sensor_id) DO UPDATE SET
                grid_row = EXCLUDED.grid_row,
                grid_column = EXCLUDED.grid_column,
                x_m = EXCLUDED.x_m,
                y_m = EXCLUDED.y_m,
                location = EXCLUDED.location,
                updated_at = now()
            """,
            sensor,
        )
        cursor.execute(
            """
            INSERT INTO simulation_scenarios (
                scenario_id, started_at, source_x_m, source_y_m, source_location,
                source_intensity, wind_speed_m_s, wind_direction_deg,
                wind_direction_sin, wind_direction_cos, temperature_c, humidity_pct
            ) VALUES (
                %(scenario_id)s, %(started_at)s, %(source_x_m)s, %(source_y_m)s,
                ST_SetSRID(ST_MakePoint(%(source_longitude)s, %(source_latitude)s), 4326)::geography,
                %(source_intensity)s, %(wind_speed_m_s)s, %(wind_direction_deg)s,
                %(wind_direction_sin)s, %(wind_direction_cos)s, %(temperature_c)s, %(humidity_pct)s
            )
            ON CONFLICT (scenario_id) DO NOTHING
            """,
            {**ground_truth, **weather},
        )
        cursor.execute(
            """
            INSERT INTO measurements (
                observed_at, sensor_id, scenario_id, pm25_ug_m3, temperature_c,
                humidity_pct, wind_speed_m_s, wind_direction_deg,
                wind_direction_sin, wind_direction_cos, location
            ) VALUES (
                %(observed_at)s, %(sensor_id)s, %(scenario_id)s, %(pm25_ug_m3)s,
                %(temperature_c)s, %(humidity_pct)s, %(wind_speed_m_s)s,
                %(wind_direction_deg)s, %(wind_direction_sin)s, %(wind_direction_cos)s,
                ST_SetSRID(ST_MakePoint(%(longitude)s, %(latitude)s), 4326)::geography
            )
            ON CONFLICT (sensor_id, scenario_id, observed_at) DO NOTHING
            """,
            {
                "observed_at": payload["observed_at"],
                "sensor_id": sensor["sensor_id"],
                "scenario_id": ground_truth["scenario_id"],
                "pm25_ug_m3": measurement["value"],
                "longitude": sensor["longitude"],
                "latitude": sensor["latitude"],
                **weather,
            },
        )
    connection.commit()


def on_connect(client: mqtt.Client, userdata: Any, flags: mqtt.ConnectFlags, reason_code: mqtt.ReasonCode, properties: mqtt.Properties | None) -> None:
    topic = os.getenv("MQTT_TOPIC", "thesis/air-quality/measurements")
    if reason_code.is_failure:
        LOGGER.error("MQTT connection failed: %s", reason_code)
        return
    client.subscribe(topic, qos=1)
    LOGGER.info("Subscribed to %s", topic)


def on_message(client: mqtt.Client, userdata: Any, message: mqtt.MQTTMessage) -> None:
    global DB_CONNECTION
    try:
        payload = json.loads(message.payload.decode("utf-8"))
        if DB_CONNECTION is None or DB_CONNECTION.closed:
            DB_CONNECTION = connect_database()
        persist_measurement(DB_CONNECTION, payload)
        LOGGER.info(
            "Stored sensor=%s scenario=%s pm25=%.2f",
            payload["sensor"]["sensor_id"],
            payload["ground_truth"]["scenario_id"],
            payload["measurement"]["value"],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        LOGGER.error("Discarded invalid message: %s", error)
    except psycopg.Error as error:
        LOGGER.exception("Database error while storing message: %s", error)
        if DB_CONNECTION is not None:
            try:
                DB_CONNECTION.rollback()
                DB_CONNECTION.close()
            except psycopg.Error:
                pass
        DB_CONNECTION = None


def main() -> None:
    global DB_CONNECTION
    DB_CONNECTION = connect_database()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ingestor")
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    client.connect(os.getenv("MQTT_HOST", "mosquitto"), int(os.getenv("MQTT_PORT", "1883")), keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
