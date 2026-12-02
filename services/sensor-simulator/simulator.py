import json
import logging
import os
import random
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

from simulation import build_measurement, generate_sensors, load_area, new_scenario


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("sensor-simulator")


def connect_with_retry(client: mqtt.Client, host: str, port: int) -> None:
    while True:
        try:
            client.connect(host, port, keepalive=60)
            return
        except OSError as error:
            LOGGER.warning("MQTT unavailable (%s). Retrying in 3 seconds.", error)
            time.sleep(3)


def main() -> None:
    host = os.getenv("MQTT_HOST", "mosquitto")
    port = int(os.getenv("MQTT_PORT", "1883"))
    topic = os.getenv("MQTT_TOPIC", "thesis/air-quality/measurements")
    area_path = os.getenv("AREA_CONFIG_PATH", "/app/config/area.json")
    interval_seconds = float(os.getenv("MEASUREMENT_INTERVAL_SECONDS", "5"))
    scenario_duration_seconds = float(os.getenv("SCENARIO_DURATION_SECONDS", "120"))
    rng = random.Random(int(os.getenv("SIMULATION_SEED", "20260917")))

    area = load_area(area_path)
    sensors = generate_sensors(area)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor-simulator")
    connect_with_retry(client, host, port)
    client.loop_start()

    scenario = new_scenario(area, rng)
    scenario_started_monotonic = time.monotonic()
    LOGGER.info("Loaded %d sensors for %s", len(sensors), area["name"])
    LOGGER.info("Started scenario %s", scenario.scenario_id)

    try:
        while True:
            cycle_started = time.monotonic()
            if cycle_started - scenario_started_monotonic >= scenario_duration_seconds:
                scenario = new_scenario(area, rng)
                scenario_started_monotonic = cycle_started
                LOGGER.info("Started scenario %s", scenario.scenario_id)

            observed_at = datetime.now(timezone.utc).isoformat()
            messages = [build_measurement(sensor, scenario, rng, observed_at) for sensor in sensors]
            for message in messages:
                result = client.publish(topic, json.dumps(message, separators=(",", ":")), qos=1)
                if result.rc != mqtt.MQTT_ERR_SUCCESS:
                    LOGGER.error("Publish failed for %s with rc=%s", message["sensor"]["sensor_id"], result.rc)

            values = [message["measurement"]["value"] for message in messages]
            LOGGER.info(
                "Published %d measurements for %s (PM2.5 min=%.2f max=%.2f ug/m3)",
                len(messages),
                scenario.scenario_id,
                min(values),
                max(values),
            )
            elapsed = time.monotonic() - cycle_started
            time.sleep(max(0.0, interval_seconds - elapsed))
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
