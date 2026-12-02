#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
POSTGRES_DB="${POSTGRES_DB:-air_quality}"
POSTGRES_USER="${POSTGRES_USER:-thesis}"
EXPECTED_SENSORS="$(python3 - "$PROJECT_DIR/config/area.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    area = json.load(file)
print(area["grid"]["rows"] * area["grid"]["columns"])
PY
)"
cd "$PROJECT_DIR"

echo "Waiting for at least $EXPECTED_SENSORS stored measurements..."
attempt=0
count=0
while [ "$attempt" -lt 30 ]; do
  count="$(docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc 'SELECT count(*) FROM measurements;' 2>/dev/null || echo 0)"
  if [ "$count" -ge "$EXPECTED_SENSORS" ] 2>/dev/null; then
    break
  fi
  attempt=$((attempt + 1))
  sleep 2
done

if [ "$count" -lt "$EXPECTED_SENSORS" ] 2>/dev/null; then
  echo "Verification failed: only $count measurements were found."
  exit 1
fi

docker compose exec -T postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v expected_sensors="$EXPECTED_SENSORS" <<'SQL'
SELECT PostGIS_Full_Version();

SELECT
  (SELECT count(*) FROM sensors) AS sensors,
  (SELECT count(*) FROM simulation_scenarios) AS scenarios,
  (SELECT count(*) FROM measurements) AS measurements;

SELECT
  sensor_id,
  round(pm25_ug_m3::numeric, 2) AS pm25_ug_m3,
  round(wind_speed_m_s::numeric, 2) AS wind_m_s,
  round(wind_direction_deg::numeric, 2) AS wind_from_deg,
  ST_AsText(location::geometry) AS location,
  observed_at
FROM measurements
ORDER BY measurement_id DESC
LIMIT 10;

WITH latest_complete_cycle AS (
  SELECT observed_at
  FROM measurements
  GROUP BY observed_at
  HAVING count(DISTINCT sensor_id) = :expected_sensors
  ORDER BY observed_at DESC
  LIMIT 1
)
SELECT count(DISTINCT m.sensor_id) AS distinct_sensors_in_latest_complete_cycle
FROM measurements m
JOIN latest_complete_cycle c ON c.observed_at = m.observed_at;
SQL

docker compose exec -T dashboard python - <<'PY'
import json
import time
from urllib.request import urlopen

with urlopen("http://localhost:8000/api/health", timeout=5) as response:
    health = json.load(response)
assert health == {"status": "ok"}, health

with urlopen("http://localhost:8000/api/config", timeout=5) as response:
    config = json.load(response)
expected_sensors = config["expected_sensor_count"]

payload = None
for _ in range(15):
    with urlopen("http://localhost:8000/api/scenarios/latest", timeout=30) as response:
        payload = json.load(response)
    if not config["model"]["available"] or payload["prediction"]["status"] == "available":
        break
    time.sleep(2)

assert payload is not None
assert payload["summary"]["sensor_count"] == expected_sensors, payload["summary"]
assert len(payload["sensors"]) == expected_sensors, len(payload["sensors"])
print(f"Dashboard API: OK (latest cycle contains {expected_sensors} sensors)")

if config["model"]["available"]:
    prediction = payload["prediction"]
    assert prediction["status"] == "available", prediction
    assert prediction["input_complete_cycles"] == config["inference_cycles"], prediction
    assert prediction["error_m"] >= 0, prediction
    print(
        "ML inference: OK "
        f"({prediction['model_name']}, error {prediction['error_m']:.1f} m)"
    )
else:
    print(f"ML inference: skipped ({config['model']['reason']})")
PY

echo "Verification passed: MQTT data reached PostgreSQL/PostGIS and dashboard; ML status checked."
