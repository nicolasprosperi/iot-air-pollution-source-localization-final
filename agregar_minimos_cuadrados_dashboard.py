#!/usr/bin/env python3
"""Aplicar parche desde la raíz del repositorio TESIS. No modifica datos ni modelos."""
from pathlib import Path
import shutil
import sys

SOLVER = '"""Inversión matemática de la prueba complementaria, adaptada al dashboard."""\nfrom __future__ import annotations\n\nimport numpy as np\nfrom scipy.optimize import least_squares\n\ndef profile(sensor_xy: np.ndarray, xyi: np.ndarray, wind_speed: float, wind_direction_deg: float) -> np.ndarray:\n    # Traducción algebraica exacta de calculate_pm25 sin ruido, fondo ni humedad.\n    x,y,intensity = xyi\n    diff = sensor_xy - np.array([x,y])\n    direction = np.radians(wind_direction_deg)\n    east = -np.sin(direction)\n    north = -np.cos(direction)\n    downwind = diff[:,0]*east + diff[:,1]*north\n    crosswind = np.abs(diff[:,0]*north - diff[:,1]*east)\n    distance = np.hypot(diff[:,0],diff[:,1])\n    ret = np.zeros(sensor_xy.shape[0])\n    upstream = downwind <= 0\n    ret[upstream] = intensity * 0.03*np.exp(-distance[upstream]/600.0)\n    pos = ~upstream\n    longitudinal = downwind[pos]\n    width = 250.0 + 0.22*longitudinal\n    lateral_factor = np.exp(-(crosswind[pos]**2)/(2.*width**2))\n    distance_factor = np.exp(-longitudinal/5500.0)/(1.0+longitudinal/1200.0)\n    wind_factor = 1.0/np.sqrt(max(wind_speed,0.5))\n    ret[pos] = intensity*lateral_factor*distance_factor*wind_factor\n    return ret\n\n\n\ndef solve_source(sensor_xy, observed, wind_speed, wind_direction_deg, humidity, width, height):\n    sensor_xy = np.asarray(sensor_xy, dtype=float)\n    observed = np.asarray(observed, dtype=float)\n    if sensor_xy.shape != (len(observed), 2) or not len(observed):\n        raise ValueError("invalid sensor geometry")\n    if not np.all(np.isfinite(sensor_xy)) or not np.all(np.isfinite(observed)):\n        raise ValueError("non-finite sensor data")\n    # Mismos límites, cinco arranques y tolerancias que el benchmark de la tesis.\n    lower = np.array([0.15*width, 0.15*height, 60.0])\n    upper = np.array([0.85*width, 0.85*height, 220.0])\n    observed_clean = observed - (8.0 + max(0.0, humidity-50.0)*0.03)\n    th = np.radians(wind_direction_deg)\n    downwind = np.array([-np.sin(th), -np.cos(th)])\n    peak = sensor_xy[np.argmax(observed_clean)]\n    starts = [peak-downwind*450.0, peak-downwind*1200.0, peak,\n              np.array([width/2, height/2]), peak-downwind*2000.0]\n\n    def residual(params):\n        return profile(sensor_xy, params, wind_speed, wind_direction_deg)-observed_clean\n\n    best = None\n    best_cost = float(\'inf\')\n    for xy in starts:\n        xy = np.maximum(np.minimum(xy, upper[:2]-0.01), lower[:2]+0.01)\n        k = profile(sensor_xy, [*xy,1.0], wind_speed, wind_direction_deg)\n        i0 = np.clip(np.dot(observed_clean,k)/(np.dot(k,k)+1e-9),lower[2]+1e-4,upper[2]-1e-4)\n        result = least_squares(residual, np.array([*xy,i0]), bounds=(lower,upper),\n                               method=\'trf\', max_nfev=125, xtol=1e-7,ftol=1e-7,gtol=1e-7)\n        if result.cost < best_cost:\n            best, best_cost = result.x, result.cost\n    if best is None:\n        raise ValueError("no finite least-squares result")\n    return tuple(float(value) for value in best)\n'
PREDICTION = '        # El inversor recibe solo mediciones, geometría y meteorología.\n        # La ubicación verdadera se utiliza después, únicamente para medir el error.\n        try:\n            coordinates = {str(s["sensor_id"]): (float(s["x_m"]), float(s["y_m"])) for s in sensors}\n            ordered = sorted(sensor_averages, key=lambda s: str(s["sensor_id"]))\n            area = area_config()\n            x, y, intensity = solve_source(\n                [coordinates[str(s["sensor_id"])] for s in ordered],\n                [float(s["pm25_mean"]) for s in ordered],\n                float(scenario["wind_speed_m_s"]), float(scenario["wind_direction_deg"]),\n                float(scenario["humidity_pct"]), float(area["nominal_width_m"]), float(area["nominal_height_m"]),\n            )\n            latitude, longitude = local_to_geo(area, x, y)\n            predictions.append({\n                "model_name": "least_squares", "selected": False,\n                "source_x_m": x, "source_y_m": y,\n                "source_latitude": latitude, "source_longitude": longitude,\n                "estimated_intensity": intensity,\n                "error_m": distance_m(float(scenario["source_x_m"]), float(scenario["source_y_m"]), x, y),\n            })\n        except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as error:\n            LOGGER.exception("Could not calculate least-squares prediction: %s", error)\n'

root = Path.cwd() / "services" / "dashboard"
backup = Path.cwd() / "backup_dashboard_ls"
app_path = root / "app.py"
html_path = root / "static" / "index.html"
docker_path = root / "Dockerfile"
solver_path = root / "least_squares_core.py"
paths = [app_path, html_path, docker_path]

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"No coincide exactamente el código esperado: {old[:100]!r}. No se aplicó ningún cambio.")
    return text.replace(old, new, 1)

try:
    if backup.exists() or solver_path.exists():
        raise ValueError("Ya existe un backup o el módulo nuevo. No se aplicó ningún cambio.")
    app, html, docker = (p.read_text(encoding="utf-8") for p in paths)
    app = replace_once(app, "from inference_core import build_feature_record, distance_m, local_to_geo", "from inference_core import build_feature_record, distance_m, local_to_geo\nfrom least_squares_core import solve_source")
    app = replace_once(app, '"model_names": list(models),', '"model_names": [*models, "least_squares"],')
    app = replace_once(app, '    cycle_count: int,\n) -> dict[str, Any]:\n    runtime = model_runtime()', '    cycle_count: int,\n    sensors: list[dict[str, Any]],\n) -> dict[str, Any]:\n    runtime = model_runtime()')
    app = replace_once(app, '        return {\n            "status": "available",\n            "run_version": runtime["run_version"],\n            "selected_model": runtime["selected_model"],\n            "input_complete_cycles": cycle_count,', PREDICTION + '        return {\n            "status": "available",\n            "run_version": runtime["run_version"],\n            "selected_model": runtime["selected_model"],\n            "input_complete_cycles": cycle_count,')
    app = replace_once(app, 'int(sensor_averages[0]["cycle_count"]) if sensor_averages else 0,\n    )', 'int(sensor_averages[0]["cycle_count"]) if sensor_averages else 0,\n        sensors,\n    )')
    html = replace_once(html, "    const MODEL_STYLES = {", "    const MODEL_STYLES = {\n      least_squares: { label: 'Mínimos cuadrados', color: '#1565c0', symbol: '✚' },")
    html = replace_once(html, 'Mostrar estimación ML', 'Mostrar estimaciones')
    html = replace_once(html, '>Error ML<', '>Error de estimación<')
    html = replace_once(html, "prediction.selected ? 'Seleccionado por validación' : 'Comparación'", "prediction.model_name === 'least_squares' ? 'Inversión matemática' : prediction.selected ? 'Seleccionado por validación ML' : 'Comparación'")
    html = replace_once(html, 'Cada color identifica un modelo.', 'Cada color identifica un método. Mínimos cuadrados utiliza la función de dispersión conocida.')
    docker = replace_once(docker, 'COPY inference_core.py .', 'COPY inference_core.py .\nCOPY least_squares_core.py .')
    compile(app, str(app_path), 'exec')
    compile(SOLVER, str(solver_path), 'exec')
except (OSError, ValueError, SyntaxError) as exc:
    sys.exit(str(exc))

backup.mkdir()
for path in paths:
    destination = backup / path.relative_to(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
try:
    for path, content in zip(paths, [app, html, docker]):
        path.write_text(content, encoding="utf-8")
    solver_path.write_text(SOLVER, encoding="utf-8")
except OSError:
    for path in paths:
        shutil.copy2(backup / path.relative_to(root), path)
    solver_path.unlink(missing_ok=True)
    raise
print("Parche aplicado. Originales en backup_dashboard_ls/.")
print("Ejecutar: docker compose up -d --build --no-deps dashboard")
