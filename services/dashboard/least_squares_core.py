"""Inversión matemática de la prueba complementaria, adaptada al dashboard."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

def profile(sensor_xy: np.ndarray, xyi: np.ndarray, wind_speed: float, wind_direction_deg: float) -> np.ndarray:
    # Traducción algebraica exacta de calculate_pm25 sin ruido, fondo ni humedad.
    x,y,intensity = xyi
    diff = sensor_xy - np.array([x,y])
    direction = np.radians(wind_direction_deg)
    east = -np.sin(direction)
    north = -np.cos(direction)
    downwind = diff[:,0]*east + diff[:,1]*north
    crosswind = np.abs(diff[:,0]*north - diff[:,1]*east)
    distance = np.hypot(diff[:,0],diff[:,1])
    ret = np.zeros(sensor_xy.shape[0])
    upstream = downwind <= 0
    ret[upstream] = intensity * 0.03*np.exp(-distance[upstream]/600.0)
    pos = ~upstream
    longitudinal = downwind[pos]
    width = 250.0 + 0.22*longitudinal
    lateral_factor = np.exp(-(crosswind[pos]**2)/(2.*width**2))
    distance_factor = np.exp(-longitudinal/5500.0)/(1.0+longitudinal/1200.0)
    wind_factor = 1.0/np.sqrt(max(wind_speed,0.5))
    ret[pos] = intensity*lateral_factor*distance_factor*wind_factor
    return ret



def solve_source(sensor_xy, observed, wind_speed, wind_direction_deg, humidity, width, height):
    sensor_xy = np.asarray(sensor_xy, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if sensor_xy.shape != (len(observed), 2) or not len(observed):
        raise ValueError("invalid sensor geometry")
    if not np.all(np.isfinite(sensor_xy)) or not np.all(np.isfinite(observed)):
        raise ValueError("non-finite sensor data")
    # Mismos límites, cinco arranques y tolerancias que el benchmark de la tesis.
    lower = np.array([0.15*width, 0.15*height, 60.0])
    upper = np.array([0.85*width, 0.85*height, 220.0])
    observed_clean = observed - (8.0 + max(0.0, humidity-50.0)*0.03)
    th = np.radians(wind_direction_deg)
    downwind = np.array([-np.sin(th), -np.cos(th)])
    peak = sensor_xy[np.argmax(observed_clean)]
    starts = [peak-downwind*450.0, peak-downwind*1200.0, peak,
              np.array([width/2, height/2]), peak-downwind*2000.0]

    def residual(params):
        return profile(sensor_xy, params, wind_speed, wind_direction_deg)-observed_clean

    best = None
    best_cost = float('inf')
    for xy in starts:
        xy = np.maximum(np.minimum(xy, upper[:2]-0.01), lower[:2]+0.01)
        k = profile(sensor_xy, [*xy,1.0], wind_speed, wind_direction_deg)
        i0 = np.clip(np.dot(observed_clean,k)/(np.dot(k,k)+1e-9),lower[2]+1e-4,upper[2]-1e-4)
        result = least_squares(residual, np.array([*xy,i0]), bounds=(lower,upper),
                               method='trf', max_nfev=125, xtol=1e-7,ftol=1e-7,gtol=1e-7)
        if result.cost < best_cost:
            best, best_cost = result.x, result.cost
    if best is None:
        raise ValueError("no finite least-squares result")
    return tuple(float(value) for value in best)
