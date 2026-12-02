"""Validación reconstruida: intervalos bootstrap pareados de Extra Trees y RF.

Ejecutar desde la carpeta que contiene dataset_reconstruido.csv.
No utiliza los artefactos originales joblib del proyecto Ubuntu.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset_reconstruido.csv"
RESULTADOS = HERE / "validacion_rf_et_reconstruida.csv"
INFORME = HERE / "validacion_rf_et_ic.json"

dataset = pd.read_csv(DATASET)
features = [
    c for c in dataset.columns
    if c.startswith("pm25_S") and c.endswith("_mean")
]
features += [
    "wind_speed_m_s", "wind_direction_sin", "wind_direction_cos",
    "temperature_c", "humidity_pct",
]
train = dataset.loc[dataset["split"] == "train"]
validation = dataset.loc[dataset["split"] == "validation"]
x_train = train[features].to_numpy()
y_train = train[["source_x_m", "source_y_m"]].to_numpy()
x_val = validation[features].to_numpy()
y_val = validation[["source_x_m", "source_y_m"]].to_numpy()

models = {
    "extra_trees": ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=2,
        max_features=1.0, random_state=20260917, n_jobs=4,
    ),
    "random_forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2,
        max_features=0.8, random_state=20260917, n_jobs=4,
    ),
}
errors = {"scenario_id": validation["scenario_id"].to_numpy()}
for model_name, model in models.items():
    model.fit(x_train, y_train)
    xy_pred = model.predict(x_val)
    errors["error_" + model_name] = np.linalg.norm(
        xy_pred - y_val, axis=1,
    )

table = pd.DataFrame(errors)
table.to_csv(RESULTADOS, index=False)
et = table["error_extra_trees"].to_numpy()
rf = table["error_random_forest"].to_numpy()

generator = np.random.default_rng(20261111)
bootstrap = np.empty((5000, 3))
for i in range(len(bootstrap)):
    sample = generator.integers(0, len(et), size=len(et))
    bootstrap[i, :] = (
        et[sample].mean(), rf[sample].mean(),
        (rf[sample] - et[sample]).mean(),
    )

summary = {
    "source": "Dataset v001 reconstruido con codigo del Anexo A",
    "n_validation": int(len(et)),
    "n_bootstrap": int(len(bootstrap)),
    "mean_et_m": float(et.mean()),
    "mean_rf_m": float(rf.mean()),
    "mean_rf_minus_et_m": float((rf - et).mean()),
    "ci95_et_m": np.quantile(bootstrap[:, 0], [.025, .975]).tolist(),
    "ci95_rf_m": np.quantile(bootstrap[:, 1], [.025, .975]).tolist(),
    "ci95_rf_minus_et_m": np.quantile(
        bootstrap[:, 2], [.025, .975]
    ).tolist(),
}
INFORME.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
