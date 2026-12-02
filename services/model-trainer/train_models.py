from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_metrics import METRIC_ORDER, best_model_name, regression_metrics


VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_version(version: str) -> str:
    if not VERSION_PATTERN.fullmatch(version):
        raise argparse.ArgumentTypeError("version must use only letters, numbers, dot, underscore or hyphen")
    return version


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_write(payload: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def model_definitions(seed: int) -> dict[str, Any]:
    return {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def rounded_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {name: round(float(metrics[name]), 3) for name in METRIC_ORDER}


def prediction_frame(
    base: pd.DataFrame,
    predicted: np.ndarray,
    distances: list[float],
    model_name: str,
    split: str,
) -> pd.DataFrame:
    return pd.DataFrame({
        "scenario_id": base["scenario_id"].to_numpy(),
        "split": split,
        "model": model_name,
        "actual_x_m": base["source_x_m"].to_numpy(),
        "actual_y_m": base["source_y_m"].to_numpy(),
        "predicted_x_m": predicted[:, 0],
        "predicted_y_m": predicted[:, 1],
        "distance_error_m": distances,
    })


def write_markdown_report(report: dict[str, Any], destination: Path) -> None:
    validation = report["validation_metrics"]
    lines = [
        f"# Informe de modelos: {report['run_version']}",
        "",
        f"Dataset: `{report['dataset_version']}`  ",
        f"Modelo seleccionado: **{report['selected_model']}**  ",
        f"Semilla: `{report['model_seed']}`",
        "",
        "## Comparación sobre validación",
        "",
        "| Modelo | Media (m) | Mediana (m) | P90 (m) | RMSE X (m) | RMSE Y (m) | ≤500 m | ≤1000 m |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, metrics in sorted(validation.items(), key=lambda item: item[1]["mean_distance_m"]):
        lines.append(
            f"| {model_name} | {metrics['mean_distance_m']:.1f} | "
            f"{metrics['median_distance_m']:.1f} | {metrics['p90_distance_m']:.1f} | "
            f"{metrics['rmse_x_m']:.1f} | {metrics['rmse_y_m']:.1f} | "
            f"{metrics['within_500m_pct']:.1f}% | {metrics['within_1000m_pct']:.1f}% |"
        )
    test = report["test_metrics_selected_model"]
    lines.extend([
        "",
        "## Evaluación final sobre prueba",
        "",
        "El conjunto de prueba se utilizó una sola vez, después de seleccionar el modelo mediante validación.",
        "",
        f"- Distancia media: **{test['mean_distance_m']:.1f} m**",
        f"- Distancia mediana: **{test['median_distance_m']:.1f} m**",
        f"- Percentil 90: **{test['p90_distance_m']:.1f} m**",
        f"- Casos dentro de 500 m: **{test['within_500m_pct']:.1f}%**",
        f"- Casos dentro de 1000 m: **{test['within_1000m_pct']:.1f}%**",
        "",
        "## Interpretación",
        "",
        "La distancia euclídea en metros es la métrica principal porque combina el error de ambas coordenadas en una magnitud espacial directamente interpretable.",
        "",
        "Los resultados corresponden a datos sintéticos generados con la misma función de dispersión utilizada para entrenar. No demuestran todavía capacidad de generalización sobre sensores o focos reales.",
        "",
    ])
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(destination)


def train(args: argparse.Namespace) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    dataset_stem = f"air_quality_scenarios_{args.dataset_version}"
    dataset_path = artifacts_dir / "datasets" / f"{dataset_stem}.parquet"
    metadata_path = artifacts_dir / "datasets" / f"{dataset_stem}_metadata.json"
    if not dataset_path.exists() or not metadata_path.exists():
        raise SystemExit(
            "Dataset or metadata not found. Generate and inspect it first:\n"
            f"{dataset_path}\n{metadata_path}"
        )

    models_dir = artifacts_dir / "models" / args.run_version
    reports_dir = artifacts_dir / "reports" / args.run_version
    existing = [path for path in (models_dir, reports_dir) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Run version already exists. Choose another --run-version or pass --overwrite:\n"
            + "\n".join(str(path) for path in existing)
        )
    if args.overwrite:
        for path in existing:
            shutil.rmtree(path)
    models_dir.mkdir(parents=True, exist_ok=False)
    reports_dir.mkdir(parents=True, exist_ok=False)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dataframe = pd.read_parquet(dataset_path, engine="pyarrow")
    feature_names = metadata["column_roles"]["features"]
    target_names = metadata["column_roles"]["targets"]
    required_splits = {"train", "validation", "test"}
    if set(dataframe["split"].unique()) != required_splits:
        raise SystemExit("Dataset must contain train, validation and test splits")
    if dataframe[feature_names + target_names].isna().any().any():
        raise SystemExit("Dataset contains missing feature or target values")

    partitions = {name: dataframe[dataframe["split"] == name].copy() for name in required_splits}
    x_train = partitions["train"][feature_names]
    y_train = partitions["train"][target_names]
    x_validation = partitions["validation"][feature_names]
    y_validation = partitions["validation"][target_names]

    center = np.array([
        metadata["area"]["nominal_width_m"] / 2,
        metadata["area"]["nominal_height_m"] / 2,
    ])
    center_predictions = np.tile(center, (len(x_validation), 1))
    center_metrics, center_distances = regression_metrics(y_validation.to_numpy(), center_predictions)
    validation_metrics: dict[str, dict[str, float]] = {"area_center": rounded_metrics(center_metrics)}
    validation_predictions = [prediction_frame(
        partitions["validation"], center_predictions, center_distances, "area_center", "validation"
    )]

    for model_name, model in model_definitions(args.seed).items():
        print(f"Training {model_name}...")
        model.fit(x_train, y_train)
        predictions = model.predict(x_validation)
        metrics, distances = regression_metrics(y_validation.to_numpy(), predictions)
        validation_metrics[model_name] = rounded_metrics(metrics)
        validation_predictions.append(prediction_frame(
            partitions["validation"], predictions, distances, model_name, "validation"
        ))

    selected_name = best_model_name(validation_metrics)
    x_train_validation = pd.concat([x_train, x_validation], ignore_index=True)
    y_train_validation = pd.concat([y_train, y_validation], ignore_index=True)
    model_files: dict[str, dict[str, str]] = {}
    center_file = "area_center.json"
    atomic_json_write(
        {"kind": "area_center", "coordinates_m": center.tolist()},
        models_dir / center_file,
    )
    model_files["area_center"] = {"kind": "area_center", "file": center_file}

    fitted_models: dict[str, Any] = {}
    for model_name, definition in model_definitions(args.seed).items():
        print(f"Refitting {model_name} with train + validation...")
        fitted_model = clone(definition)
        fitted_model.fit(x_train_validation, y_train_validation)
        model_file = f"{model_name}.joblib"
        joblib.dump(fitted_model, models_dir / model_file, compress=3)
        fitted_models[model_name] = fitted_model
        model_files[model_name] = {"kind": "joblib", "file": model_file}

        if hasattr(fitted_model, "feature_importances_"):
            pd.DataFrame({
                "feature": feature_names,
                "importance": fitted_model.feature_importances_,
            }).sort_values("importance", ascending=False).to_csv(
                reports_dir / f"feature_importance_{model_name}.csv",
                index=False,
                float_format="%.8f",
            )

    if selected_name == "area_center":
        test_predictions = np.tile(center, (len(partitions["test"]), 1))
        atomic_json_write(
            {"kind": "area_center", "coordinates_m": center.tolist()},
            models_dir / "best_model.json",
        )
        best_model_file = "best_model.json"
    else:
        selected_model = fitted_models[selected_name]
        test_predictions = selected_model.predict(partitions["test"][feature_names])
        joblib.dump(selected_model, models_dir / "best_model.joblib", compress=3)
        best_model_file = "best_model.joblib"

    test_metrics, test_distances = regression_metrics(
        partitions["test"][target_names].to_numpy(), test_predictions
    )
    test_metrics = rounded_metrics(test_metrics)
    validation_predictions_frame = pd.concat(validation_predictions, ignore_index=True)
    validation_predictions_frame.to_csv(
        reports_dir / "validation_predictions.csv", index=False, float_format="%.3f"
    )
    prediction_frame(
        partitions["test"], test_predictions, test_distances, selected_name, "test"
    ).to_csv(reports_dir / "test_predictions.csv", index=False, float_format="%.3f")

    metrics_rows = []
    for model_name, metrics in validation_metrics.items():
        metrics_rows.append({"split": "validation", "model": model_name, **metrics})
    metrics_rows.append({"split": "test", "model": selected_name, **test_metrics})
    pd.DataFrame(metrics_rows).to_csv(reports_dir / "metrics.csv", index=False, float_format="%.3f")

    report: dict[str, Any] = {
        "report_schema_version": 2,
        "run_version": args.run_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": args.dataset_version,
        "dataset_parquet_sha256": file_sha256(dataset_path),
        "dataset_metadata_sha256": file_sha256(metadata_path),
        "model_seed": args.seed,
        "scikit_learn_version": sklearn.__version__,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "target_names": target_names,
        "split_counts": {name: len(frame) for name, frame in sorted(partitions.items())},
        "selection_metric": "mean_distance_m",
        "validation_metrics": validation_metrics,
        "selected_model": selected_name,
        "selected_model_file": best_model_file,
        "model_files": model_files,
        "test_metrics_selected_model": test_metrics,
        "test_policy": "Test split evaluated once after model selection on validation data",
    }
    atomic_json_write(report, reports_dir / "report.json")
    write_markdown_report(report, reports_dir / "report.md")

    manifest = {
        "run_version": args.run_version,
        "selected_model": selected_name,
        "files": {},
    }
    for directory in (models_dir, reports_dir):
        for path in sorted(directory.iterdir()):
            manifest["files"][str(path.relative_to(artifacts_dir))] = {
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
    atomic_json_write(manifest, reports_dir / "manifest.json")

    print(json.dumps({
        "status": "trained",
        "run_version": args.run_version,
        "selected_model": selected_name,
        "validation_mean_distance_m": validation_metrics[selected_name]["mean_distance_m"],
        "test_metrics": test_metrics,
        "models_dir": str(models_dir),
        "reports_dir": str(reports_dir),
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and compare source-location regression models")
    parser.add_argument("--dataset-version", type=validate_version, default="v001")
    parser.add_argument("--run-version", type=validate_version, default="baseline-v001")
    parser.add_argument("--seed", type=int, default=int(os.getenv("MODEL_SEED", "20260917")))
    parser.add_argument("--artifacts-dir", default=os.getenv("ARTIFACTS_DIR", "/artifacts"))
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
