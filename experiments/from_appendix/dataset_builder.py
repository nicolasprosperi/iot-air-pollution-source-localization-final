from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_core import DATASET_SCHEMA_VERSION, SIMULATION_MODEL_VERSION, generate_records
from simulation import load_area


VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_paths(output_dir: Path, version: str) -> dict[str, Path]:
    stem = f"air_quality_scenarios_{version}"
    return {
        "parquet": output_dir / f"{stem}.parquet",
        "csv": output_dir / f"{stem}.csv",
        "metadata": output_dir / f"{stem}_metadata.json",
    }


def validate_version(version: str) -> str:
    if not VERSION_PATTERN.fullmatch(version):
        raise argparse.ArgumentTypeError("version must use only letters, numbers, dot, underscore or hyphen")
    return version


def atomic_dataframe_write(dataframe: pd.DataFrame, destination: Path, file_type: str) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    if file_type == "parquet":
        dataframe.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
    elif file_type == "csv":
        dataframe.to_csv(temporary, index=False, float_format="%.6f")
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    temporary.replace(destination)


def generate(args: argparse.Namespace) -> None:
    area = load_area(args.area_config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = dataset_paths(output_dir, args.dataset_version)

    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Dataset version already exists. Choose another --dataset-version or pass --overwrite:\n"
            + "\n".join(existing)
        )

    print(
        f"Generating {args.scenarios} scenarios, {args.cycles_per_scenario} cycles each, "
        f"seed={args.seed}, version={args.dataset_version}"
    )
    records, roles = generate_records(
        area=area,
        scenario_count=args.scenarios,
        cycles_per_scenario=args.cycles_per_scenario,
        seed=args.seed,
        dataset_version=args.dataset_version,
    )
    dataframe = pd.DataFrame.from_records(records)

    ordered_columns = (
        roles["identifier"]
        + roles["features"]
        + roles["diagnostics_excluded_from_training"]
        + roles["targets"]
    )
    dataframe = dataframe[ordered_columns]
    sensor_columns = [column for column in roles["features"] if column.startswith("pm25_")]
    dataframe[sensor_columns] = dataframe[sensor_columns].astype("float32")

    atomic_dataframe_write(dataframe, paths["parquet"], "parquet")
    atomic_dataframe_write(dataframe, paths["csv"], "csv")

    split_counts = Counter(dataframe["split"].tolist())
    metadata: dict[str, Any] = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "dataset_version": args.dataset_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "simulation_model_version": SIMULATION_MODEL_VERSION,
        "simulation_seed": args.seed,
        "scenario_count": args.scenarios,
        "cycles_per_scenario": args.cycles_per_scenario,
        "sensor_count": area["grid"]["rows"] * area["grid"]["columns"],
        "source_margin_fraction": 0.15,
        "area": area,
        "column_roles": roles,
        "split_counts": dict(sorted(split_counts.items())),
        "files": {
            "parquet": {
                "name": paths["parquet"].name,
                "size_bytes": paths["parquet"].stat().st_size,
                "sha256": file_sha256(paths["parquet"]),
            },
            "csv": {
                "name": paths["csv"].name,
                "size_bytes": paths["csv"].stat().st_size,
                "sha256": file_sha256(paths["csv"]),
            },
        },
    }
    metadata_tmp = paths["metadata"].with_name(paths["metadata"].name + ".tmp")
    metadata_tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata_tmp.replace(paths["metadata"])

    print(json.dumps({
        "status": "created",
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "split_counts": metadata["split_counts"],
        "parquet": str(paths["parquet"]),
        "csv": str(paths["csv"]),
        "metadata": str(paths["metadata"]),
    }, indent=2))


def inspect(args: argparse.Namespace) -> None:
    paths = dataset_paths(Path(args.output_dir), args.dataset_version)
    missing_files = [str(path) for path in paths.values() if not path.exists()]
    if missing_files:
        raise SystemExit("Dataset files not found:\n" + "\n".join(missing_files))

    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    dataframe = pd.read_parquet(paths["parquet"], engine="pyarrow")
    roles = metadata["column_roles"]
    expected_columns = sum(roles.values(), [])
    errors: list[str] = []

    if list(dataframe.columns) != expected_columns:
        errors.append("column order does not match metadata")
    if len(dataframe) != metadata["scenario_count"]:
        errors.append("row count does not match metadata")
    if dataframe["scenario_id"].duplicated().any():
        errors.append("scenario_id contains duplicates")
    if dataframe.isna().any().any():
        errors.append("dataset contains missing values")
    if not dataframe["split"].isin({"train", "validation", "test"}).all():
        errors.append("split contains an unknown label")
    actual_split_counts = dataframe["split"].value_counts().sort_index().to_dict()
    if actual_split_counts != metadata["split_counts"]:
        errors.append("split counts do not match metadata")

    sensor_columns = [column for column in roles["features"] if column.startswith("pm25_")]
    if (dataframe[sensor_columns] < 0).any().any():
        errors.append("dataset contains negative PM2.5 values")

    area = metadata["area"]
    margin = metadata["source_margin_fraction"]
    if not dataframe["source_x_m"].between(
        area["nominal_width_m"] * margin,
        area["nominal_width_m"] * (1 - margin),
    ).all():
        errors.append("source_x_m falls outside the configured source margin")
    if not dataframe["source_y_m"].between(
        area["nominal_height_m"] * margin,
        area["nominal_height_m"] * (1 - margin),
    ).all():
        errors.append("source_y_m falls outside the configured source margin")

    csv_hash = file_sha256(paths["csv"])
    parquet_hash = file_sha256(paths["parquet"])
    if csv_hash != metadata["files"]["csv"]["sha256"]:
        errors.append("CSV SHA-256 does not match metadata")
    if parquet_hash != metadata["files"]["parquet"]["sha256"]:
        errors.append("Parquet SHA-256 does not match metadata")

    summary = {
        "status": "valid" if not errors else "invalid",
        "dataset_version": metadata["dataset_version"],
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "sensor_features": len(sensor_columns),
        "split_counts": actual_split_counts,
        "pm25_min": float(dataframe[sensor_columns].min().min()),
        "pm25_max": float(dataframe[sensor_columns].max().max()),
        "source_x_range_m": [float(dataframe["source_x_m"].min()), float(dataframe["source_x_m"].max())],
        "source_y_range_m": [float(dataframe["source_y_m"].min()), float(dataframe["source_y_m"].max())],
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))
    default_seed = int(os.getenv("SIMULATION_SEED", "20260917"))
    default_area = os.getenv("AREA_CONFIG_PATH", "/app/config/area.json")

    parser = argparse.ArgumentParser(description="Generate and inspect reproducible ML datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser("generate", help="Generate CSV, Parquet and metadata files")
    generate_parser.add_argument("--scenarios", type=int, default=10000)
    generate_parser.add_argument("--cycles-per-scenario", type=int, default=3)
    generate_parser.add_argument("--dataset-version", type=validate_version, default="v001")
    generate_parser.add_argument("--seed", type=int, default=default_seed)
    generate_parser.add_argument("--area-config", default=default_area)
    generate_parser.add_argument("--output-dir", default=str(artifacts_dir / "datasets"))
    generate_parser.add_argument("--overwrite", action="store_true")
    generate_parser.set_defaults(handler=generate)

    inspect_parser = subparsers.add_parser("inspect", help="Validate an existing dataset version")
    inspect_parser.add_argument("--dataset-version", type=validate_version, default="v001")
    inspect_parser.add_argument("--output-dir", default=str(artifacts_dir / "datasets"))
    inspect_parser.set_defaults(handler=inspect)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "scenarios", 3) < 3:
        parser.error("--scenarios must be at least 3")
    if getattr(args, "cycles_per_scenario", 1) < 1:
        parser.error("--cycles-per-scenario must be at least 1")
    args.handler(args)


if __name__ == "__main__":
    main()
