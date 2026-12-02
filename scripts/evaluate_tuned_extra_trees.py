"""Confirm fixed baseline and tuned configurations on a new synthetic dataset."""
import argparse
import gc
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_dataset(root, version):
    stem = root / 'datasets' / ('air_quality_scenarios_' + version)
    meta_path = Path(str(stem) + '_metadata.json')
    meta = json.loads(meta_path.read_text())
    path = Path(str(stem) + '.parquet')
    if path.exists():
        data = pd.read_parquet(path)
    else:
        path = Path(str(stem) + '.csv')
        data = pd.read_csv(path)
    return data, meta, path, meta_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts-dir', type=Path, default=Path('/artifacts'))
    parser.add_argument('--training-dataset', default='v001')
    parser.add_argument('--evaluation-dataset', default='confirmacion-v001')
    parser.add_argument('--tuning-run', default='tuning-v001')
    parser.add_argument('--run-version', default='confirmacion-tuning-v001')
    parser.add_argument('--expected-evaluation-seed', type=int, default=20261015)
    parser.add_argument('--expected-evaluation-rows', type=int, default=1500)
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()
    for value in (args.training_dataset, args.evaluation_dataset, args.tuning_run, args.run_version):
        if not value or value in ('.', '..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in value):
            parser.error('Invalid version identifier')
    root = args.artifacts_dir
    tuning_path = root / 'reports' / args.tuning_run / 'report.json'
    tuning = json.loads(tuning_path.read_text())
    if tuning['status'] != 'completed' or tuning['test_evaluated'] or tuning['dataset_version'] != args.training_dataset:
        raise ValueError('Unexpected tuning report')
    old, old_meta, old_path, old_meta_path = load_dataset(root, args.training_dataset)
    new, new_meta, new_path, new_meta_path = load_dataset(root, args.evaluation_dataset)
    if sha256(old_path) != tuning['hashes']['dataset'] or sha256(old_meta_path) != tuning['hashes']['metadata']:
        raise ValueError('Original dataset or metadata changed since tuning')
    if new_meta['simulation_seed'] != args.expected_evaluation_seed or new_meta['simulation_seed'] == old_meta['simulation_seed']:
        raise ValueError('Evaluation must use the agreed new generation seed')
    for key in ('area', 'column_roles', 'cycles_per_scenario', 'simulation_model_version'):
        if old_meta[key] != new_meta[key]:
            raise ValueError('Incompatible datasets: ' + key)
    if len(new) != args.expected_evaluation_rows or new_meta['scenario_count'] != len(new):
        raise ValueError('Unexpected number of evaluation scenarios')
    if new['scenario_id'].duplicated().any() or set(new['scenario_id']) & set(old['scenario_id']):
        raise ValueError('Repeated or overlapping scenario identifiers')
    features, targets = tuning['features'], tuning['targets']
    if features != old_meta['column_roles']['features'] or targets != old_meta['column_roles']['targets']:
        raise ValueError('Unexpected variable order')
    train = old.loc[old['split'].isin(['train', 'validation'])].copy()
    if len(train) != tuning['train_rows'] + tuning['validation_rows']:
        raise ValueError('Unexpected training row count')
    for frame in (train, new):
        if not np.isfinite(frame[features + targets].to_numpy()).all():
            raise ValueError('Missing or non-finite values')
    output = root / 'reports' / args.run_version
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    print(f'Fitting both fixed configurations on {len(train)} original train + validation rows.', flush=True)
    print(f'Evaluating all {len(new)} new rows; their split labels are ignored.', flush=True)
    rows, configurations = [], {}
    for label, config in [('baseline', tuning['baseline']), ('tuned', tuning['selected_configuration'])]:
        params = {k: int(config[k]) if k != 'max_features' else float(config[k]) for k in ('n_estimators', 'min_samples_leaf', 'max_features')}
        configurations[label] = params
        print(f'Training {label}: {params}', flush=True)
        model = ExtraTreesRegressor(**params, random_state=tuning['model_seed'], n_jobs=args.n_jobs)
        start = perf_counter()
        model.fit(train[features], train[targets])
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(new[features])
        predict_seconds = perf_counter() - start
        actual = new[targets].to_numpy()
        errors = predicted - actual
        distances = np.linalg.norm(errors, axis=1)
        row = dict(model=label, **params, mean_distance_m=float(distances.mean()), median_distance_m=float(np.median(distances)),
                   p90_distance_m=float(np.percentile(distances, 90)), rmse_x_m=float(np.sqrt(np.mean(errors[:, 0]**2))),
                   rmse_y_m=float(np.sqrt(np.mean(errors[:, 1]**2))), within_500m_pct=float(100*np.mean(distances<=500)),
                   within_1000m_pct=float(100*np.mean(distances<=1000)), fit_seconds=fit_seconds, predict_seconds=predict_seconds)
        rows.append(row)
        pd.DataFrame(dict(scenario_id=new['scenario_id'], actual_x_m=actual[:, 0], actual_y_m=actual[:, 1],
                          predicted_x_m=predicted[:, 0], predicted_y_m=predicted[:, 1], distance_error_m=distances)).to_csv(output / (label + '_predictions.csv'), index=False)
        joblib.dump(dict(model=model, features=features, targets=targets, parameters=params), output / (label + '_model.joblib'), compress=3)
        pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
        print(json.dumps(row, indent=2), flush=True)
        del model
        gc.collect()
    report = dict(status='completed', run_version=args.run_version, started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  training_dataset=args.training_dataset, evaluation_dataset=args.evaluation_dataset, tuning_run=args.tuning_run,
                  train_rows=len(train), evaluation_rows=len(new), evaluation_seed=args.expected_evaluation_seed, model_seed=tuning['model_seed'],
                  n_jobs=args.n_jobs, configurations_fixed_before_evaluation=configurations, original_test_evaluated=False,
                  evaluation_uses_all_new_rows=True, metrics=rows,
                  mean_distance_reduction_m=rows[0]['mean_distance_m']-rows[1]['mean_distance_m'],
                  mean_distance_reduction_pct=100*(rows[0]['mean_distance_m']-rows[1]['mean_distance_m'])/rows[0]['mean_distance_m'],
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
                  hashes=dict(training_dataset=sha256(old_path), evaluation_dataset=sha256(new_path),
                              training_metadata=sha256(old_meta_path), evaluation_metadata=sha256(new_meta_path),
                              tuning_report=sha256(tuning_path), script=sha256(Path(__file__))))
    (output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'Reports saved in {output}', flush=True)


if __name__ == '__main__':
    main()
