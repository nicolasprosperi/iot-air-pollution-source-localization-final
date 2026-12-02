"""Compare 12 Extra Trees configurations using train and validation only."""
import argparse
import gc
import hashlib
import itertools
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def metrics(actual, predicted):
    errors = predicted - actual
    distances = np.linalg.norm(errors, axis=1)
    return {
        'mean_distance_m': float(distances.mean()),
        'median_distance_m': float(np.median(distances)),
        'p90_distance_m': float(np.percentile(distances, 90)),
        'rmse_x_m': float(np.sqrt(np.mean(errors[:, 0] ** 2))),
        'rmse_y_m': float(np.sqrt(np.mean(errors[:, 1] ** 2))),
        'within_500m_pct': float(np.mean(distances <= 500) * 100),
        'within_1000m_pct': float(np.mean(distances <= 1000) * 100),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts-dir', type=Path, default=Path('/artifacts'))
    parser.add_argument('--dataset-version', default='v001')
    parser.add_argument('--run-version', default='tuning-v001')
    parser.add_argument('--seed', type=int, default=int(os.getenv('MODEL_SEED', '20260917')))
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()
    for version in (args.dataset_version, args.run_version):
        if not version or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in version) or version in ('.', '..'):
            parser.error('Invalid version identifier')
    stem = args.artifacts_dir / 'datasets' / ('air_quality_scenarios_' + args.dataset_version)
    metadata_path = Path(str(stem) + '_metadata.json')
    metadata = json.loads(metadata_path.read_text())
    features = metadata['column_roles']['features']
    targets = metadata['column_roles']['targets']
    dataset_path = stem.with_suffix('.parquet')
    if dataset_path.exists():
        df = pd.read_parquet(dataset_path)
    else:
        dataset_path = stem.with_suffix('.csv')
        df = pd.read_csv(dataset_path)
    df = df.loc[df['split'].isin(['train', 'validation'])].copy()
    if len(targets) != 2 or not features or set(features) & set(targets):
        raise ValueError('Invalid input and target columns')
    if df[features + targets].isna().any().any() or not np.isfinite(df[features + targets].to_numpy()).all():
        raise ValueError('Missing or non-finite values')
    if df['scenario_id'].duplicated().any():
        raise ValueError('Repeated scenario identifiers')
    train = df.loc[df['split'] == 'train']
    validation = df.loc[df['split'] == 'validation']
    if train.empty or validation.empty:
        raise ValueError('Empty training or validation split')
    x_train, y_train = train[features], train[targets]
    x_val, y_val = validation[features], validation[targets].to_numpy()
    output = args.artifacts_dir / 'reports' / args.run_version
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    print(f'Run: {args.run_version}; seed: {args.seed}; workers: {args.n_jobs}', flush=True)
    print(f'Train: {len(train)}; validation: {len(validation)}; inputs: {len(features)}', flush=True)
    print('Selection uses validation mean distance. Test is not evaluated.', flush=True)
    for index, (trees, leaf, feature_fraction) in enumerate(itertools.product([150, 300], [1, 2, 4], [0.8, 1.0]), 1):
        config = dict(n_estimators=trees, min_samples_leaf=leaf, max_features=feature_fraction)
        print(f'[{index:02d}/12] Training {config}', flush=True)
        model = ExtraTreesRegressor(**config, random_state=args.seed, n_jobs=args.n_jobs)
        start = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(x_val)
        row = dict(candidate=index, **config, **metrics(y_val, predicted), fit_seconds=fit_seconds, predict_seconds=perf_counter() - start)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / 'results_in_execution_order.csv', index=False)
        print(f"  Mean: {row['mean_distance_m']:.3f} m; P90: {row['p90_distance_m']:.3f} m; <=500 m: {row['within_500m_pct']:.3f}%; fit: {fit_seconds:.2f} s", flush=True)
        del model
        gc.collect()
    ranked = pd.DataFrame(rows).sort_values(['mean_distance_m', 'candidate'])
    ranked.to_csv(output / 'validation_results.csv', index=False)
    baseline = next(r for r in rows if r['n_estimators'] == 300 and r['min_samples_leaf'] == 2 and r['max_features'] == 1.0)
    winner = ranked.iloc[0].to_dict()
    report = dict(
        status='completed', run_version=args.run_version, dataset_version=args.dataset_version,
        started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
        model_seed=args.seed, n_jobs=args.n_jobs, train_rows=len(train), validation_rows=len(validation),
        features=features, targets=targets, selection_metric='validation mean_distance_m',
        test_evaluated=False, baseline=baseline, selected_configuration=winner,
        validation_improvement_pct=100 * (baseline['mean_distance_m'] - winner['mean_distance_m']) / baseline['mean_distance_m'],
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        hashes=dict(dataset=sha256(dataset_path), metadata=sha256(metadata_path), script=sha256(Path(__file__))),
    )
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'best_params.json').write_text(json.dumps({k: int(winner[k]) if k != 'max_features' else float(winner[k]) for k in ('n_estimators', 'min_samples_leaf', 'max_features')}, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'Reports saved in {output}', flush=True)


if __name__ == '__main__':
    main()
