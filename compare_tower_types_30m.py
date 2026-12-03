"""Extract team tower-type gaps at 30m and run a fair validation ablation.

Put next to train_team_win_gold_tower.py in lol_project and run:
    python compare_tower_types_30m.py

Preserves all existing files. Evaluates validation only by default because test
has already been inspected repeatedly. Does NOT add post-game match statistics.
"""
import argparse
import csv
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_team_win_gold_tower import load_data, read_splits, LANES

TYPES = ('OUTER_TURRET', 'INNER_TURRET', 'BASE_TURRET', 'NEXUS_TURRET')
COLUMNS = ('outer', 'inner', 'base', 'nexus')


def objects(path):
    with path.open(encoding='utf-8') as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        return obj
    raise ValueError(f'Invalid JSON format: {path}')


def extract(timeline_dir, original_dir, dest):
    top = pd.read_csv(original_dir / 'top_cumulative_5min.csv',
                      usecols=['matchId', 'side', 'minute', 'snapshot_minute'],
                      dtype={'matchId': str})
    top = top[(top.side == 'blue') & (top.minute == 30)].copy()
    if top.matchId.duplicated().any():
        raise ValueError('Duplicate 30-minute top checkpoints')
    checkpoints = dict(zip(top.matchId, top.snapshot_minute))
    fields = ['matchId', 'minute'] + [f'team_{t}_diff_cum' for t in COLUMNS]
    seen, unknown, invalid_owner, total_events = set(), defaultdict(int), 0, 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for file_no, path in enumerate(sorted(timeline_dir.glob('timeline_*.json')), 1):
            for timeline in objects(path):
                mid = timeline.get('metadata', {}).get('matchId')
                if mid not in checkpoints:
                    continue
                if mid in seen:
                    raise ValueError(f'Duplicate timeline match: {mid}')
                frames = sorted(timeline['info']['frames'], key=lambda x: x.get('timestamp', 0))
                frame_times = [int(f.get('timestamp', 0)) for f in frames]
                idx = bisect_left(frame_times, 30 * 60_000)
                if idx == len(frames) or frame_times[idx] - 30 * 60_000 > 15_000:
                    raise ValueError(f'30m frame missing/late: {mid}')
                cutoff = frame_times[idx]
                if abs(cutoff / 60_000 - checkpoints[mid]) > .001:
                    raise ValueError(f'Snapshot timestamp discrepancy: {mid}')
                counts = {k: {'blue': 0, 'red': 0} for k in TYPES}
                for frame in frames:
                    for event in frame.get('events', []):
                        if event.get('type') != 'BUILDING_KILL' or event.get('buildingType') != 'TOWER_BUILDING':
                            continue
                        ts = int(event.get('timestamp', -1))
                        if not (0 <= ts <= cutoff):
                            continue
                        total_events += 1
                        kind = event.get('towerType')
                        owner = event.get('teamId')
                        if kind not in counts:
                            unknown[str(kind)] += 1
                            continue
                        if owner not in (100, 200):
                            invalid_owner += 1
                            continue
                        # 'teamId' identifies the turret OWNER, not the destroyer.
                        who_destroyed = 'blue' if owner == 200 else 'red'
                        counts[kind][who_destroyed] += 1
                row = {'matchId': mid, 'minute': 30}
                for tower_type, col in zip(TYPES, COLUMNS):
                    row[f'team_{col}_diff_cum'] = (counts[tower_type]['blue'] - counts[tower_type]['red'])
                writer.writerow(row)
                seen.add(mid)
            if file_no % 200 == 0:
                print(f'Timeline files: {file_no:,} | 30m games: {len(seen):,}', flush=True)
    if set(checkpoints) != seen or unknown or invalid_owner:
        raise RuntimeError(f'Incomplete: missing={len(set(checkpoints)-seen)}, '
                           f'unknown_tower_types={dict(unknown)}, invalid_owners={invalid_owner}')
    print(f'Tower types extracted: matches={len(seen):,}, events_to_30m={total_events:,}')
    return pd.read_csv(dest, dtype={'matchId': str})


def scores(y, probs):
    return {
        'accuracy': round(float(accuracy_score(y, probs >= 0.5)), 5),
        'roc_auc': round(float(roc_auc_score(y, probs)), 5),
        'log_loss': round(float(log_loss(y, probs)), 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='datasets_5min_fixed')
    parser.add_argument('--timeline-dir', default='match_data')
    parser.add_argument('--tower-file', default='team_tower_data/team_towers_5min.csv')
    parser.add_argument('--splits-dir', default='tci_supervised_gold_tower')
    parser.add_argument('--output-dir', default='team_win_tower_types_30m')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reuse-extracted', action='store_true', help='Reuse validated tower-type CSV from previous execution')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    def resolve(p):
        p = Path(p)
        return p if p.is_absolute() else root / p
    data_dir, timeline_dir, tower_file, splits_dir, out = map(resolve,
         (args.data_dir, args.timeline_dir, args.tower_file, args.splits_dir, args.output_dir))
    out.mkdir(parents=True, exist_ok=True)
    type_path = out / 'team_tower_types_30m.csv'

    if args.reuse_extracted:
        if not type_path.exists():
            raise FileNotFoundError(type_path)
        types = pd.read_csv(type_path, dtype={'matchId': str})
    else:
        types = extract(timeline_dir, data_dir, type_path)

    base = load_data(data_dir, tower_file, [30])
    if base.duplicated(['matchId', 'minute']).any() or types.duplicated(['matchId', 'minute']).any():
        raise ValueError('Duplicate match/minute key')
    df = base.merge(types, on=['matchId', 'minute'], how='inner', validate='one_to_one')
    if len(df) != len(base) or len(df) != len(types):
        raise ValueError(f'Join mismatch: base={len(base)} types={len(types)} joined={len(df)}')
    type_features = [f'team_{t}_diff_cum' for t in COLUMNS]
    sum_of_types = df[type_features].sum(axis=1)
    mismatch = (sum_of_types != df['team_tower_diff_cum']).sum()
    if mismatch:
        raise ValueError(f'Tower breakdown != total tower gap for {mismatch} checkpoints; check towerType and event logic')
    print(f'PASS: type gaps exactly match previously extracted total tower gap ({len(df):,} games)')

    splits = read_splits(splits_dir)
    if set(df.matchId) != set.union(*splits.values()):
        raise ValueError('Train/val/test ID set differs from prior experiment')
    train = df[df.matchId.isin(splits['train'])]
    val = df[df.matchId.isin(splits['val'])]
    all_lane = [c for c in df if any(c.startswith(f'{lane}_') for lane in LANES)]
    configs = {
        'all_without_tower': all_lane + ['minute'],
        'all_total_tower': all_lane + ['team_tower_diff_cum', 'minute'],
        'all_tower_types': all_lane + type_features + ['minute'],
    }
    rows = []
    for config, features in configs.items():
        candidates = {
            'LogisticRegression': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                     LogisticRegression(max_iter=1000, random_state=args.seed)),
        }
        try:
            from xgboost import XGBClassifier
            candidates['XGBoost'] = XGBClassifier(
                n_estimators=260, max_depth=3, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.9, reg_lambda=5,
                objective='binary:logistic', eval_metric='logloss',
                random_state=args.seed, n_jobs=2)
        except ImportError:
            print('XGBoost unavailable: only LogisticRegression')
        for name, model in candidates.items():
            model.fit(train[features], train.blue_win.astype(int))
            probs = model.predict_proba(val[features])[:, 1]
            result = scores(val.blue_win.astype(int), probs)
            rows.append({'config': config, 'model': name, 'features': len(features),
                         'n_train': len(train), 'n_val': len(val), **result})
            print(f'VAL {config:19s} {name:19s} accuracy={result["accuracy"]:.4f} AUC={result["roc_auc"]:.4f}')
    table = pd.DataFrame(rows).sort_values(['roc_auc','accuracy'], ascending=False)
    table.to_csv(out / 'tower_type_ablation_validation.csv', index=False, encoding='utf-8-sig')
    best = table.iloc[0]
    print(f'\nBEST VALIDATION: {best["config"]} / {best["model"]} (AUC={best["roc_auc"]:.4f})')
    print('Note: no test scores were calculated, to avoid repeated selection on test data.')
    print('Saved:', out)


if __name__ == '__main__':
    main()
