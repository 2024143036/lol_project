"""Predict the eventual blue-team win from four simultaneous lane snapshots.

Run in lol_project:
    python train_team_win_gold_tower.py

Uses existing 5-min snapshot CSVs and team_towers_5min.csv. Match-disjoint
train/validation/test assignments are read from tci_supervised_gold_tower.
No future/end-of-match information is used as input. Does not overwrite TCI.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LANES = ('top', 'jungle', 'middle', 'bottom')
BASE = ('cs', 'kills', 'deaths', 'assists', 'damage_to_champions', 'total_damage_taken')
JUNGLE = ('dragon_participation', 'herald_participation')
SPLITS = ('train', 'val', 'test')
CHECKPOINTS = (5, 10, 15, 20, 25, 30)


def read_splits(folder):
    splits = {}
    for split in SPLITS:
        path = folder / f'top_{split}.csv'
        ids = set(pd.read_csv(path, usecols=['matchId'], dtype={'matchId': str})['matchId'])
        if not ids:
            raise ValueError(f'Empty split: {path}')
        splits[split] = ids
    if any(splits[a] & splits[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Train/validation/test match IDs overlap')
    return splits


def load_data(data_dir, tower_file, minutes):
    key = ['matchId', 'minute']
    combined = None
    for lane in LANES:
        fields = [f'{feat}_diff_cum' for feat in BASE + (JUNGLE if lane == 'jungle' else ())]
        required = key + ['side', 'win', 'gold_diff_cum'] + fields
        df = pd.read_csv(data_dir / f'{lane}_cumulative_5min.csv',
                         usecols=required, dtype={'matchId': str})
        df = df.loc[df['side'] == 'blue'].drop(columns='side')
        df = df[df['minute'].isin(minutes)]
        if df.duplicated(key).any():
            raise ValueError(f'Duplicate blue checkpoints for {lane}')
        renamed = {c: f'{lane}_{c}' for c in ['gold_diff_cum'] + fields}
        if lane != 'top':
            df = df.drop(columns='win')
        df = df.rename(columns=renamed)
        combined = df if combined is None else combined.merge(df, on=key, how='inner', validate='one_to_one')
        print(f'Loaded {lane}: {len(df):,} blue checkpoints', flush=True)

    towers = pd.read_csv(tower_file, usecols=key + ['blue_win', 'team_tower_diff_cum'],
                         dtype={'matchId': str})
    towers = towers[towers['minute'].isin(minutes)]
    if towers.duplicated(key).any():
        raise ValueError('Duplicate team tower checkpoints')
    combined = combined.merge(towers, on=key, how='inner', validate='one_to_one')
    if len(combined) != len(towers):
        raise ValueError('Lost some checkpoints while joining lanes/towers')
    if not np.array_equal(combined['win'].to_numpy(dtype=int), combined['blue_win'].to_numpy(dtype=int)):
        raise ValueError('Mismatch in eventual blue win labels')
    combined = combined.drop(columns=['win'])
    if combined.isna().any().any():
        raise ValueError('Missing value in joined dataset')
    if not set(np.unique(combined['blue_win'])).issubset({0, 1}):
        raise ValueError('Invalid win labels')
    return combined


def score(y, probs):
    pred = (probs >= 0.5).astype(int)
    return {
        'n': len(y),
        'accuracy': round(float(accuracy_score(y, pred)), 4),
        'roc_auc': round(float(roc_auc_score(y, probs)), 4) if len(np.unique(y)) == 2 else None,
        'log_loss': round(float(log_loss(y, probs, labels=[0, 1])), 4),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', default='datasets_5min_fixed')
    p.add_argument('--tower-file', default='team_tower_data/team_towers_5min.csv')
    p.add_argument('--splits-dir', default='tci_supervised_gold_tower')
    p.add_argument('--output-dir', default='team_win_results_gold_tower')
    p.add_argument('--minutes', type=int, nargs='+', default=list(CHECKPOINTS))
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    def path(x):
        x = Path(x)
        return x if x.is_absolute() else root / x
    data_dir, tower_file, splits_dir, out_dir = map(path,
        (a.input_dir, a.tower_file, a.splits_dir, a.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    minutes = sorted(set(a.minutes))
    splits = read_splits(splits_dir)
    df = load_data(data_dir, tower_file, minutes)
    expected = set.union(*splits.values())
    if set(df.matchId) != expected:
        raise ValueError('Joined data has different match IDs than the original splits')
    df['split'] = ''
    for part, ids in splits.items():
        df.loc[df.matchId.isin(ids), 'split'] = part
    if (df['split'] == '').any():
        raise ValueError('Unassigned split')
    print('Joined rows:', len(df), 'unique matches:', df.matchId.nunique(), flush=True)
    print('Split games:', {part:len(ids) for part,ids in splits.items()}, flush=True)

    gold_cols = [f'{lane}_gold_diff_cum' for lane in LANES]
    all_lane_cols = [c for c in df if any(c.startswith(f'{lane}_') for lane in LANES)]
    tower_col = 'team_tower_diff_cum'
    feature_sets = {
        'four_lane_gold': gold_cols + ['minute'],
        'four_lane_gold_tower': gold_cols + [tower_col, 'minute'],
        'four_lane_all_tower': all_lane_cols + [tower_col, 'minute'],
    }
    # Team-level gold gap is encoded through the four independent lane gaps.
    train = df[df.split == 'train']
    val = df[df.split == 'val']
    test = df[df.split == 'test']
    results, candidates = [], {}
    for label, features in feature_sets.items():
        estimators = {
            'LogisticRegression': make_pipeline(
                SimpleImputer(strategy='median'), StandardScaler(),
                LogisticRegression(max_iter=1000, random_state=a.seed)),
        }
        try:
            from xgboost import XGBClassifier
            estimators['XGBoost'] = XGBClassifier(
                n_estimators=260, max_depth=3, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.9, reg_lambda=5,
                objective='binary:logistic', eval_metric='logloss',
                random_state=a.seed, n_jobs=2)
        except ImportError:
            print('XGBoost not installed: running LogisticRegression only')

        for name, model in estimators.items():
            model.fit(train[features], train.blue_win.astype(int))
            probs = model.predict_proba(val[features])[:, 1]
            m = score(val.blue_win.astype(int), probs)
            results.append({'feature_set':label, 'model':name, 'split':'val', 'minute':'all', **m})
            print(f'VAL {label:23} {name:19} accuracy={m["accuracy"]:.4f} AUC={m["roc_auc"]:.4f}', flush=True)
            candidates[(label,name)] = (m['roc_auc'], -m['log_loss'], model, features)
            for minute in minutes:
                x = val[val.minute == minute]
                if not x.empty:
                    s = score(x.blue_win.astype(int), model.predict_proba(x[features])[:,1])
                    results.append({'feature_set':label, 'model':name, 'split':'val', 'minute':minute, **s})

    selected = max(candidates, key=lambda k: candidates[k][:2])
    _, _, model, features = candidates[selected]
    print(f'\nSELECTED BY VALIDATION: {selected[0]} / {selected[1]}', flush=True)
    pred = model.predict_proba(test[features])[:, 1]
    m = score(test.blue_win.astype(int), pred)
    results.append({'feature_set':selected[0], 'model':selected[1], 'split':'test', 'minute':'all', **m})
    print(f'TEST overall: n={m["n"]:,}, accuracy={m["accuracy"]:.4f}, AUC={m["roc_auc"]:.4f}, log_loss={m["log_loss"]:.4f}')
    for minute in minutes:
        s_df = test[test.minute == minute]
        if s_df.empty:
            continue
        p_min = model.predict_proba(s_df[features])[:, 1]
        s = score(s_df.blue_win.astype(int), p_min)
        results.append({'feature_set':selected[0], 'model':selected[1], 'split':'test', 'minute':minute, **s})
        print(f'TEST {minute:2}m: n={s["n"]:5,} accuracy={s["accuracy"]:.4f}, AUC={s["roc_auc"]:.4f}')

    pd.DataFrame(results).to_csv(out_dir / 'win_model_comparison.csv', index=False, encoding='utf-8-sig')
    predictions = test[['matchId','minute','blue_win']].copy()
    predictions['blue_win_probability'] = pred
    predictions.to_csv(out_dir / 'test_win_predictions.csv', index=False, encoding='utf-8-sig')
    joblib.dump({'pipeline':model, 'features':features, 'model_name':selected[1],
                 'feature_set':selected[0]}, out_dir / 'best_win_model.joblib')
    (out_dir / 'experiment_info.json').write_text(json.dumps({
        'selected':{'features': selected[0], 'model': selected[1]},
        'input_features':features, 'minutes': minutes,
        'split_matches': {part:len(ids) for part,ids in splits.items()},
        'selection_rule':'Highest overall validation ROC-AUC (tie-break: lowest validation log loss)',
        'evaluation_note':'One blue-side snapshot per match/minute. Same match appears at multiple minutes only within the SAME split.',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nSaved:', out_dir, flush=True)

if __name__ == '__main__':
    main()
