"""Compare learned tower-type coefficients vs fixed 1:2:3:4 weights at 30m.

Run from lol_project:
    python compare_tower_weights_30m.py

Requires previously extracted tower types and objectives CSVs. Keeps original
match-disjoint train/val/test assignments; evaluates VALIDATION only.
Does not change existing datasets or models.
"""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_team_win_gold_tower import LANES, load_data, read_splits

TYPES = ('outer', 'inner', 'base', 'nexus')
WEIGHTS = (1, 2, 3, 4)
KEY = ['matchId', 'minute']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='datasets_5min_fixed')
    ap.add_argument('--tower-file', default='team_tower_data/team_towers_5min.csv')
    ap.add_argument('--tower-types-file', default='team_win_tower_types_30m/team_tower_types_30m.csv')
    ap.add_argument('--objectives-file', default='team_win_objectives_30m/team_objectives_30m.csv')
    ap.add_argument('--splits-dir', default='tci_supervised_gold_tower')
    ap.add_argument('--output-dir', default='team_win_tower_weights_30m')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    def p(value):
        target = Path(value)
        return target if target.is_absolute() else root / target
    data_dir, tower_file, type_file, objectives_file, splits_dir, output_dir = map(p, (
        args.data_dir, args.tower_file, args.tower_types_file,
        args.objectives_file, args.splits_dir, args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_dir, tower_file, [30])
    type_cols = [f'team_{name}_diff_cum' for name in TYPES]
    for csv_path, columns, label in [
        (type_file, type_cols, 'tower types'),
        (objectives_file, ['team_dragon_diff_cum'], 'objectives'),
    ]:
        source = pd.read_csv(csv_path, dtype={'matchId': str})
        missing = set(KEY + columns) - set(source.columns)
        if missing:
            raise ValueError(f'{label}: missing columns {sorted(missing)}')
        if source.duplicated(KEY).any():
            raise ValueError(f'{label}: duplicated match/minute')
        original_size = len(df)
        df = df.merge(source[KEY + columns], on=KEY, how='inner', validate='one_to_one')
        if len(df) != original_size:
            raise ValueError(f'{label}: missing data for {original_size - len(df)} matches')

    if df.duplicated(KEY).any():
        raise ValueError('Duplicated match/minute in combined dataset')
    if not (df[type_cols].sum(axis=1) == df['team_tower_diff_cum']).all():
        raise ValueError('Tower types do not sum to total tower gap')

    df['tower_weighted_1234_diff'] = sum(
        weight * df[col] for weight, col in zip(WEIGHTS, type_cols))
    all_lane = [col for col in df.columns if any(col.startswith(f'{lane}_') for lane in LANES)]
    common = all_lane + ['minute', 'team_dragon_diff_cum']
    configurations = {
        'total_tower': common + ['team_tower_diff_cum'],
        'separate_types': common + type_cols,
        'fixed_weights_1234': common + ['tower_weighted_1234_diff'],
    }
    splits = read_splits(splits_dir)
    ids = set(df.matchId)
    if not ids.issubset(set().union(*splits.values())):
        raise ValueError('Unknown match IDs outside original split')
    train = df[df.matchId.isin(splits['train'])]
    val = df[df.matchId.isin(splits['val'])]
    test = df[df.matchId.isin(splits['test'])]
    if min(map(len, [train, val, test])) == 0:
        raise ValueError('Empty partition')
    print(f'30m matches: train={len(train):,}, val={len(val):,}, test={len(test):,} (test untouched)')
    print('Fixed tower weights: OUTER=1, INNER=2, BASE=3, NEXUS=4')
    rows = []
    for label, columns in configurations.items():
        if len(columns) != len(set(columns)):
            raise ValueError(f'Duplicate features in {label}')
        models = {
            'LogisticRegression': make_pipeline(
                SimpleImputer(strategy='median'), StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=args.seed))
        }
        try:
            from xgboost import XGBClassifier
            models['XGBoost'] = XGBClassifier(
                n_estimators=260, max_depth=3, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.9, reg_lambda=5,
                objective='binary:logistic', eval_metric='logloss',
                random_state=args.seed, n_jobs=2)
        except ImportError:
            print('XGBoost unavailable: LogisticRegression only')
        for model_name, model in models.items():
            model.fit(train[columns], train.blue_win.astype(int))
            probs = model.predict_proba(val[columns])[:, 1]
            truth = val.blue_win.astype(int)
            metrics = {
                'accuracy': round(float(accuracy_score(truth, probs >= .5)), 5),
                'roc_auc': round(float(roc_auc_score(truth, probs)), 5),
                'log_loss': round(float(log_loss(truth, probs, labels=[0, 1])), 5),
            }
            rows.append({'config': label, 'model': model_name,
                         'train_matches': len(train), 'val_matches': len(val),
                         'n_features': len(columns), **metrics})
            print(f'VAL {label:19s} {model_name:19s} '
                  f'accuracy={metrics["accuracy"]:.4f} AUC={metrics["roc_auc"]:.4f}')

    results = pd.DataFrame(rows).sort_values(['roc_auc', 'accuracy'], ascending=False)
    target = output_dir / 'tower_weight_comparison_validation.csv'
    results.to_csv(target, index=False, encoding='utf-8-sig')
    best = results.iloc[0]
    print(f'\nBEST VALIDATION (AUC): {best["config"]} / {best["model"]} '
          f'accuracy={best["accuracy"]:.4f} AUC={best["roc_auc"]:.4f}')
    print('TEST not evaluated. Existing models and datasets were not modified.')
    print('Saved:', target)


if __name__ == '__main__':
    main()
