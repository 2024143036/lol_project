"""Train/save the chosen 30-minute LoL win classifier and validation plots.

Chosen BEFORE this script: 4-lane snapshot stats + four separate tower types
+ dragon gap, Logistic Regression. Excludes Baron, 5-min trends, current
inhibitor-down status. Uses the historical match-disjoint split.

Run: python final_team_win_30m.py
Optional single final test run (only once after design is frozen):
     python final_team_win_30m.py --evaluate-test

Requires train_team_win_gold_tower.py and the previously extracted CSVs.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, log_loss,
                             confusion_matrix, roc_curve, ConfusionMatrixDisplay)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_team_win_gold_tower import LANES, load_data, read_splits

KEY = ['matchId', 'minute']
TOWER_TYPES = ('outer', 'inner', 'base', 'nexus')
TOWER_COLUMNS = [f'team_{name}_diff_cum' for name in TOWER_TYPES]
DRAGON_COLUMN = 'team_dragon_diff_cum'


def get_score(y, probs):
    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=float)
    return {'n': int(len(y)),
            'accuracy': float(accuracy_score(y, probs >= 0.5)),
            'roc_auc': float(roc_auc_score(y, probs)),
            'log_loss': float(log_loss(y, probs, labels=[0, 1]))}


def resolve(root, value):
    p = Path(value)
    return p if p.is_absolute() else root / p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='datasets_5min_fixed')
    ap.add_argument('--tower-file', default='team_tower_data/team_towers_5min.csv')
    ap.add_argument('--tower-types-file', default='team_win_tower_types_30m/team_tower_types_30m.csv')
    ap.add_argument('--objectives-file', default='team_win_objectives_30m/team_objectives_30m.csv')
    ap.add_argument('--splits-dir', default='tci_supervised_gold_tower')
    ap.add_argument('--output-dir', default='team_win_final_30m')
    ap.add_argument('--evaluate-test', action='store_true',
                    help='Score untouched 30m test matches once, after model design is frozen')
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    data_dir, tower_file, types_file, obj_file, splits_dir, out = [resolve(root, p) for p in
        (args.data_dir, args.tower_file, args.tower_types_file, args.objectives_file,
         args.splits_dir, args.output_dir)]

    df = load_data(data_dir, tower_file, [30])
    if df.duplicated(KEY).any():
        raise ValueError('Duplicate 30m match checkpoints')
    for fname, columns, name in [
        (types_file, TOWER_COLUMNS, 'tower types'),
        (obj_file, [DRAGON_COLUMN], 'dragon'),
    ]:
        source = pd.read_csv(fname, dtype={'matchId': str})
        needed = KEY + columns
        if not set(needed).issubset(source.columns):
            raise ValueError(f'{name}: missing columns {set(needed)-set(source.columns)}')
        if source.duplicated(KEY).any():
            raise ValueError(f'Duplicated {name} checkpoints')
        old_n = len(df)
        df = df.merge(source[needed], on=KEY, how='inner', validate='one_to_one')
        if len(df) != old_n:
            raise ValueError(f'{name}: {old_n-len(df)} matches lost in join')
    if not (df[TOWER_COLUMNS].sum(axis=1) == df['team_tower_diff_cum']).all():
        raise ValueError('Sum of four tower types differs from existing team tower difference')
    if df.minute.nunique() != 1 or df.minute.iloc[0] != 30:
        raise ValueError('This experiment must use 30-minute snapshots only')

    lane_columns = [c for c in df.columns if any(c.startswith(f'{lane}_') for lane in LANES)]
    features = lane_columns + TOWER_COLUMNS + ['minute', DRAGON_COLUMN]
    if len(features) != len(set(features)):
        raise ValueError('Duplicate features')
    if any(c in features for c in ('blue_win', 'team_tower_diff_cum',
                                   'team_baron_diff_cum', 'team_inhibitor_diff_cum')):
        raise ValueError('Unexpected or forbidden feature')
    if any(('change_5m' in c or 'inhibitor_down' in c) for c in features):
        raise ValueError('Excluded time trend or inhibitor status found')

    partitions = read_splits(splits_dir)
    if not set(df.matchId).issubset(set().union(*partitions.values())):
        raise ValueError('Unknown match outside the original split')
    data = {name: df[df.matchId.isin(ids)].copy() for name, ids in partitions.items()}
    if len(df) != sum(len(frame) for frame in data.values()):
        raise ValueError('Mismatch in split coverage')
    if min(map(len, data.values())) == 0:
        raise ValueError('Empty split')
    print('30m matches:', {name:len(frame) for name,frame in data.items()})
    print(f'Input features: {len(features)}; separate tower types: {TOWER_COLUMNS}; dragon included')
    print('Excluded: Baron, trends, current inhibitor status')

    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42),
    )
    tr, val = data['train'], data['val']
    model.fit(tr[features], tr.blue_win.astype(int))
    prob = model.predict_proba(val[features])[:, 1]
    score = get_score(val.blue_win, prob)
    print('VALIDATION n={n:,} accuracy={accuracy:.4f} AUC={roc_auc:.4f} '
          'log_loss={log_loss:.4f}'.format(**score))

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({'pipeline': model, 'features': features, 'model_name': 'LogisticRegression',
                 'minute': 30, 'target': 'eventual_blue_win',
                 'feature_set': 'four_lanes_plus_tower_types_plus_dragon'},
                out / 'final_team_win_model.joblib')

    val_preds = val[KEY + ['blue_win']].copy()
    val_preds['blue_win_probability'] = prob
    val_preds['predicted_blue_win'] = (prob >= 0.5).astype(int)
    val_preds.to_csv(out / 'validation_predictions.csv', index=False, encoding='utf-8-sig')
    coefficient = pd.DataFrame({
        'feature': features,
        'standardized_coefficient': model.named_steps['logisticregression'].coef_[0]
    })
    coefficient['odds_ratio_per_1sd'] = np.exp(np.clip(coefficient.standardized_coefficient, -50, 50))
    coefficient.sort_values('standardized_coefficient', key=abs, ascending=False).to_csv(
        out / 'standardized_coefficients.csv', index=False, encoding='utf-8-sig')

    y = val.blue_win.astype(int).to_numpy()
    fpr, tpr, _ = roc_curve(y, prob)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(fpr, tpr, linewidth=2, label=f'Validation AUC = {score["roc_auc"]:.4f}')
    ax.plot([0,1],[0,1], linestyle='--', color='gray', label='Random')
    ax.set(xlabel='False positive rate', ylabel='True positive rate',
           title='30-min win prediction: validation ROC')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(out/'validation_roc.png', dpi=180)
    plt.close(fig)

    cm = confusion_matrix(y, prob >= .5, labels=[0,1])
    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(cm, display_labels=['Red wins','Blue wins']).plot(
        ax=ax, cmap='Blues', colorbar=False, values_format='d')
    ax.set_title('30-min win prediction: validation confusion matrix')
    fig.tight_layout()
    fig.savefig(out/'validation_confusion_matrix.png',dpi=180)
    plt.close(fig)

    show = coefficient[coefficient.feature.isin(TOWER_COLUMNS + [DRAGON_COLUMN])].copy()
    show = show.sort_values('standardized_coefficient')
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.barh(show['feature'], show['standardized_coefficient'])
    ax.axvline(0, color='gray', linewidth=1)
    ax.set(xlabel='Standardized logistic coefficient (association, not causality)',
           title='Tower types and dragon coefficients')
    fig.tight_layout()
    fig.savefig(out/'tower_dragon_coefficients.png',dpi=180)
    plt.close(fig)

    info = {
        'model': 'LogisticRegression', 'minute': 30,
        'configuration': 'four lanes + four tower-type differences + dragon gap',
        'excluded': ['Baron','recent 5-minute changes','inhibitor current state'],
        'validation': score,
        'split_games_at_30m': {name:len(frame) for name,frame in data.items()},
        'features': features,
        'test_evaluated': bool(args.evaluate_test),
        'note': ('Validation is reused across project iterations. Report performance '
                 'as exploratory; an untouched external test set is preferable.'),
    }
    if args.evaluate_test:
        test = data['test']
        test_prob = model.predict_proba(test[features])[:,1]
        ts = get_score(test.blue_win, test_prob)
        info['test'] = ts
        preds = test[KEY+['blue_win']].copy()
        preds['blue_win_probability'] = test_prob
        preds['predicted_blue_win'] = (test_prob >= 0.5).astype(int)
        preds.to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
        print('TEST n={n:,} accuracy={accuracy:.4f} AUC={roc_auc:.4f} '
              'log_loss={log_loss:.4f}'.format(**ts))
    else:
        print('TEST not evaluated. Add --evaluate-test only for a final frozen-design report.')
    (out/'experiment_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',out)

if __name__ == '__main__':
    main()
