"""30-minute LoL win-prediction validation ablation: dragon, Baron, inhibitors.

Place beside train_team_win_gold_tower.py and compare_tower_types_30m.py.
Run: python compare_objectives_30m.py

Uses 30m tower-type CSV previously extracted, existing lane CSVs and original
match-disjoint split. Extracts only events occurring by the actual 30m snapshot.
Does NOT score test data or use end-of-match features.
"""
import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_team_win_gold_tower import LANES, load_data, read_splits

TOWER_TYPES = ('outer', 'inner', 'base', 'nexus')
OBJ_NAMES = ('dragon', 'elder', 'baron', 'inhibitor')
OBJ_COLUMNS = [f'team_{x}_diff_cum' for x in OBJ_NAMES]


def load_json_objects(path):
    with path.open(encoding='utf-8') as f:
        value = json.load(f)
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    raise ValueError(f'Unexpected JSON structure: {path}')


def determine_killer_team(event):
    # Most team monster kills include killerId (1-5 blue; 6-10 red).
    # Prefer explicit killerTeamId when available. Do not attribute unknown kills.
    direct = event.get('killerTeamId')
    if direct in (100, 200):
        return direct
    pid = event.get('killerId')
    if isinstance(pid, int) and 1 <= pid <= 10:
        return 100 if pid <= 5 else 200
    return None


def extract_objectives(timeline_dir, original_dir, output):
    checkpoints = pd.read_csv(original_dir / 'top_cumulative_5min.csv',
                              usecols=['matchId','side','minute','snapshot_minute'],
                              dtype={'matchId':str})
    checkpoints = checkpoints[(checkpoints.side == 'blue') & (checkpoints.minute == 30)]
    if checkpoints.matchId.duplicated().any():
        raise ValueError('Duplicate 30m checkpoints')
    timestamps = dict(zip(checkpoints.matchId, checkpoints.snapshot_minute))
    columns = ['matchId', 'minute'] + OBJ_COLUMNS
    seen = set()
    unassigned_monsters = Counter()
    event_counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for index, path in enumerate(sorted(timeline_dir.glob('timeline_*.json')), 1):
            for timeline in load_json_objects(path):
                mid = timeline.get('metadata', {}).get('matchId')
                if mid not in timestamps:
                    continue
                if mid in seen:
                    raise ValueError(f'Duplicate timeline: {mid}')
                frames = sorted(timeline['info']['frames'], key=lambda x: x.get('timestamp',0))
                frame_times = [int(frame.get('timestamp',0)) for frame in frames]
                fi = bisect_left(frame_times, 30 * 60000)
                if fi == len(frames) or frame_times[fi] - 30 * 60000 > 15000:
                    raise ValueError(f'Missing/late 30m snapshot: {mid}')
                cutoff = frame_times[fi]
                if abs(cutoff / 60000 - timestamps[mid]) > 0.001:
                    raise ValueError(f'Snapshot time mismatch: {mid}')
                counts = {key:{100:0,200:0} for key in OBJ_NAMES}
                for frame in frames:
                    for event in frame.get('events',[]):
                        ts = event.get('timestamp')
                        if not isinstance(ts,(int,float)) or ts < 0 or ts > cutoff:
                            continue
                        kind = event.get('type')
                        if kind == 'ELITE_MONSTER_KILL':
                            monster = event.get('monsterType')
                            if monster not in ('DRAGON','BARON_NASHOR'):
                                continue
                            team = determine_killer_team(event)
                            if team is None:
                                unassigned_monsters[monster] += 1
                                continue
                            if monster == 'DRAGON':
                                counts['dragon'][team] += 1
                                if event.get('monsterSubType') == 'ELDER_DRAGON':
                                    counts['elder'][team] += 1
                                event_counts['dragon'] += 1
                            else:
                                counts['baron'][team] += 1
                                event_counts['baron'] += 1
                        elif kind == 'BUILDING_KILL' and event.get('buildingType') == 'INHIBITOR_BUILDING':
                            # For buildings teamId denotes OWNER; the destroying team is opposite.
                            owner = event.get('teamId')
                            if owner not in (100,200):
                                raise ValueError(f'Unknown inhibitor owner teamId: {mid}: {owner}')
                            counts['inhibitor'][200 if owner == 100 else 100] += 1
                            event_counts['inhibitor'] += 1
                row = {'matchId':mid,'minute':30}
                for key in OBJ_NAMES:
                    row[f'team_{key}_diff_cum'] = counts[key][100] - counts[key][200]
                writer.writerow(row)
                seen.add(mid)
            if index % 200 == 0:
                print(f'Timeline files: {index:,} | 30m matches: {len(seen):,}', flush=True)
    missing = set(timestamps) - seen
    if missing:
        raise ValueError(f'Missing timelines for {len(missing)} 30m matches')
    print('Objective events extracted:',dict(event_counts))
    print('Monster events without team ownership:',dict(unassigned_monsters))
    if unassigned_monsters:
        print('WARNING: Events without killer-team evidence were not assigned. Review counts.')
    return pd.read_csv(output,dtype={'matchId':str})


def scores(y,p):
    return {'accuracy':round(float(accuracy_score(y,p >= .5)),5),
            'roc_auc':round(float(roc_auc_score(y,p)),5),
            'log_loss':round(float(log_loss(y,p,labels=[0,1])),5)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir',default='datasets_5min_fixed')
    p.add_argument('--timeline-dir',default='match_data')
    p.add_argument('--tower-file',default='team_tower_data/team_towers_5min.csv')
    p.add_argument('--tower-types-file',default='team_win_tower_types_30m/team_tower_types_30m.csv')
    p.add_argument('--splits-dir',default='tci_supervised_gold_tower')
    p.add_argument('--output-dir',default='team_win_objectives_30m')
    p.add_argument('--reuse-extracted',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    def resolve(name):
        path=Path(name)
        return path if path.is_absolute() else root/path
    data_dir,timeline_dir,tower_file,types_file,splits_dir,out=map(resolve,
        (args.data_dir,args.timeline_dir,args.tower_file,args.tower_types_file,args.splits_dir,args.output_dir))
    out.mkdir(parents=True,exist_ok=True)
    saved_obj=out/'team_objectives_30m.csv'
    if args.reuse_extracted:
        if not saved_obj.exists():
            raise FileNotFoundError(saved_obj)
        objective=pd.read_csv(saved_obj,dtype={'matchId':str})
    else:
        objective=extract_objectives(timeline_dir,data_dir,saved_obj)
    if not types_file.exists():
        raise FileNotFoundError(f'Run compare_tower_types_30m.py first: {types_file}')
    types=pd.read_csv(types_file,dtype={'matchId':str})
    base=load_data(data_dir,tower_file,[30])
    key=['matchId','minute']
    for name,table in [('base',base),('types',types),('objectives',objective)]:
        if table.duplicated(key).any():
            raise ValueError(f'Duplicated match/minute in {name}')
    df=base.merge(types,on=key,how='inner',validate='one_to_one').merge(
        objective,on=key,how='inner',validate='one_to_one')
    if not (len(base)==len(types)==len(objective)==len(df)):
        raise ValueError(f'Row mismatch: base={len(base)}, types={len(types)}, obj={len(objective)}, merged={len(df)}')
    type_features=[f'team_{t}_diff_cum' for t in TOWER_TYPES]
    if not (df[type_features].sum(axis=1)==df.team_tower_diff_cum).all():
        raise ValueError('Tower types do not sum to original total')
    original_splits=read_splits(splits_dir)
    assigned=set().union(*original_splits.values())
    unknown=set(df.matchId)-assigned
    if unknown:
        raise ValueError(f'{len(unknown)} matches absent from original split')
    train=df[df.matchId.isin(original_splits['train'])]
    val=df[df.matchId.isin(original_splits['val'])]
    test=df[df.matchId.isin(original_splits['test'])]
    if len(train)+len(val)+len(test)!=len(df) or min(len(train),len(val))==0:
        raise ValueError('Invalid split assignment')
    print('30m train/val/test:',len(train),len(val),len(test))
    lane_features=[c for c in df if any(c.startswith(f'{lane}_') for lane in LANES)]
    baseline=lane_features+type_features+['minute']
    configs={
        'tower_types_only':baseline,
        'plus_dragon':baseline+[OBJ_COLUMNS[0]],
        'plus_dragon_baron':baseline+OBJ_COLUMNS[:3],
        'plus_all_objectives':baseline+OBJ_COLUMNS,
    }
    rows=[]
    for label,features in configs.items():
        estimators={'LogisticRegression':make_pipeline(
            SimpleImputer(strategy='median'),StandardScaler(),
            LogisticRegression(max_iter=1000,random_state=args.seed))}
        try:
            from xgboost import XGBClassifier
            estimators['XGBoost']=XGBClassifier(
                n_estimators=260,max_depth=3,learning_rate=.05,
                subsample=.85,colsample_bytree=.9,reg_lambda=5,
                objective='binary:logistic',eval_metric='logloss',
                random_state=args.seed,n_jobs=2)
        except ImportError:
            print('XGBoost unavailable; LogisticRegression only')
        for model_name,model in estimators.items():
            model.fit(train[features],train.blue_win.astype(int))
            probabilities=model.predict_proba(val[features])[:,1]
            result=scores(val.blue_win.astype(int),probabilities)
            rows.append({'config':label,'model':model_name,'n_features':len(features),
                         'n_train':len(train),'n_val':len(val),**result})
            print(f'VAL {label:23s} {model_name:19s} '
                  f'accuracy={result["accuracy"]:.4f} AUC={result["roc_auc"]:.4f}',flush=True)
    results=pd.DataFrame(rows).sort_values(['roc_auc','accuracy'],ascending=False)
    results.to_csv(out/'objectives_ablation_validation.csv',index=False,encoding='utf-8-sig')
    winner=results.iloc[0]
    print(f'\nBEST VAL: {winner["config"]} / {winner["model"]} '
          f'(accuracy={winner["accuracy"]:.4f}, AUC={winner["roc_auc"]:.4f})')
    print('TEST not evaluated; select and compare by validation only.')
    print('Saved:',out)


if __name__=='__main__':
    main()
