"""30m LoL win validation: 25->30m trends + inhibitors currently down.

Requires local project files:
  train_team_win_gold_tower.py
  datasets_5min_fixed/{lane}_cumulative_5min.csv
  team_tower_data/team_towers_5min.csv
  team_win_tower_types_30m/team_tower_types_30m.csv
  team_win_objectives_30m/team_objectives_30m.csv
  tci_supervised_gold_tower/top_{train,val,test}.csv
  match_data/timeline_*.json  (first run only)

Run: python compare_trends_inhibitors_30m.py
Again: python compare_trends_inhibitors_30m.py --reuse-extracted

No test evaluation, no match-end features. Saved to separate folder.
"""
import argparse
import csv
import json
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

TOWER_KINDS = ('outer', 'inner', 'base', 'nexus')
OBJECTIVES = ('dragon', 'elder', 'baron', 'inhibitor')
MINUTE_MS = 60000
FIVE_MIN = 300000


def timeline_objects(path):
    with path.open(encoding='utf-8') as handle:
        objects = json.load(handle)
    if isinstance(objects, dict):
        return [objects]
    if isinstance(objects, list):
        return objects
    raise ValueError(f'Bad JSON: {path}')


def inhibitor_status_at_30m(timeline_dir, original_dir, dest, respawn_ms=FIVE_MIN):
    """Use explicit respawn events, plus 5-minute fallback when no respawn event.

    BUILDING_KILL teamId = owner (the team that lost the inhibitor).
    For each (teamId, laneType), the inhibitor is down at cutoff iff latest
    destruction hasn't been explicitly respawned and elapsed time < respawn_ms.
    """
    checkpoints = pd.read_csv(
        original_dir/'top_cumulative_5min.csv',
        usecols=['matchId','minute','side','snapshot_minute'],
        dtype={'matchId':str})
    checkpoints = checkpoints[(checkpoints.minute==30)&(checkpoints.side=='blue')]
    if checkpoints.matchId.duplicated().any():
        raise ValueError('Duplicate 30-minute blue match checkpoints')
    cutoffs = dict(zip(checkpoints.matchId, (checkpoints.snapshot_minute*MINUTE_MS).round().astype(int)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = ['matchId', 'minute', 'inhibitor_down_diff_30m',
              'blue_inhibitors_down_30m','red_inhibitors_down_30m',
              'blue_inhibitors_destroyed_current_30m','red_inhibitors_destroyed_current_30m']
    seen = set()
    counts = Counter()
    with dest.open('w', newline='', encoding='utf-8-sig') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fields)
        writer.writeheader()
        for file_number, path in enumerate(sorted(timeline_dir.glob('timeline_*.json')), 1):
            for timeline in timeline_objects(path):
                mid = timeline.get('metadata',{}).get('matchId')
                if mid not in cutoffs:
                    continue
                if mid in seen:
                    raise ValueError(f'Duplicate timeline for {mid}')
                cutoff = cutoffs[mid]
                # Timestamp in CSV is rounded to 0.001 min (<=30ms error).
                # Re-obtain precise timestamp as in original snapshot extractor.
                frames = timeline['info']['frames']
                eligible = [int(f.get('timestamp',0)) for f in frames if
                            30*MINUTE_MS <= int(f.get('timestamp',0)) <= 30*MINUTE_MS+15000]
                if not eligible:
                    raise ValueError(f'30m snapshot missing: {mid}')
                cutoff = min(eligible)
                if abs(cutoff-cutoffs[mid]) > 60:
                    raise ValueError(f'30m snapshot mismatch: {mid}, {cutoff}, {cutoffs[mid]}')
                events = []
                for frame in frames:
                    for ev in frame.get('events',[]):
                        ts = ev.get('timestamp',-1)
                        if not isinstance(ts,(int,float)) or ts<0 or ts>cutoff:
                            continue
                        typ = ev.get('type')
                        if (typ=='BUILDING_KILL' and ev.get('buildingType')=='INHIBITOR_BUILDING') or typ=='INHIBITOR_RESPAWN':
                            events.append((int(ts),0 if typ=='BUILDING_KILL' else 1,ev))
                # In the extremely unusual case of tied timestamps, process kills before respawns.
                events.sort(key=lambda entry:(entry[0], entry[1]))
                latest_kill = {}   # (owner team, lane) -> last destroyed timestamp
                respawned = set()  # explicitly respawned since last destruction
                for ts,_,ev in events:
                    typ=ev['type']
                    owner=ev.get('teamId')
                    lane=ev.get('laneType')
                    if owner not in (100,200) or lane not in ('TOP_LANE','MID_LANE','BOT_LANE'):
                        raise ValueError(f'{mid}: malformed inhibitor event {typ}: teamId={owner}, laneType={lane}')
                    key=(owner,lane)
                    if typ=='BUILDING_KILL':
                        latest_kill[key]=ts
                        respawned.discard(key)
                        counts['kills']+=1
                    else:
                        respawned.add(key)
                        counts['respawns']+=1
                down={100:0,200:0}
                for key,ts in latest_kill.items():
                    if key not in respawned and cutoff-ts<respawn_ms:
                        down[key[0]]+=1
                if max(down.values())>3:
                    raise ValueError(f'{mid}: impossible inhibitor count {down}')
                writer.writerow({
                    'matchId':mid,'minute':30,
                    'inhibitor_down_diff_30m':down[200]-down[100], # blue advantage
                    'blue_inhibitors_down_30m':down[100],
                    'red_inhibitors_down_30m':down[200],
                    'blue_inhibitors_destroyed_current_30m':down[200],
                    'red_inhibitors_destroyed_current_30m':down[100],
                })
                seen.add(mid)
            if file_number%200==0:
                print(f'Timeline files: {file_number:,} | inhibitor states: {len(seen):,}',flush=True)
    missing=set(cutoffs)-seen
    if missing:
        raise ValueError(f'No timeline for {len(missing)} games')
    print(f'Extracted current inhibitor states: {len(seen):,} games; '
          f'kill events={counts["kills"]:,}; respawn events={counts["respawns"]:,}',flush=True)
    print('Current down state uses explicit respawn events plus 300-second fallback. '
          'Check the respawn duration for the game patch.')
    return pd.read_csv(dest,dtype={'matchId':str})


def performance(y, prob):
    return {'accuracy':round(float(accuracy_score(y,prob>=0.5)),5),
            'roc_auc':round(float(roc_auc_score(y,prob)),5),
            'log_loss':round(float(log_loss(y,prob,labels=[0,1])),5)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',default='datasets_5min_fixed')
    parser.add_argument('--tower-file',default='team_tower_data/team_towers_5min.csv')
    parser.add_argument('--tower-types-file',default='team_win_tower_types_30m/team_tower_types_30m.csv')
    parser.add_argument('--objectives-file',default='team_win_objectives_30m/team_objectives_30m.csv')
    parser.add_argument('--timeline-dir',default='match_data')
    parser.add_argument('--splits-dir',default='tci_supervised_gold_tower')
    parser.add_argument('--output-dir',default='team_win_trends_inhibitors_30m')
    parser.add_argument('--reuse-extracted',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    def p(x):
        x=Path(x)
        return x if x.is_absolute() else root/x
    original,tower_file,type_file,obj_file,timeline_dir,splits_dir,out=map(p,
        (args.data_dir,args.tower_file,args.tower_types_file,args.objectives_file,
         args.timeline_dir,args.splits_dir,args.output_dir))
    out.mkdir(parents=True,exist_ok=True)
    state_file=out/'inhibitor_current_state_30m.csv'
    if args.reuse_extracted:
        if not state_file.exists():
            raise FileNotFoundError(state_file)
        status=pd.read_csv(state_file,dtype={'matchId':str})
    else:
        status=inhibitor_status_at_30m(timeline_dir,original,state_file)
    types=pd.read_csv(type_file,dtype={'matchId':str})
    objectives=pd.read_csv(obj_file,dtype={'matchId':str})
    # Read 25 and 30-minute blue snapshot histories for 30m-eligible games.
    both=load_data(original,tower_file,[25,30])
    key=['matchId','minute']
    feature_names=[c for c in both if any(c.startswith(f'{lane}_') for lane in LANES)]
    tracked=[f'{lane}_{item}_diff_cum' for lane in LANES for item in
             ('gold','kills','deaths','cs')]
    tracked+=['team_tower_diff_cum']
    missing=[c for c in tracked if c not in both]
    if missing:
        raise ValueError(f'Missing 25m/30m tracked columns: {missing}')
    b25=both[both.minute==25][['matchId']+tracked].copy()
    b30=both[both.minute==30].copy()
    if b25.matchId.duplicated().any() or b30.matchId.duplicated().any():
        raise ValueError('Duplicate match in 25m or 30m data')
    prev=b25.rename(columns={name:name+'_25m' for name in tracked})
    df=b30.merge(prev,on='matchId',how='inner',validate='one_to_one')
    if len(df)!=len(b30):
        raise ValueError(f'Missing 25m checkpoint for {len(b30)-len(df)} of 30m games')
    trends=[]
    for col in tracked:
        delta='change_5m_'+col
        df[delta]=df[col]-df.pop(col+'_25m')
        trends.append(delta)
    type_cols=[f'team_{x}_diff_cum' for x in TOWER_KINDS]
    obj_cols=[f'team_{x}_diff_cum' for x in OBJECTIVES]
    for source, cols, name in [(types,type_cols,'tower_types'),(objectives,obj_cols,'objectives'),
                               (status,['inhibitor_down_diff_30m'],'inhibitor_status')]:
        if source.duplicated(key).any():
            raise ValueError(f'Duplicates in {name}')
        missing_columns=set(key+cols)-set(source)
        if missing_columns:
            raise ValueError(f'{name} missing columns: {missing_columns}')
        df=df.merge(source[key+cols],on=key,how='inner',validate='one_to_one')
    if len(df)!=len(b30):
        raise ValueError(f'Missing joined 30m games: {len(b30)} -> {len(df)}')
    if not (df[type_cols].sum(axis=1)==df.team_tower_diff_cum).all():
        raise ValueError('Tower types do not match total tower difference')
    splits=read_splits(splits_dir)
    assigned=set().union(*splits.values())
    if not set(df.matchId).issubset(assigned):
        raise ValueError('Unknown match ID not in historical train/val/test')
    train=df[df.matchId.isin(splits['train'])]
    val=df[df.matchId.isin(splits['val'])]
    test=df[df.matchId.isin(splits['test'])]
    if min(len(train),len(val),len(test))==0:
        raise ValueError('Empty split')
    print(f'30m train={len(train):,} val={len(val):,} test={len(test):,} (test untouched)')

    # Baseline = best prior validated model (tower types + dragon).
    baseline=feature_names+type_cols+['minute',obj_cols[0]]
    config={
        'baseline_dragon':baseline,
        'plus_5m_trends':baseline+trends,
        'plus_inhibitor_state':baseline+['inhibitor_down_diff_30m'],
        'plus_both':baseline+trends+['inhibitor_down_diff_30m'],
    }
    rows=[]
    for config_name, features in config.items():
        if len(features)!=len(set(features)):
            raise ValueError(f'Duplicate feature in {config_name}')
        models={'LogisticRegression':make_pipeline(
            SimpleImputer(strategy='median'),StandardScaler(),
            LogisticRegression(max_iter=2000,random_state=args.seed))}
        try:
            from xgboost import XGBClassifier
            models['XGBoost']=XGBClassifier(
                n_estimators=260,max_depth=3,learning_rate=.05,
                subsample=.85,colsample_bytree=.9,reg_lambda=5,
                objective='binary:logistic',eval_metric='logloss',
                random_state=args.seed,n_jobs=2)
        except ImportError:
            print('XGBoost missing; using logistic regression only')
        for name,model in models.items():
            model.fit(train[features],train.blue_win.astype(int))
            prob=model.predict_proba(val[features])[:,1]
            s=performance(val.blue_win.astype(int),prob)
            rows.append({'config':config_name,'model':name,
                         'train_matches':len(train),'val_matches':len(val),
                         'n_features':len(features),**s})
            print(f'VAL {config_name:25s} {name:19s} '
                  f'accuracy={s["accuracy"]:.4f} AUC={s["roc_auc"]:.4f}',flush=True)
    result=pd.DataFrame(rows).sort_values(['roc_auc','accuracy'],ascending=False)
    result.to_csv(out/'trend_inhibitor_ablation_validation.csv',index=False,encoding='utf-8-sig')
    winner=result.iloc[0]
    print(f'\nBEST VAL: {winner["config"]} / {winner["model"]} '
          f'(accuracy={winner["accuracy"]:.4f}, AUC={winner["roc_auc"]:.4f})')
    print('TEST NOT evaluated. Existing models and datasets were not modified.')
    print('Saved:',out)


if __name__=='__main__':
    main()
