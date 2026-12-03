"""Prepare lane-wise gold + TEAM turret-destruction supervised targets.

Keeps original gold+level supervised/model results untouched.
Requires the existing trusted train/val/test match-ID allocation in tci_supervised.
Output: tci_supervised_gold_tower/{lane}_{train,val,test}.csv, target_scaling.json

Usage:
  python prepare_tci_targets_gold_tower.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LANES = ('top', 'jungle', 'middle', 'bottom')
SPLITS = ('train', 'val', 'test')
BASE = ('cs', 'kills', 'deaths', 'assists', 'damage_to_champions', 'total_damage_taken')
JUNGLE = ('dragon_participation', 'herald_participation')
META = ('matchId', 'lane', 'side', 'participantIds', 'minute', 'snapshot_minute', 'win')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', default='datasets_5min_fixed')
    p.add_argument('--tower-file', default='team_tower_data/team_towers_5min.csv')
    p.add_argument('--reference-splits-dir', default='tci_supervised')
    p.add_argument('--output-dir', default='tci_supervised_gold_tower')
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    def locate(x):
        v = Path(x)
        return v if v.is_absolute() else root / v
    source, tower_file, reference, output = map(locate, (
        a.input_dir, a.tower_file, a.reference_splits_dir, a.output_dir))
    output.mkdir(parents=True, exist_ok=True)

    towers = pd.read_csv(tower_file, dtype={'matchId': str})
    key = ['matchId', 'minute']
    required_tower = set(key + ['snapshot_minute','blue_win','team_tower_diff_cum'])
    if not required_tower.issubset(towers):
        raise ValueError(f'Missing tower columns: {sorted(required_tower - set(towers))}')
    if towers.duplicated(key).any():
        raise ValueError('Duplicate team tower match/minute pairs')
    if not np.isfinite(towers['team_tower_diff_cum']).all():
        raise ValueError('Invalid team tower gap values')
    tower_ids = set(towers.matchId)

    # Preserve EXACT match assignment from already validated old TCI experiment.
    partitions = {}
    for part in SPLITS:
        part_sets = []
        for lane in LANES:
            path = reference / f'{lane}_{part}.csv'
            ids = set(pd.read_csv(path, usecols=['matchId'], dtype={'matchId':str})['matchId'])
            part_sets.append(ids)
        if not all(ids == part_sets[0] for ids in part_sets):
            raise ValueError(f'Existing {part} splits differ between lanes')
        partitions[part] = part_sets[0]
    if any(partitions[x] & partitions[y] for x,y in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Overlapping match IDs in reference splits')
    all_ids = set.union(*partitions.values())
    if all_ids != tower_ids:
        raise ValueError(f'Tower match IDs and original splits differ: tower_only={len(tower_ids-all_ids)}, split_only={len(all_ids-tower_ids)}')

    scales = {
        'target_definition': '0.5*(lane_gold_diff_cum/sd_gold_train)+0.5*(side_team_tower_diff_cum/sd_tower_train)',
        'tower_gap_definition': 'Blue destroyed red towers minus red destroyed blue towers, mirrored for red-side samples.',
        'note': 'Gold and tower components scaled using each lane training partition; no target components or direct turret kill/participation fields in X. Team turret gap is shared among lanes on the same side and checkpoint.',
        'source_tower_file': str(tower_file),
        'splits': {k:len(v) for k,v in partitions.items()},
        'lanes': {}
    }
    print('Matched original splits:', {k:len(v) for k,v in partitions.items()}, flush=True)
    # Merge against each lane one at a time to bound memory usage.
    for lane in LANES:
        fields = list(META) + [f'{x}_diff_cum' for x in BASE + (JUNGLE if lane=='jungle' else ())] + ['gold_diff_cum']
        df = pd.read_csv(source / f'{lane}_cumulative_5min.csv', usecols=fields, dtype={'matchId':str})
        if df.duplicated(['matchId','minute','side']).any():
            raise ValueError(f'{lane}: duplicate match/minute/side')
        if set(df.matchId) != all_ids:
            raise ValueError(f'{lane}: match IDs differ from the original split')
        if df[fields].isna().any().any():
            raise ValueError(f'{lane}: missing values in input')
        before = len(df)
        df = df.merge(towers[key + ['snapshot_minute','blue_win','team_tower_diff_cum']],
                      on=key, how='left', validate='many_to_one', suffixes=('','_tower'), indicator=True)
        if len(df) != before or not df['_merge'].eq('both').all():
            raise ValueError(f'{lane}: missing tower rows or invalid merge')
        if (df.snapshot_minute - df.snapshot_minute_tower).abs().gt(.0015).any():
            raise ValueError(f'{lane}: original and tower snapshots do not align')
        blue = df.side.eq('blue')
        if not np.array_equal(df['win'].to_numpy(dtype=int),
                              np.where(blue, df.blue_win, 1-df.blue_win).astype(int)):
            raise ValueError(f'{lane}: win label mismatch with team tower data')
        df['team_tower_diff_cum'] = np.where(blue, df.team_tower_diff_cum, -df.team_tower_diff_cum)
        df = df.drop(columns=['snapshot_minute_tower','blue_win','_merge'])
        # Verify mirrored target components in exactly paired blue/red rows.
        pairs = df.pivot(index=key, columns='side', values=['gold_diff_cum','team_tower_diff_cum'])
        if pairs.isna().any().any() or len(pairs)*2 != len(df):
            raise ValueError(f'{lane}: missing or unmatched blue/red samples')
        for name in ('gold_diff_cum','team_tower_diff_cum'):
            if not np.allclose(pairs[(name,'blue')].to_numpy() + pairs[(name,'red')].to_numpy(), 0):
                raise ValueError(f'{lane}: blue/red {name} gap is not symmetric')
        tr = df[df.matchId.isin(partitions['train'])]
        sd_gold = float(tr.gold_diff_cum.std(ddof=0))
        sd_tower = float(tr.team_tower_diff_cum.std(ddof=0))
        if not np.isfinite(sd_gold) or not np.isfinite(sd_tower) or min(sd_gold,sd_tower) <= 0:
            raise ValueError(f'{lane}: invalid train standard deviations')
        df['y_tci'] = 0.5*(df.gold_diff_cum/sd_gold) + 0.5*(df.team_tower_diff_cum/sd_tower)
        df = df.drop(columns=['gold_diff_cum','team_tower_diff_cum'])
        features = [c for c in df if c.endswith('_diff_cum')]
        if any(any(token in f for token in ('gold','tower','turret','level','xp')) for f in features):
            raise ValueError(f'{lane}: target leakage in features: {features}')
        scales['lanes'][lane] = {'sd_gold_train':sd_gold, 'sd_team_tower_train':sd_tower,
                                 'features':features, 'rows':len(df)}
        for part in SPLITS:
            sub = df[df.matchId.isin(partitions[part])]
            sub.to_csv(output/f'{lane}_{part}.csv', index=False, encoding='utf-8-sig')
            print(f'  {lane:7} {part:5} | matches={sub.matchId.nunique():5,} | rows={len(sub):7,}', flush=True)
        print(f'  {lane.upper()} sd_gold={sd_gold:.4f}, sd_team_tower={sd_tower:.4f}, X features={len(features)}', flush=True)
    (output/'target_scaling.json').write_text(json.dumps(scales, ensure_ascii=False, indent=2),encoding='utf-8')
    print(f'\nSUCCESS: gold+team-tower datasets saved to {output}')
    print('Original gold+level supervised files and models were NOT modified.')

if __name__ == '__main__':
    main()
