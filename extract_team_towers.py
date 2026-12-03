"""Extract team-level destroyed turret gap at existing 5-minute TCI checkpoints.

Run from lol_project:
    python extract_team_towers.py --data-dir match_data --input-dir datasets_5min_fixed

Uses the TOWER_BUILDING BUILDING_KILL event's teamId (the team that LOST
its turret), not killerId. Thus turret destruction by minions is included
when a valid teamId exists. Does not modify existing supervised data/models.
"""
import argparse
import csv
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import pandas as pd


def objects(path):
    with path.open(encoding='utf-8') as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        return obj
    raise ValueError(f'Unexpected JSON data in {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='match_data')
    parser.add_argument('--input-dir', default='datasets_5min_fixed')
    parser.add_argument('--output-dir', default='team_tower_data')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else root / path

    source, inputs, output = map(resolve, (args.data_dir, args.input_dir, args.output_dir))
    outpath = output / 'team_towers_5min.csv'
    output.mkdir(parents=True, exist_ok=True)

    top = pd.read_csv(
        inputs / 'top_cumulative_5min.csv',
        usecols=['matchId', 'side', 'minute', 'snapshot_minute', 'win'],
        dtype={'matchId': str},
    )
    top = top[top['side'] == 'blue'].copy()
    if top.duplicated(['matchId', 'minute']).any():
        raise ValueError('Duplicate match/time rows in TOP blue data')
    checkpoints = defaultdict(list)
    for match_id, minute, snapshot_minute, blue_win in top[
        ['matchId', 'minute', 'snapshot_minute', 'win']
    ].itertuples(index=False, name=None):
        checkpoints[match_id].append((int(minute), float(snapshot_minute), int(blue_win)))
    for rows in checkpoints.values():
        rows.sort()

    fields = [
        'matchId', 'minute', 'snapshot_minute', 'blue_win',
        'blue_towers_destroyed_cum', 'red_towers_destroyed_cum', 'team_tower_diff_cum',
    ]
    completed = set()
    missing_owner = 0
    eligible_events = 0
    total_rows = 0
    files_read = 0
    with outpath.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for tp in sorted(source.glob('timeline_*.json')):
            files_read += 1
            for timeline in objects(tp):
                mid = timeline.get('metadata', {}).get('matchId')
                if mid not in checkpoints:
                    continue
                if mid in completed:
                    raise ValueError(f'Duplicate matchId across timeline files: {mid}')
                frames = sorted(timeline['info']['frames'], key=lambda a: a.get('timestamp', 0))
                frame_times = [int(fr.get('timestamp', 0)) for fr in frames]
                events = sorted(
                    (ev for fr in frames for ev in fr.get('events', [])
                     if ev.get('type') == 'BUILDING_KILL'
                     and ev.get('buildingType') == 'TOWER_BUILDING'),
                    key=lambda ev: ev.get('timestamp', 0),
                )
                # teamId on a building-kill event is the turret's owner (victim).
                # teamId=200 => blue team destroyed a RED turret, and vice versa.
                blue_destroyed = red_destroyed = 0
                ei = 0
                for minute, source_snapshot, blue_win in checkpoints[mid]:
                    target_ms = minute * 60_000
                    fi = bisect_left(frame_times, target_ms)
                    if fi >= len(frames) or frame_times[fi] - target_ms > 15_000:
                        raise ValueError(f'Checkpoint frame unavailable: {mid}, {minute}m')
                    cutoff = frame_times[fi]
                    # The original extractor writes snapshot_minute rounded to 0.001.
                    if abs(cutoff / 60_000 - source_snapshot) > .001:
                        raise ValueError(f'Snapshot mismatch: {mid}, {minute}m')
                    while ei < len(events) and int(events[ei].get('timestamp', -1)) <= cutoff:
                        ev = events[ei]
                        owner = ev.get('teamId')
                        if owner == 200:
                            blue_destroyed += 1
                            eligible_events += 1
                        elif owner == 100:
                            red_destroyed += 1
                            eligible_events += 1
                        else:
                            missing_owner += 1
                        ei += 1
                    writer.writerow({
                        'matchId': mid,
                        'minute': minute,
                        'snapshot_minute': source_snapshot,
                        'blue_win': blue_win,
                        'blue_towers_destroyed_cum': blue_destroyed,
                        'red_towers_destroyed_cum': red_destroyed,
                        'team_tower_diff_cum': blue_destroyed - red_destroyed,
                    })
                    total_rows += 1
                completed.add(mid)
            if files_read % 100 == 0:
                print(f'Files read: {files_read} | matches: {len(completed):,} | rows: {total_rows:,}', flush=True)

    missing = set(checkpoints) - completed
    print(f'\nSource matches: {len(checkpoints):,} | matched timelines: {len(completed):,}')
    print(f'Output rows: {total_rows:,} | tower events counted: {eligible_events:,}')
    print(f'Tower events with invalid/missing owner teamId: {missing_owner:,}')
    print(f'Unmatched matches: {len(missing):,}')
    print(f'Saved: {outpath}')
    if missing or missing_owner:
        raise RuntimeError('Incomplete data: review missing matches or turret event teamId before using output')

    out = pd.read_csv(outpath, usecols=['minute', 'team_tower_diff_cum'])
    print('\nMinute | matches | zero gap % | mean absolute gap')
    for minute in (5, 10, 15, 20, 25, 30, 35, 40):
        sub = out[out.minute == minute]['team_tower_diff_cum']
        if len(sub):
            print(f'{minute:>4}m  | {len(sub):>7,} | {(sub == 0).mean() * 100:>10.1f}% | {sub.abs().mean():>8.3f}')


if __name__ == '__main__':
    main()
