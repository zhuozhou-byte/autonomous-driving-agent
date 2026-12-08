"""
Run all 300 PPO episodes. 
Keep completed results and stop on errors.
"""
import argparse
import subprocess
import sys
from experiment_setup import HERE, SCENARIOS, load_scenario, provenance
from result_store import evaluation_lock, load_collection, refresh_summary


def planned_jobs(names):
    """Check saved identities before skipping completed episodes."""
    pending, completed = [], 0
    for name in names:
        common, scenario, selected, refs = load_scenario(name)
        # Completed collections are read-only and retain their original code provenance.
        data = load_collection(name, provenance(common, scenario), completed_read_only=True)
        allowed = {r['route_id'] for r, _ in selected}
        if not set(data['episodes']).issubset(allowed):
            raise RuntimeError(f'Unexpected stored route in {name}.')
        for route, seed in selected:
            rid = route['route_id']
            record = data['episodes'].get(rid)
            if record is None:
                pending.append((name, rid))
                continue
            if record.get('scenario') != name or record.get('route_id') != rid or record.get('seed') != seed or record.get('driver') != 'ppo':
                raise RuntimeError(f'Saved episode identity mismatch: {name}/{rid}')
            if record.get('status') != 'completed':
                raise RuntimeError(f'Inspect retained incomplete episode before resuming: {name}/{rid}')
            if type(record.get('result', {}).get('is_success')) is not bool:
                raise RuntimeError(f'Invalid outcome: {name}/{rid}')
            if record.get('fixed_edges') != refs[rid]['fixed_edges'] or record.get('fixed_lanes') != refs[rid]['fixed_lanes']:
                raise RuntimeError(f'Saved lane path mismatch: {name}/{rid}')
            completed += 1
    return pending, completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=SCENARIOS, nargs='+')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--refresh-summary', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    names = tuple(dict.fromkeys(args.scenario or SCENARIOS))
    pending, completed = planned_jobs(names)
    jobs = pending if args.limit is None else pending[:args.limit]
    print(f'Selected jobs: {len(names)*50}\nCompleted results preserved: {completed}\nPending jobs: {len(pending)}\nJobs selected: {len(jobs)}', flush=True)
    if args.refresh_summary:
        with evaluation_lock():
            refresh_summary()
        print('Summary refreshed.')
    if not args.run:
        print('Plan checks passed. Add --run to drive. No model inference performed.')
        return
    for index, (name, rid) in enumerate(jobs, 1):
        print(f'\n[{index}/{len(jobs)}] START | {name} | {rid}', flush=True)
        result = subprocess.run([sys.executable, '-B', '-u', str(HERE/'run_experiments.py'), '--scenario', name, '--route', rid], cwd=HERE.parents[1])
        if result.returncode:
            raise RuntimeError('Episode process failed. Inspect the retained record; no result was automatically replaced.')
    with evaluation_lock():
        refresh_summary()
    print(f'Batch finished. Newly completed: {len(jobs)}')


if __name__ == '__main__':
    main()
