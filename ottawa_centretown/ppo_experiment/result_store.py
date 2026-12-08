"""Save PPO results by scenario and update the summary."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
import warnings
from experiment_setup import HERE, SCENARIOS, read_json


def timestamp():
    return datetime.now(timezone.utc).isoformat()

def evaluation_dir():
    common = read_json(HERE/'configs/common.json')
    root = (HERE/common['results_directory']/'evaluation').resolve()
    if not root.is_relative_to(HERE.resolve()):
        raise ValueError('PPO results must stay inside ppo_experiment.')
    return root

def result_path(scenario):
    if scenario not in SCENARIOS:
        raise ValueError('Unknown scenario.')
    return evaluation_dir()/'ppo'/f'{scenario}.json'


@contextmanager
def evaluation_lock():
    """Allow only one process to write results at a time."""
    root = evaluation_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root/'.writer.lock'
    with path.open('x', encoding='utf-8') as file:
        file.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def atomic_write(path, data):
    """Write a temporary file before replacing the result file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix=path.stem+'.', suffix='.tmp', delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, indent=2, allow_nan=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        for attempt in range(8):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(min(.1*2**attempt, 1))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_collection(scenario, expected=None, completed_read_only=False):
    """Load scenario results and check that they belong to the expected experiment."""
    path = result_path(scenario)
    if not path.exists():
        return dict(schema_version=1, driver='ppo', scenario=scenario, expected_count=50, provenance=expected, episodes={})
    data = read_json(path)
    if data.get('schema_version') != 1 or data.get('driver') != 'ppo' or data.get('scenario') != scenario or data.get('expected_count') != 50:
        raise RuntimeError(f'Invalid collection: {path}')
    if expected is not None and data['provenance'] != expected:
        recorded_inputs = {k: v for k, v in data['provenance'].items() if k != 'code_ast_sha256'}
        current_inputs = {k: v for k, v in expected.items() if k != 'code_ast_sha256'}
        # Check reference contents rather than the filename.
        for inputs in (recorded_inputs, current_inputs):
            inputs['common'] = {k: v for k, v in inputs.get('common', {}).items() if k != 'references_file'}
        complete = len(data['episodes']) == 50 and all(r.get('status') == 'completed' for r in data['episodes'].values())
        if not (completed_read_only and complete and recorded_inputs == current_inputs):
            raise RuntimeError(f'Inputs or executable code changed: {path}. Keep this run separate.')
    return data


def statistics(data):
    """Count completed, successful and unfinished episodes."""
    records = list(data['episodes'].values())
    completed = [r for r in records if r['status'] == 'completed']
    successes = sum(r['result']['is_success'] is True for r in completed)
    return dict(expected=50, completed=len(completed), successes=successes, failures=len(completed)-successes,
                pending=50-len(records), incomplete=len(records)-len(completed), success_rate=successes/len(completed) if completed else None,
                success_count_label=f'{successes}/50', integration_review=sum(bool(r.get('integration_issues')) for r in completed),
                background_review=sum(any(r['traffic_metrics'].get(k, 0) for k in ('npc_collision', 'npc_out_of_lane', 'npc_red_violation', 'npc_yellow_violation')) for r in completed))


def refresh_summary():
    """Update the summary from the six scenario result files."""
    rows = [dict(scenario=name, **statistics(load_collection(name))) for name in SCENARIOS]
    atomic_write(evaluation_dir()/'summary.json', dict(driver='ppo', expected_episodes=300,
        definition='Native PPO is_success. Pending and interrupted episodes are not driving failures; success_rate uses completed episodes only.',
        total_completed=sum(r['completed'] for r in rows), total_successes=sum(r['successes'] for r in rows), scenarios=rows))
    return rows


def save_episode(scenario, record, expected, create=False):
    """Save a new episode."""
    data = load_collection(scenario, expected)
    route_id = record['route_id']
    existing = data['episodes'].get(route_id)
    if create:
        if existing is not None:
            raise FileExistsError(f'An episode already exists: {scenario}/{route_id}')
    elif existing is None or existing['status'] != 'running' or existing['started_at_utc'] != record['started_at_utc']:
        raise RuntimeError('Only the owner of a running episode may finish it.')
    data['episodes'][route_id] = record
    data['summary'] = statistics(data)
    atomic_write(result_path(scenario), data)
    try:
        refresh_summary()
    except OSError as error:
        warnings.warn(f'Episode saved, but summary needs refresh: {error}')
