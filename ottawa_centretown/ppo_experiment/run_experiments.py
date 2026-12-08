"""Run and save one fixed PPO episode."""
import argparse
import traceback
import ppo_env as env
from experiment_setup import SCENARIOS, select_route, make_plan, load_models, provenance
from result_store import evaluation_lock, load_collection, result_path, save_episode, timestamp


def run_episode(scenario_name, route_id):
    """Run and save one episode while preventing other processes from writing results."""
    with evaluation_lock():
        common, scenario, route, seed, reference = select_route(scenario_name, route_id)
        expected = provenance(common, scenario)
        collection = load_collection(scenario_name, expected)
        if route_id in collection['episodes']:
            raise FileExistsError(f'Result already exists: {scenario_name}/{route_id}')
        record = dict(scenario=scenario_name, driver='ppo', route_id=route_id, seed=seed, status='running', started_at_utc=timestamp())
        save_episode(scenario_name, record, expected, create=True)
        try:
            plan = make_plan(route, reference)
            speed, steering = load_models(common)
            print(f'Scenario: {scenario_name} | Route: {route_id} | Seed: {seed}', flush=True)
            print(f'Result: {result_path(scenario_name)}', flush=True)
            outcome = env.run_one(route, plan, speed, steering, scenario['traffic'], seed, compiled_reference=reference)
            record.update(outcome, status='completed', finished_at_utc=timestamp())
        except BaseException as error:
            record.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'error', finished_at_utc=timestamp(),
                          error=repr(error), traceback=traceback.format_exc())
            save_episode(scenario_name, record, expected)
            raise
        save_episode(scenario_name, record, expected)
        print(f"Completed: success={record['result']['is_success']} | outcome={record['result']['outcome']}", flush=True)
        print(f'Saved: {result_path(scenario_name)}', flush=True)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=SCENARIOS, required=True)
    parser.add_argument('--route', required=True)
    args = parser.parse_args()
    run_episode(args.scenario, args.route)


if __name__ == '__main__':
    main()
