"""Run pending experiments sequentially and preserve completed results."""

import argparse
import subprocess
import sys

from test_env import SCENARIOS, load_scenario
from ottawa_env import EXPERIMENT_DIR, PROJECT_DIR
from result_store import DRIVERS, evaluation_dir, load_collection, expected_hashes, job_expected, check_completed, evaluation_lock, refresh_summary


def main():
    """Verify saved results, list pending jobs and run them only with --run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--driver", choices=DRIVERS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if (evaluation_dir() / ".writer.lock").exists():
        raise RuntimeError("Another writer is active, or a stale lock requires inspection.")

    pending, existing, total = [], 0, 0
    for name in (args.scenario,) if args.scenario else SCENARIOS:
        common, scenario, _, selected = load_scenario(name)
        for driver in (args.driver,) if args.driver else DRIVERS:
            records = load_collection(name, driver)["episodes"]
            route_ids = {route["route_id"] for route, _ in selected}
            if set(records) - route_ids:
                raise RuntimeError(f"Unexpected routes in {name}/{driver}.")
            hashes = expected_hashes(common, scenario, driver)
            for route, seed in selected:
                total += 1
                expected = job_expected(name, driver, route, seed, scenario, hashes)
                if route["route_id"] in records:
                    check_completed(records[route["route_id"]], expected)
                    existing += 1
                else:
                    pending.append(expected)

    selected_jobs = pending if args.limit is None else pending[:args.limit]
    print(f"Selected experiment jobs: {total}")
    print(f"Completed results preserved: {existing}")
    print(f"Pending jobs: {len(pending)}")
    print(f"Jobs to run this time: {len(selected_jobs)}", flush=True)
    if not args.run:
        print("Plan checks passed. No experiments started. Add --run to execute.")
        return

    completed_now = 0
    for index, expected in enumerate(selected_jobs, 1):
        name, driver, route_id = expected["scenario"], expected["driver"], expected["route_id"]
        current = load_collection(name, driver)["episodes"].get(route_id)
        if current is not None:
            check_completed(current, expected)
            continue
        print(f"\n[{index}/{len(selected_jobs)}] START | {name} | {driver} | {route_id}", flush=True)
        process = subprocess.run([
            sys.executable, "-B", str(EXPERIMENT_DIR / "run_experiments.py"),
            "--scenario", name, "--driver", driver, "--route", route_id
        ], cwd=str(PROJECT_DIR), capture_output=True, text=True, errors="replace")
        if process.returncode != 0:
            print((process.stdout + "\n" + process.stderr)[-8000:], flush=True)
            raise RuntimeError("Episode process failed. Inspect the retained record before continuing.")
        result = load_collection(name, driver)["episodes"].get(route_id)
        if result is None:
            raise RuntimeError("Missing episode result.")
        check_completed(result, expected)
        completed_now += 1
        outcome = "SUCCESS" if result["ego_success"] else "FAILURE"
        print(f"{outcome} | {result['simulated_time_s']:.1f} s | failures={result['failures']} | background={result['background_status']}", flush=True)

    with evaluation_lock():
        refresh_summary()
    print(f"\nBatch finished. Newly completed: {completed_now}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Batch interrupted. Inspect any unfinished record before continuing.")
