"""Save experiment outcomes by driver and scenario and update summaries."""

import json
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

from test_env import SCENARIOS, load_scenario, file_hash
from ottawa_env import EXPERIMENT_DIR, PROJECT_DIR, ENVIRONMENT_VERSION, read_json

DRIVERS = ("teacher", "sac")


def evaluation_dir():
    common = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    return EXPERIMENT_DIR / common["results_directory"] / "evaluation"


def result_path(scenario, driver):
    if scenario not in SCENARIOS or driver not in DRIVERS:
        raise ValueError("Unknown scenario or driver.")
    return evaluation_dir() / driver / f"{scenario}.json"


@contextmanager
def evaluation_lock():
    """Allow only one process to write results at a time."""
    root = evaluation_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".writer.lock"
    with path.open("x", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def atomic_write(path, data):
    """Write through a temporary file and retry temporary access errors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    for attempt in range(6):
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 1.0))


def load_collection(scenario, driver):
    """Load scenario results or return an empty collection if none exists."""
    path = result_path(scenario, driver)
    if path.exists():
        data = read_json(path)
        if data.get("schema_version") != 2 or data.get("scenario") != scenario or data.get("driver") != driver:
            raise RuntimeError(f"Invalid scenario result file: {path}")
        return data
    common = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    return dict(schema_version=2, scenario=scenario, driver=driver, expected_count=common["route_sampling"]["routes_per_group"], episodes={})


def statistics(collection):
    """Count completed outcomes, pending jobs and background issues."""
    records = list(collection["episodes"].values())
    completed = [r for r in records if r["status"] == "completed"]
    successes = sum(r["ego_success"] is True for r in completed)
    return dict(expected=collection["expected_count"], completed=len(completed), successes=successes,
                failures=len(completed) - successes, pending=collection["expected_count"] - len(completed),
                unfinished=len(records) - len(completed),
                background_review=sum(r.get("background_status") == "review_required" for r in completed),
                success_rate=successes / len(completed) if completed else None)


def refresh_summary(strict=True):
    """Update summary.json using all saved scenario results."""
    rows = []
    for scenario in SCENARIOS:
        row = {"scenario": scenario}
        for driver in DRIVERS:
            row[driver] = statistics(load_collection(scenario, driver))
        rows.append(row)
    data = {
        "success_rate_definition": "Ego successes / completed episodes; pending runs are not failures. Background issues are reported separately.",
        "scenarios": rows
    }
    try:
        atomic_write(evaluation_dir() / "summary.json", data)
    except OSError as error:
        if strict:
            raise
        warnings.warn(f"Episode data is saved; summary refresh deferred: {error}", RuntimeWarning)
    return rows


def save_result(path, result, create=False):
    """Save one episode while preserving other and completed results."""
    scenario, driver, route_id = result["scenario"], result["driver"], result["route_id"]
    if Path(path).resolve() != result_path(scenario, driver).resolve():
        raise ValueError("Unexpected result destination.")
    collection = load_collection(scenario, driver)
    existing = collection["episodes"].get(route_id)
    if create and existing is not None:
        raise FileExistsError(f"Episode already exists: {scenario}/{driver}/{route_id}")
    if not create:
        if existing is None or existing["status"] != "running":
            raise RuntimeError("Only a running episode may be updated.")
        if existing["started_at_utc"] != result["started_at_utc"]:
            raise RuntimeError("Episode ownership mismatch.")
    collection["episodes"][route_id] = result
    collection["summary"] = statistics(collection)
    atomic_write(path, collection)
    # The scenario file is authoritative. A derived summary must not abort driving.
    if create or result["status"] != "running":
        refresh_summary(strict=False)


def expected_hashes(common, scenario, driver):
    """Record the evaluation's data, configuration and source versions."""
    files = {
        "map": (EXPERIMENT_DIR / common["map_file"]).resolve(),
        "routes": EXPERIMENT_DIR / scenario["routes_file"],
        "common_config": EXPERIMENT_DIR / "configs" / "common.json",
        "scenario_config": EXPERIMENT_DIR / "configs" / f"{scenario['scenario_name']}.json",
        "ottawa_adapter": EXPERIMENT_DIR / "ottawa_env.py",
        "test_loader": EXPERIMENT_DIR / "test_env.py",
        "runner": EXPERIMENT_DIR / "run_experiments.py",
        "result_store": Path(__file__).resolve(),
        "original_route_code": PROJECT_DIR / "train_sac_route.py",
        "original_traffic_code": PROJECT_DIR / "train_sac_route_traffic.py",
        "original_signals_code": PROJECT_DIR / "train_sac_signals.py",
        "original_city_code": PROJECT_DIR / "train_sac_city_traffic.py",
        "original_dense_code": PROJECT_DIR / "train_sac_dense_traffic.py"
    }
    if driver == "sac":
        files["model"] = PROJECT_DIR / "models" / "sac_dense_traffic.zip"
    return {name: file_hash(path) for name, path in files.items()}


def check_provenance(result, expected):
    """Require matching settings and every expected file version."""
    for key, value in expected.items():
        actual = result.get(key)
        if key == "file_sha256":
            if not isinstance(actual, dict):
                raise RuntimeError(f"Missing recorded file hashes for {result.get('route_id')}.")
            for name, digest in value.items():
                if name not in actual:
                    raise RuntimeError(f"Missing recorded file hash for {result.get('route_id')}: {name}")
                if actual[name] != digest:
                    raise RuntimeError(f"File version mismatch for {result.get('route_id')}: {name}")
            continue
        if actual != value:
            raise RuntimeError(f"Result mismatch for {result.get('route_id')}: {key}")


def check_completed(result, expected):
    """Verify provenance and reject unfinished records or cleanup errors."""
    check_provenance(result, expected)
    if result.get("status") != "completed" or type(result.get("ego_success")) is not bool or result.get("cleanup_error"):
        raise RuntimeError(f"Inspect unfinished/errored episode: {result.get('route_id')}")


def recover_summary_error(scenario_name, driver, route_id):
    """Keep the summary-write error record and allow the interrupted episode to rerun."""
    common, scenario, _, selected = load_scenario(scenario_name)
    route, seed = next((r, s) for r, s in selected if r["route_id"] == route_id)
    with evaluation_lock():
        collection = load_collection(scenario_name, driver)
        result = collection["episodes"][route_id]
        error = result.get("error", "")
        if result.get("status") != "error" or not all(s in error for s in ("PermissionError", "summary.tmp", "summary.json")):
            raise RuntimeError("Only an inspected summary-write error can use this recovery.")
        check_provenance(result, job_expected(scenario_name, driver, route, seed, scenario, expected_hashes(common, scenario, driver)))
        collection.setdefault("technical_attempts", []).append({
            "reason": "Summary atomic replacement failed; preserve this incomplete attempt and replay the same route and seed.",
            "episode": result
        })
        del collection["episodes"][route_id]
        collection["summary"] = statistics(collection)
        atomic_write(result_path(scenario_name, driver), collection)
        refresh_summary()
    print(f"Preserved technical interruption; ready to replay: {scenario_name}/{driver}/{route_id}, seed {seed}")


def job_expected(name, driver, route, seed, scenario, hashes):
    """Describe the route, seed, settings and metrics expected for one job."""
    return dict(scenario=name, driver=driver, route_id=route["route_id"], route_group=route["group"], seed=seed,
                traffic=scenario["traffic"], density=scenario["density"], environment_version=ENVIRONMENT_VERSION,
                path_length_m=route["length_m"], planned_signal_links=route["signal_links"],
                planned_lane_changes=route["lane_changes"], file_sha256=hashes)


def migrate_legacy_results():
    """Merge old episode files into scenario files, verify and then remove the originals."""
    root = evaluation_dir().resolve()
    legacy = []
    with evaluation_lock():
        for name in SCENARIOS:
            common, scenario, _, selected = load_scenario(name)
            routes = {route["route_id"]: (route, seed) for route, seed in selected}
            for driver in DRIVERS:
                hashes = expected_hashes(common, scenario, driver)
                collection = load_collection(name, driver)
                for path in (root / name / driver).glob("*.json"):
                    path.resolve().relative_to(root)
                    result = read_json(path)
                    route, seed = routes[result["route_id"]]
                    if path.stem != route["route_id"]:
                        raise RuntimeError(f"Unexpected legacy filename: {path}")
                    check_completed(result, job_expected(name, driver, route, seed, scenario, hashes))
                    old = collection["episodes"].get(route["route_id"])
                    if old is not None and old != result:
                        raise RuntimeError(f"Conflicting record: {path}")
                    collection["episodes"][route["route_id"]] = result
                    collection.setdefault("migrated_source_sha256", {})[str(path.relative_to(root))] = file_hash(path)
                    legacy.append((path, name, driver, route["route_id"], result))
                collection["summary"] = statistics(collection)
                atomic_write(result_path(name, driver), collection)
        refresh_summary()
        for path, name, driver, route_id, result in legacy:
            if load_collection(name, driver)["episodes"][route_id] != result:
                raise RuntimeError(f"Migration verification failed: {path}")
        for path, name, driver, route_id, result in legacy:
            if read_json(path) != result:
                raise RuntimeError(f"Legacy file changed during migration: {path}")
            path.unlink()
        for name in SCENARIOS:
            for driver in DRIVERS:
                path = root / name / driver
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            path = root / name
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    print(f"Migrated and verified {len(legacy)} original records; outcomes and original hashes preserved.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrate", action="store_true")
    args = parser.parse_args()
    if args.migrate:
        migrate_legacy_results()
    else:
        with evaluation_lock():
            rows = refresh_summary()
        for row in rows:
            print(row["scenario"], " | ".join(f"{d}: {row[d]['completed']}/{row[d]['expected']} completed, {row[d]['successes']} successes, {row[d]['failures']} failures" for d in DRIVERS))
