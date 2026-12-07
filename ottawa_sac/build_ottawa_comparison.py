"""Validate completed Ottawa evaluations and build a compact comparison report."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "ottawa_centretown/experiments"
SCENARIOS = tuple(f"{group}_{traffic}" for group in ("short", "medium", "long") for traffic in ("none", "mixed"))
CANDIDATE_FILES = {
    "diagnostics/calibrated_long_none.json": ("long_none",),
    "diagnostics/calibrated_long_mixed.json": ("long_mixed",),
    "diagnostics/calibrated_short.json": ("short_none", "short_mixed"),
    "diagnostics/calibrated_medium.json": ("medium_none", "medium_mixed"),
}
FIXED_FILES = {
    "diagnostics/fixed_long_none.json": ("long_none",),
    "diagnostics/fixed_long_mixed.json": ("long_mixed",),
    "diagnostics/fixed_short.json": ("short_none", "short_mixed"),
    "diagnostics/fixed_medium.json": ("medium_none", "medium_mixed"),
}
BASELINE_FILE = "diagnostics/baseline_long_none_verified.json"
MIXED_PROBE_FILES = ("diagnostics/mixed_fresh_probe.json", "diagnostics/mixed_reuse_probe.json")
CALIBRATION_FILE = "diagnostics/steering_calibration.json"
SERIES = ("teacher", "original_sac", "calibrated_sac", "updated_sac")
CHART_SERIES = ("teacher", "original_sac", "updated_sac")
DISPLAY_NAMES = ("Original teacher", "Original SAC", "Updated SAC")
COLORS = ("#738396", "#D58B45", "#258D74")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job_key(row):
    return row["scenario"], row["route_id"]


def indexed(rows):
    result = {}
    for row in rows:
        key = job_key(row)
        require(key not in result, f"Duplicate job: {key}")
        result[key] = row
    return result


def without_wall_time(value):
    if isinstance(value, dict):
        return {key: without_wall_time(item) for key, item in value.items() if key != "wall_s"}
    if isinstance(value, list):
        return [without_wall_time(item) for item in value]
    return value


def validate_row(row, expected, driver):
    require(row["driver"] == driver, f"Wrong driver for {job_key(row)}")
    require(type(row["ego_success"]) is bool, f"Incomplete outcome: {job_key(row)}")
    require(row["terminated"] or row["truncated"], f"Unfinished episode: {job_key(row)}")
    require(row["seed"] == expected["seed"], f"Seed mismatch: {job_key(row)}")
    require(abs(row["path_length_m"] - expected["length_m"]) < 1e-6, f"Route length mismatch: {job_key(row)}")
    require(row["steps"] > 0 and row["simulated_time_s"] > 0, f"Missing duration: {job_key(row)}")
    require(row["ego_success"] == (bool(row["arrived"]) and not row["failures"]),
            f"Inconsistent success flag: {job_key(row)}")


def load_evaluation_set(files, expected, label):
    documents, combined = {}, {}
    for relative, scenarios in files.items():
        document = read(ROOT / relative)
        require(document["status"] == "complete", f"Evaluation is not complete: {relative}")
        selected = {key for key in expected if key[0] in scenarios}
        rows = indexed(document["rows"])
        jobs = indexed(document["jobs"])
        require(set(rows) == selected, f"Missing or unexpected {label} jobs: {relative}")
        require(set(jobs) == selected, f"Declared jobs differ: {relative}")
        require(list(rows) == list(jobs), f"Execution order differs from declared jobs: {relative}")
        require(all(job["driver"] == "sac" for job in jobs.values()), f"Wrong declared driver: {relative}")
        require(not set(rows).intersection(combined), f"{label} partitions overlap: {relative}")
        for key, row in rows.items():
            validate_row(row, expected[key], "sac")
        combined.update(rows)
        documents[relative] = document
    require(set(combined) == set(expected), f"{label} must contain exactly 300 unique expected jobs")
    return documents, combined


def resolve_runtime_sources(hashes, allow_reference_route=False):
    sources = {}
    for filename, sha in hashes.items():
        choices = [ROOT / filename, EXPERIMENTS / "reference_runtime/success_baseline" / filename]
        if allow_reference_route and filename == "train_sac_route.py":
            choices.append(EXPERIMENTS / "reference_runtime" / filename)
        path = next((item for item in choices if item.is_file() and digest(item) == sha), None)
        require(path is not None, f"Verified runtime source is missing: {filename}")
        sources[filename] = path.relative_to(ROOT).as_posix()
    return sources


def verify_runtime_change(reference, updated):
    old, new = reference["source_sha256"], updated["source_sha256"]
    require(set(old) == set(new), "Updated runtime source set differs")
    changed = sorted(filename for filename in old if old[filename] != new[filename])
    require(changed == ["train_sac_route.py"], "Runtime update must change only train_sac_route.py")
    return changed


def first_failure(row):
    issue = row.get("first_issue")
    if issue:
        state = issue["state"]
        return dict(time_s=round(issue["step"] * row["simulated_time_s"] / row["steps"], 6),
                    position=state["position"], station_m=state["station_m"], failures=issue["failures"])
    for event in row.get("first_issue_events", []):
        if event["ego_failures"]:
            return dict(time_s=event["time_s"], position=event["ego_position"],
                        station_m=row["path_length_m"] - event["remaining_m"], failures=event["ego_failures"])
    return None


def compact(row):
    return dict(success=row["ego_success"], arrived=row["arrived"], steps=row["steps"],
                simulated_time_s=row["simulated_time_s"], failures=row["failures"],
                npc_issues=row["npc_issues"], first_failure=first_failure(row))


def statistics(rows):
    successes = sum(row["ego_success"] for row in rows)
    return dict(episodes=len(rows), successes=successes, success_rate=successes / len(rows),
                failure_episodes=len(rows) - successes,
                failure_counts=dict(sorted(Counter(failure for row in rows for failure in row["failures"]).items())),
                npc_issue_episodes=sum(bool(row["npc_issues"]) for row in rows),
                npc_issue_counts=dict(sorted(Counter(issue for row in rows for issue in row["npc_issues"]).items())))


def paired(reference, candidate):
    counts = Counter((old["ego_success"], new["ego_success"]) for old, new in zip(reference, candidate))
    return dict(wins=counts[False, True], losses=counts[True, False],
                both_successful=counts[True, True], both_failed=counts[False, False])


def summarize(keys, series):
    rows = {name: [series[name][key] for key in keys] for name in SERIES}
    return dict(episodes_per_driver=len(keys), drivers={name: statistics(rows[name]) for name in SERIES},
                calibrated_vs_original=paired(rows["original_sac"], rows["calibrated_sac"]),
                calibrated_vs_teacher=paired(rows["teacher"], rows["calibrated_sac"]),
                updated_vs_original=paired(rows["original_sac"], rows["updated_sac"]),
                updated_vs_calibrated=paired(rows["calibrated_sac"], rows["updated_sac"]),
                updated_vs_teacher=paired(rows["teacher"], rows["updated_sac"]))


def build_report():
    calibration = read(ROOT / CALIBRATION_FILE)
    require(calibration["method"] == "supervised_steering_calibration", "Unexpected calibration method")
    require(calibration["reinforcement_learning_updates"] == 0, "Calibration must report zero RL updates")
    require(calibration["baseline_timesteps"] == calibration["model_timesteps"], "SAC timestep count changed")
    require(calibration["baseline_sac_updates"] == calibration["model_sac_updates"], "SAC update count changed")
    require(calibration["all_nonsteering_policy_tensors_bitwise_unchanged"], "Frozen-weight verification failed")
    require(not calibration["route_or_test_trace_training_data"], "Calibration used route or test traces")
    require(calibration["training_evaluation_overlap"] == 0, "Synthetic calibration grids overlap")
    require(all(name.startswith("actor.mu.steer.") for name in calibration["changed_policy_tensors"]),
            "Calibration changed another control head")

    model_paths = dict(original_sac=ROOT / "models/sac_dense_traffic.zip",
                       calibrated_sac=ROOT / "models/sac_steering_calibrated.zip",
                       updated_sac=ROOT / "models/sac_steering_calibrated.zip")
    model_hashes = {name: digest(path) for name, path in model_paths.items()}
    require(model_hashes["original_sac"] == calibration["baseline_sha256"], "Baseline model hash mismatch")
    require(model_hashes["calibrated_sac"] == calibration["model_sha256"], "Calibrated model hash mismatch")
    require(model_hashes["updated_sac"] == model_hashes["calibrated_sac"], "Runtime update changed model weights")
    require(digest(ROOT / "calibrate_ottawa_steering.py") == calibration["script_sha256"], "Calibration script changed")

    config_paths = {name: EXPERIMENTS / "configs" / f"{name}.json" for name in ("common", *SCENARIOS)}
    config_hashes = {name: digest(path) for name, path in config_paths.items()}
    common = read(config_paths["common"])
    map_path = (EXPERIMENTS / common["map_file"]).resolve()
    routes_path = EXPERIMENTS / "routes/test_routes.json"
    route_data = read(routes_path)
    map_hash, routes_hash = digest(map_path), digest(routes_path)
    require(route_data["map_sha256"] == map_hash, "Route bank map hash mismatch")
    require(len(route_data["routes"]) == 150, "Expected exactly 150 saved routes")
    expected = {}
    for scenario in SCENARIOS:
        config = read(config_paths[scenario])
        group = scenario.split("_")[0]
        keys = []
        for index, route in enumerate(route_data["routes"]):
            if route["group"] == group:
                key = scenario, route["route_id"]
                require(key not in expected, f"Duplicate route in bank: {key}")
                expected[key] = dict(seed=config["seed_base"] + index, length_m=route["length_m"])
                keys.append(key)
        require(len(keys) == 50, f"Expected 50 jobs in {scenario}")
    require(len(expected) == 300, "Expected exactly 300 scenario/route pairs")

    candidate_documents, candidate = load_evaluation_set(CANDIDATE_FILES, expected, "Calibrated SAC")
    fixed_documents, fixed = load_evaluation_set(FIXED_FILES, expected, "Updated SAC")
    for reference, updated in zip(candidate_documents.values(), fixed_documents.values()):
        require([job_key(row) for row in reference["rows"]] == [job_key(row) for row in updated["rows"]],
                "Controlled and updated partitions used different execution orders")

    baseline_document = read(ROOT / BASELINE_FILE)
    require(baseline_document["status"] == "complete", "Fresh baseline verification is not complete")
    verified = indexed(baseline_document["rows"])
    baseline_keys = {key for key in expected if key[0] == "long_none"}
    require(set(verified) == baseline_keys, "Fresh baseline must contain exactly the 50 long/no-traffic cases")
    require(set(indexed(baseline_document["jobs"])) == baseline_keys, "Fresh baseline declared jobs differ")

    mixed_documents = {relative: read(ROOT / relative) for relative in MIXED_PROBE_FILES}
    mixed_rows = []
    for relative, document in mixed_documents.items():
        require(document["status"] == "complete", f"Mixed reuse validation is not complete: {relative}")
        rows = indexed(document["rows"])
        require(len(rows) == 3 and set(rows) <= set(expected), f"Expected three known mixed probe jobs: {relative}")
        require(set(indexed(document["jobs"])) == set(rows), f"Mixed probe declared jobs differ: {relative}")
        for key, row in rows.items():
            require(key[0].endswith("_mixed"), f"Mixed probe contains another traffic mode: {key}")
            validate_row(row, expected[key], "sac")
        mixed_rows.append(rows)
    require(mixed_documents[MIXED_PROBE_FILES[0]]["reused_environment"] is False,
            "Fresh mixed probe must create separate environments")
    require(mixed_documents[MIXED_PROBE_FILES[1]]["reused_environment"] is True,
            "Reuse mixed probe must reuse its environment")
    require(without_wall_time(mixed_rows[0]) == without_wall_time(mixed_rows[1]),
            "Fresh and reused mixed probe rows differ beyond wall_s")

    documents = {**candidate_documents, **fixed_documents, BASELINE_FILE: baseline_document, **mixed_documents}
    reference = next(iter(candidate_documents.values()))
    updated_reference = next(iter(fixed_documents.values()))
    common_fields = ("adapter_sha256", "runner_sha256", "test_loader_sha256")
    changed_sources = verify_runtime_change(reference, updated_reference)
    for relative, document in documents.items():
        require(document["map_sha256"] == map_hash and document["routes_sha256"] == routes_hash,
                f"Map/routes differ: {relative}")
        wanted_model = model_hashes["calibrated_sac" if relative in candidate_documents or relative in fixed_documents
                                   else "original_sac"]
        require(document["model_sha256"] == wanted_model, f"Model hash differs: {relative}")
        require(document["model_timesteps"] == calibration["model_timesteps"], f"Model timesteps differ: {relative}")
        for field in common_fields:
            require(document[field] == reference[field], f"Evaluation runtime differs ({field}): {relative}")
        wanted_runtime = updated_reference if relative in fixed_documents else reference
        require(document["source_sha256"] == wanted_runtime["source_sha256"], f"Core runtime differs: {relative}")
    reference_sources = resolve_runtime_sources(reference["source_sha256"], allow_reference_route=True)
    updated_sources = resolve_runtime_sources(updated_reference["source_sha256"])
    current_runtime_files = {"adapter_sha256": EXPERIMENTS / "ottawa_env.py",
                             "runner_sha256": ROOT / "evaluate_sac_ottawa.py",
                             "test_loader_sha256": EXPERIMENTS / "test_env.py"}
    for field, path in current_runtime_files.items():
        choices = (path, EXPERIMENTS / "reference_runtime/success_baseline" / path.name)
        require(any(item.is_file() and digest(item) == reference[field] for item in choices),
                f"Verified evaluation source is missing: {path.name}")

    series = dict(teacher={}, original_sac={}, calibrated_sac=candidate, updated_sac=fixed)
    historical_hashes = defaultdict(set)
    input_paths = [ROOT / relative for relative in documents] + [ROOT / CALIBRATION_FILE]
    runtime_keys = {"original_route_code": "train_sac_route.py", "original_city_code": "train_sac_city_traffic.py",
                    "original_dense_code": "train_sac_dense_traffic.py"}
    for driver, name in (("teacher", "teacher"), ("sac", "original_sac")):
        for scenario in SCENARIOS:
            path = EXPERIMENTS / "results/evaluation" / driver / f"{scenario}.json"
            document = read(path)
            rows = indexed(document["episodes"].values())
            require(set(rows) == {key for key in expected if key[0] == scenario}, f"Historical job mismatch: {path.name}")
            for key, row in rows.items():
                require(row["status"] == "completed" and not row.get("cleanup_error"), f"Historical result incomplete: {key}")
                validate_row(row, expected[key], driver)
                hashes = row["file_sha256"]
                require(hashes["map"] == map_hash and hashes["routes"] == routes_hash, f"Historical map/routes differ: {key}")
                require(hashes["common_config"] == config_hashes["common"], f"Historical common config differs: {key}")
                require(hashes["scenario_config"] == config_hashes[scenario], f"Historical scenario config differs: {key}")
                if driver == "sac":
                    require(hashes["model"] == model_hashes["original_sac"], f"Historical model differs: {key}")
                for old_name, filename in runtime_keys.items():
                    require(hashes[old_name] == reference["source_sha256"][filename], f"Historical runtime differs: {filename}")
                for field, sha in hashes.items():
                    historical_hashes[field].add(sha)
            series[name].update(rows)
            input_paths.append(path)
        require(len(series[name]) == 300, f"Expected 300 historical {driver} episodes")

    for key, row in [*verified.items(), *mixed_rows[0].items()]:
        validate_row(row, expected[key], "sac")
        old = series["original_sac"][key]
        for field in ("steps", "ego_success", "arrived", "terminated", "truncated"):
            require(row[field] == old[field], f"Fresh baseline mismatch ({field}): {key}")
        require(sorted(row["failures"]) == sorted(old["failures"]), f"Fresh baseline failure mismatch: {key}")
        require(abs(row["simulated_time_s"] - old["simulated_time_s"]) < 1e-6, f"Fresh baseline duration mismatch: {key}")

    keys = sorted(expected, key=lambda key: (SCENARIOS.index(key[0]), key[1]))
    calibration = {key: value for key, value in calibration.items() if key not in ("model_file", "baseline_file")}
    return dict(schema_version=2, status="complete",
                benchmark_use="These routes were inspected for diagnosis and are a reused development benchmark, not an untouched holdout.",
                success_definition="Arrived with no recorded ego failures; background issues are counted separately.",
                paired_definition="For candidate_vs_reference, a win means the reference failed and candidate succeeded; a loss is the reverse.",
                comparison_scope=dict(
                    calibrated_vs_original="Steering calibration against the recorded baseline. Core driving-source hashes match, and 53 baseline cases were reproduced with the current adapter and loader.",
                    updated_vs_original="System comparison: steering calibration and stop-line tracking changes. The signal patch changes both observations and violation checking.",
                    updated_vs_teacher="System comparison: controller and stop-line tracking differ. The signal patch changes both observations and violation checking.",
                    updated_vs_calibrated="Runtime comparison with identical calibrated weights. The signal patch changes both observations and violation checking."),
                scenarios={scenario: summarize([key for key in keys if key[0] == scenario], series) for scenario in SCENARIOS},
                long_pooled=summarize([key for key in keys if key[0].startswith("long_")], series),
                overall=summarize(keys, series),
                baseline_verification=dict(episodes=50, outcomes_and_steps_exactly_match_original=True),
                mixed_environment_reuse_verification=dict(episodes=3, rows_equal_except_wall_s=True,
                                                          outcomes_and_steps_exactly_match_original=True,
                                                          inputs=list(MIXED_PROBE_FILES)),
                calibration=calibration,
                runtime_update=dict(method="stop_line_tracking_fix", changed_sources=changed_sources,
                                    calibrated_model_weights_unchanged=True, reinforcement_learning_updates=0,
                                    explanation="Updated SAC uses the calibrated SAC weights with corrected stop-line tracking. No further model fitting or RL updates."),
                provenance=dict(map_file=map_path.relative_to(ROOT).as_posix(), map_sha256=map_hash,
                                routes_file=routes_path.relative_to(ROOT).as_posix(), routes_sha256=routes_hash,
                                configs=dict(verification="verified_at_aggregation_against_historical",
                                             fresh_runner_captured_hashes_at_start=False,
                                             files={name: dict(file=path.relative_to(ROOT).as_posix(), sha256=config_hashes[name])
                                                    for name, path in config_paths.items()}),
                                models={name: dict(file=path.relative_to(ROOT).as_posix(), sha256=model_hashes[name])
                                        for name, path in model_paths.items()},
                                fresh_runtime=dict(files={field: path.relative_to(ROOT).as_posix()
                                                          for field, path in current_runtime_files.items()},
                                                   source_files=reference_sources, source_sha256=reference["source_sha256"],
                                                   **{field: reference[field] for field in common_fields}),
                                updated_runtime=dict(files={field: path.relative_to(ROOT).as_posix()
                                                            for field, path in current_runtime_files.items()},
                                                     source_files=updated_sources, source_sha256=updated_reference["source_sha256"],
                                                     **{field: updated_reference[field] for field in common_fields}),
                                historical_recorded_hashes={key: sorted(values) for key, values in sorted(historical_hashes.items())},
                                inputs={path.relative_to(ROOT).as_posix(): digest(path) for path in input_paths},
                                builder_sha256=digest(Path(__file__))),
                routes=[dict(scenario=key[0], route_id=key[1], **expected[key],
                             **{name: compact(series[name][key]) for name in SERIES}) for key in keys])


def draw_chart(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(14, 6.5))
    x = np.arange(len(SCENARIOS))
    for offset, (name, label, color) in enumerate(zip(CHART_SERIES, DISPLAY_NAMES, COLORS)):
        counts = [report["scenarios"][scenario]["drivers"][name]["successes"] for scenario in SCENARIOS]
        bars = ax.bar(x + (offset - 1) * 0.25, np.asarray(counts) * 2, width=0.23, label=label, color=color)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{count}/50\n{count * 2:.0f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{scenario.split('_')[0].title()}\n{'No traffic' if scenario.endswith('none') else 'Mixed traffic'}"
                     for scenario in SCENARIOS])
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20), [f"{value}%" for value in range(0, 101, 20)])
    ax.set_ylabel("Successful arrivals")
    ax.set_title("Ottawa Centretown: route completion\nUpdated SAC: steering calibration + stop-line tracking", fontsize=15, pad=34)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.075), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    fig.text(0.5, 0.015, "50 episodes per bar. Supervised calibration; zero additional RL updates. Benchmark used for diagnosis.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Validate all completed inputs without writing outputs.")
    args = parser.parse_args()
    report = build_report()
    if not args.validate_only:
        output = ROOT / "results"
        output.mkdir(parents=True, exist_ok=True)
        draw_chart(report, output / "sac_ottawa_comparison.png")
        (output / "sac_ottawa_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="validated" if args.validate_only else "written", overall=report["overall"]), indent=2))


if __name__ == "__main__":
    main()
