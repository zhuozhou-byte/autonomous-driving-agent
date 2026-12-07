"""Validate and summarize the retained best SAC model's 300 Ottawa evaluations."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = Path("ottawa_centretown/experiments")
SCENARIOS = tuple(f"{group}_{traffic}" for group in ("short", "medium", "long") for traffic in ("none", "mixed"))
EVALUATION_FILES = tuple(f"diagnostics/body_{group}.json" for group in ("short", "medium", "long"))
MODEL_FILE = "models/sac_body_control_10k.zip"
MODEL_TIMESTEPS = 10_000
SOURCE_COMMIT = "54c10af3b9707bc0fedcf1d41d074c576365f46e"
SOURCE_URL = f"https://github.com/zhuozhou-byte/autonomous-driving-agent/blob/{SOURCE_COMMIT}/ottawa_sac"
PHYSICS_FILES = {"train_sac_route.py", "train_sac_route_traffic.py", "train_sac_city_traffic.py",
                 "train_sac_dense_traffic.py", "train_sac_signals.py", "merge_geometry.py"}
POLICY_FILE = "train_sac_body_control.py"
MANIFEST_FIELDS = ("adapter_sha256", "runner_sha256", "test_loader_sha256", "source_sha256",
                   "map_sha256", "routes_sha256", "config_sha256", "model_sha256",
                   "model_timesteps", "reused_environment")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indexed(rows):
    result = {}
    for row in rows:
        key = row["scenario"], row["route_id"]
        require(key not in result, f"Duplicate job: {key}")
        result[key] = row
    return result


def benchmark(root):
    common = read(root / EXPERIMENTS / "configs/common.json")
    route_file = root / EXPERIMENTS / common["routes_directory"] / "test_routes.json"
    map_file = root / EXPERIMENTS / common["map_file"]
    data = read(route_file)
    require(digest(map_file) == data["map_sha256"], "Route bank map hash mismatch")
    require(data["sampling_settings"] == common["route_sampling"], "Route sampling settings changed")
    require(data["scenario"] == common["scenario"], "Road-rule scenario changed")
    require(data["seed"] == common["route_sampling"]["formal_seed"], "Route sampling seed changed")
    require(len(data["routes"]) == data["route_count"] == 150, "Expected 150 saved routes")
    require(len({row["route_id"] for row in data["routes"]}) == 150, "Duplicate route IDs in bank")
    expected = {}
    for scenario in SCENARIOS:
        settings = read(root / EXPERIMENTS / "configs" / f"{scenario}.json")
        group, traffic = scenario.split("_")
        require(settings["scenario_name"] == scenario and settings["route_group"] == group
                and settings["traffic"] == traffic, f"Scenario settings differ: {scenario}")
        require(settings["density"] == "moderate" and settings["seed_base"] == 61001,
                f"Traffic or seed settings differ: {scenario}")
        require((root / EXPERIMENTS / settings["routes_file"]).resolve() == route_file.resolve(),
                f"Scenario route bank differs: {scenario}")
        for index, route in enumerate(data["routes"]):
            if route["group"] == group:
                low, high = common["route_sampling"]["length_groups_m"][group]
                require(low <= route["length_m"] < high, f"Invalid route length: {route['route_id']}")
                expected[scenario, route["route_id"]] = dict(seed=settings["seed_base"] + index,
                                                           length_m=route["length_m"])
        require(sum(key[0] == scenario for key in expected) == 50, f"Expected 50 routes: {scenario}")
    configs = {path.name: digest(path) for path in sorted((root / EXPERIMENTS / "configs").glob("*.json"))}
    require(set(configs) == {f"{name}.json" for name in ("common", *SCENARIOS)}, "Unexpected config files")
    return expected, dict(config_sha256=configs, map_sha256=digest(map_file), routes_sha256=digest(route_file))


def validate_documents(documents, expected, hashes):
    require(len(expected) == 300 and bool(documents), "Expected exactly 300 benchmark jobs")
    combined, manifest = {}, None
    for filename, document in documents.items():
        require(document.get("status") == "complete", f"Evaluation is not complete: {filename}")
        require(all(field in document for field in MANIFEST_FIELDS), f"Incomplete run manifest: {filename}")
        current = {field: document[field] for field in MANIFEST_FIELDS}
        require(current["model_timesteps"] == MODEL_TIMESTEPS, "Expected the selected 10000-step checkpoint")
        require(type(current["reused_environment"]) is bool, "Missing environment reuse setting")
        sources = current["source_sha256"]
        require(isinstance(sources, dict) and set(sources) == PHYSICS_FILES | {POLICY_FILE},
                "Unexpected runtime source manifest")
        sha_values = [current[name] for name in MANIFEST_FIELDS if name.endswith("_sha256")
                      and name not in ("source_sha256", "config_sha256")] + list(sources.values())
        require(all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in sha_values),
                "Invalid SHA256 in run manifest")
        for key, value in hashes.items():
            require(current[key] == value, f"Recorded {key} differs: {filename}")
        if manifest is None:
            manifest = current
        require(current == manifest, f"Run manifest differs across partitions: {filename}")
        rows, jobs = indexed(document["rows"]), indexed(document["jobs"])
        require(bool(rows) and list(rows) == list(jobs), f"Declared jobs or execution order differ: {filename}")
        require(set(rows) <= set(expected), f"Unexpected benchmark job: {filename}")
        require(list(rows) == [key for key in expected if key in rows], f"Benchmark execution order differs: {filename}")
        require(not set(rows).intersection(combined), "Evaluation partitions overlap")
        require(document.get("episodes") == len(rows), "Episode count differs")
        require(all(job["driver"] == "sac" for job in jobs.values()), "Wrong declared driver")
        for key, row in rows.items():
            require(row["driver"] == "sac", f"Wrong driver: {key}")
            require(row["seed"] == expected[key]["seed"], f"Seed mismatch: {key}")
            require(abs(row["path_length_m"] - expected[key]["length_m"]) < 1e-6, f"Route length mismatch: {key}")
            require(type(row["steps"]) is int and row["steps"] > 0
                    and math.isfinite(row["simulated_time_s"]) and row["simulated_time_s"] > 0, f"Missing duration: {key}")
            require(all(type(row[name]) is bool for name in ("terminated", "truncated", "arrived", "ego_success")),
                    f"Invalid outcome flags: {key}")
            require(row["terminated"] or row["truncated"], f"Unfinished episode: {key}")
            require(isinstance(row["failures"], list) and isinstance(row["npc_issues"], list), f"Missing failure lists: {key}")
            require(len(set(row["failures"])) == len(row["failures"]), f"Duplicate failure flags: {key}")
            require(not row["truncated"] or "timeout" in row["failures"], f"Unmarked timeout: {key}")
            require(row["ego_success"] == (row["arrived"] and not row["failures"]), f"Inconsistent success flag: {key}")
            require(not row["ego_success"] or row["terminated"] and not row["truncated"], f"Invalid success termination: {key}")
        require(document.get("successes") == sum(row["ego_success"] for row in rows.values()), "Success count differs")
        combined.update(rows)
    require(set(combined) == set(expected), "Evaluation must contain exactly 300 unique expected jobs")
    return combined, manifest


def model_record(root, manifest):
    path = root.parent / MODEL_FILE
    require(digest(path) == manifest["model_sha256"], "Selected model hash differs")
    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    require(data["num_timesteps"] == manifest["model_timesteps"] == MODEL_TIMESTEPS, "Model timestep counter differs")
    return dict(file=MODEL_FILE, sha256=digest(path), residual_timesteps=data["num_timesteps"],
                residual_sac_updates=data["_n_updates"], parent_timesteps=data["body_control_parent_timesteps"],
                parent_sac_updates=data["body_control_parent_updates"])


def statistics(rows):
    successes = sum(row["ego_success"] for row in rows)
    return dict(episodes=len(rows), successes=successes, success_rate=successes / len(rows),
                failure_counts=dict(sorted(Counter(flag for row in rows for flag in row["failures"]).items())),
                npc_issue_episodes=sum(bool(row["npc_issues"]) for row in rows),
                npc_issue_counts=dict(sorted(Counter(flag for row in rows for flag in row["npc_issues"]).items())))


def build_report(root=ROOT):
    expected, hashes = benchmark(root)
    hashes["model_sha256"] = digest(root.parent / MODEL_FILE)
    documents = {name: read(root / name) for name in EVALUATION_FILES}
    rows, manifest = validate_documents(documents, expected, hashes)
    for name in PHYSICS_FILES:
        require(digest(root / name) == manifest["source_sha256"][name], f"Physics source changed: {name}")
    current_files = sorted(PHYSICS_FILES | {POLICY_FILE, "evaluate_sac_ottawa.py",
                           (EXPERIMENTS / "ottawa_env.py").as_posix(), (EXPERIMENTS / "test_env.py").as_posix()})
    source_urls = {name: f"{SOURCE_URL}/{name}" for name in manifest["source_sha256"]}
    source_urls.update(adapter=f"{SOURCE_URL}/{EXPERIMENTS.as_posix()}/ottawa_env.py",
                       loader=f"{SOURCE_URL}/{EXPERIMENTS.as_posix()}/test_env.py",
                       runner=f"{SOURCE_URL}/{EXPERIMENTS.as_posix()}/reference_runtime/success_evaluation/evaluate_sac_ottawa.py")
    ordered = sorted(rows, key=lambda key: (SCENARIOS.index(key[0]), key[1]))
    return dict(schema_version=3, status="complete", model=model_record(root, manifest),
                success_definition="Arrival with no recorded ego failures; background vehicle issues are counted separately.",
                overall=statistics(list(rows.values())),
                scenarios={name: statistics([row for key, row in rows.items() if key[0] == name]) for name in SCENARIOS},
                long_pooled=statistics([row for key, row in rows.items() if key[0].startswith("long_")]),
                provenance=dict(recorded_evaluation_commit=SOURCE_COMMIT, recorded_source_urls=source_urls,
                                recorded_run_manifest=manifest,
                                current_source_sha256={name: digest(root / name) for name in current_files},
                                verification="The retained run records, fixtures and selected model are verified. Six physics sources match exactly; current training/reporting code is recorded separately from the historical run.",
                                inputs_sha256={name: digest(root / name) for name in EVALUATION_FILES},
                                builder_sha256=digest(Path(__file__))),
                routes=[dict(scenario=key[0], route_id=key[1], **expected[key],
                             success=rows[key]["ego_success"], failures=rows[key]["failures"],
                             npc_issues=rows[key]["npc_issues"], steps=rows[key]["steps"],
                             simulated_time_s=rows[key]["simulated_time_s"]) for key in ordered])


def draw_chart(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = [report["scenarios"][name]["successes"] for name in SCENARIOS]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(range(6), [count * 2 for count in counts], color="#268B77", width=.6)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{count}/50 ({count * 2}%)",
                ha="center", fontsize=10)
    ax.set_xticks(range(6), [f"{name.split('_')[0].title()}\n{'No traffic' if name.endswith('none') else 'Mixed traffic'}" for name in SCENARIOS])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Ottawa SAC: selected 10k checkpoint\n{report['overall']['successes']}/300 successful arrivals")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    report = build_report()
    if not args.validate_only:
        destination = ROOT / "results/sac_success_improvement.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        draw_chart(report, destination.with_suffix(".png"))
        destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(status="validated" if args.validate_only else "written", model=report["model"],
                         overall=report["overall"], long_pooled=report["long_pooled"]), indent=2))


if __name__ == "__main__":
    main()
