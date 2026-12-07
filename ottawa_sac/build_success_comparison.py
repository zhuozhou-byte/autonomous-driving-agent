"""Validate 300 paired Ottawa episodes and compare a candidate with the 235/300 baseline."""

import argparse
import ast
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from build_ottawa_comparison import compact, digest, indexed, job_key, read, require, statistics, validate_row

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = Path("ottawa_centretown/experiments")
BASELINE_ARCHIVE = EXPERIMENTS / "reference_runtime/success_baseline"
EVALUATION_ARCHIVE = EXPERIMENTS / "reference_runtime/success_evaluation/evaluate_sac_ottawa.py"
SCENARIOS = tuple(f"{group}_{traffic}" for group in ("short", "medium", "long") for traffic in ("none", "mixed"))
BASELINE_FILES = tuple(f"diagnostics/fixed_{part}.json" for part in ("short", "medium", "long_none", "long_mixed"))
CANDIDATE_FILES = tuple(f"diagnostics/body_{part}.json" for part in ("short", "medium", "long"))
RUNTIME_BASELINE_FILES = tuple(f"diagnostics/traffic_{part}.json" for part in ("short", "medium", "long"))
CORE_FILES = {"train_sac_route.py", "train_sac_route_traffic.py", "train_sac_city_traffic.py",
              "train_sac_dense_traffic.py", "train_sac_signals.py"}
SHARED_RUNTIME_FILES = CORE_FILES | {"merge_geometry.py"}
MODEL_RUNTIME_FILES = {"train_sac_body_control.py"}
MANIFEST_FIELDS = ("adapter_sha256", "runner_sha256", "test_loader_sha256", "source_sha256",
                   "map_sha256", "routes_sha256", "model_sha256", "model_timesteps", "reused_environment")
EVALUATION_FILES = {"adapter_sha256": EXPERIMENTS / "ottawa_env.py",
                    "test_loader_sha256": EXPERIMENTS / "test_env.py", "runner_sha256": Path("evaluate_sac_ottawa.py")}


def sha_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def benchmark(root):
    configs = {path.name: digest(path) for path in sorted((root / EXPERIMENTS / "configs").glob("*.json"))}
    common = read(root / EXPERIMENTS / "configs/common.json")
    routes_file = root / EXPERIMENTS / common["routes_directory"] / "test_routes.json"
    map_file = (root / EXPERIMENTS / common["map_file"]).resolve()
    data = read(routes_file)
    require(digest(map_file) == data["map_sha256"], "Route bank map hash mismatch")
    require(data["sampling_settings"] == common["route_sampling"], "Route sampling settings changed")
    require(data["scenario"] == common["scenario"], "Road-rule scenario changed")
    require(data["seed"] == common["route_sampling"]["formal_seed"], "Route sampling seed changed")
    require(len(data["routes"]) == data["route_count"] == 150, "Expected 150 saved routes")
    require(len({row["route_id"] for row in data["routes"]}) == 150, "Duplicate route IDs in bank")
    expected = {}
    for scenario in SCENARIOS:
        config = read(root / EXPERIMENTS / "configs" / f"{scenario}.json")
        group, traffic = scenario.split("_")
        require(config["scenario_name"] == scenario and config["route_group"] == group
                and config["traffic"] == traffic, f"Scenario settings differ: {scenario}")
        require(config["density"] == "moderate" and config["seed_base"] == 61001,
                f"Benchmark traffic or seed settings differ: {scenario}")
        require((root / EXPERIMENTS / config["routes_file"]).resolve() == routes_file.resolve(),
                f"Scenario route bank differs: {scenario}")
        for index, route in enumerate(data["routes"]):
            if route["group"] == group:
                lower, upper = common["route_sampling"]["length_groups_m"][group]
                require(lower <= route["length_m"] < upper, f"Invalid route length: {route['route_id']}")
                expected[scenario, route["route_id"]] = dict(seed=config["seed_base"] + index, length_m=route["length_m"])
        require(sum(key[0] == scenario for key in expected) == 50, f"Expected 50 routes: {scenario}")
    return expected, dict(config_sha256=configs, map_sha256=digest(map_file), routes_sha256=digest(routes_file))


def validate_documents(documents, expected, benchmark_hashes, *, captured_configs):
    require(len(expected) == 300, "Expected exactly 300 benchmark jobs")
    require(bool(documents), "No evaluation documents supplied")
    combined, manifest = {}, None
    for filename, document in documents.items():
        require(document.get("status") == "complete", f"Evaluation is not complete: {filename}")
        require(all(field in document for field in MANIFEST_FIELDS), f"Incomplete run manifest: {filename}")
        current = {field: document[field] for field in MANIFEST_FIELDS}
        require(type(current["model_timesteps"]) is int and current["model_timesteps"] >= 0,
                f"Invalid model timestep counter: {filename}")
        require(type(current["reused_environment"]) is bool, f"Missing environment reuse setting: {filename}")
        require(isinstance(current["source_sha256"], dict) and CORE_FILES <= current["source_sha256"].keys(),
                f"Missing core runtime hashes: {filename}")
        require(all(Path(name).name == name and name.endswith(".py") and sha_valid(sha)
                    for name, sha in current["source_sha256"].items()), f"Invalid source manifest: {filename}")
        require(all(sha_valid(current[key]) for key in MANIFEST_FIELDS if key.endswith("_sha256")
                    and key != "source_sha256"), f"Invalid hash in run manifest: {filename}")
        for key in ("map_sha256", "routes_sha256"):
            require(current[key] == benchmark_hashes[key], f"Benchmark {key} differs: {filename}")
        if captured_configs:
            require(document.get("config_sha256") == benchmark_hashes["config_sha256"],
                    f"Captured config hashes differ or are absent: {filename}")
            current["config_sha256"] = document["config_sha256"]
        elif "config_sha256" in document:
            require(document["config_sha256"] == benchmark_hashes["config_sha256"], f"Config hashes differ: {filename}")
        if manifest is None:
            manifest = current
        require(current == manifest, f"Run manifest differs across evaluation partitions: {filename}")
        rows, jobs = indexed(document["rows"]), indexed(document["jobs"])
        require(bool(rows), f"Empty evaluation partition: {filename}")
        require(list(rows) == list(jobs), f"Declared jobs or execution order differ: {filename}")
        require(set(rows) <= set(expected), f"Unexpected benchmark job: {filename}")
        require(not set(rows).intersection(combined), f"Evaluation partitions overlap: {filename}")
        require(document.get("episodes") == len(rows), f"Episode count differs: {filename}")
        require(all(job["driver"] == "sac" for job in jobs.values()), f"Wrong declared driver: {filename}")
        for key, row in rows.items():
            validate_row(row, expected[key], "sac")
            require(type(row["terminated"]) is bool and type(row["truncated"]) is bool,
                    f"Invalid termination flags: {key}")
            require(isinstance(row["failures"], list) and isinstance(row["npc_issues"], list),
                    f"Incomplete failure records: {key}")
            require(len(set(row["failures"])) == len(row["failures"]), f"Duplicate failure flags: {key}")
            require(not row["truncated"] or "timeout" in row["failures"], f"Unmarked timeout: {key}")
            require(not row["ego_success"] or row["terminated"] and not row["truncated"],
                    f"Invalid successful termination: {key}")
        require(document.get("successes") == sum(row["ego_success"] for row in rows.values()),
                f"Success count differs: {filename}")
        combined.update(rows)
    require(set(combined) == set(expected), "Evaluation must contain exactly 300 unique expected jobs")
    return combined, manifest


def runner_default_only_match(current, archived):
    """Ignore only the value of parser.add_argument('--model', default=...)."""
    normalized = []
    for path in (current, archived):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (OSError, SyntaxError, UnicodeError):
            return False
        defaults = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "parser"
                    and node.func.attr == "add_argument" and node.args
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--model"):
                defaults.extend(keyword for keyword in node.keywords if keyword.arg == "default")
        if len(defaults) != 1:
            return False
        defaults[0].value = ast.Constant(value="__MODEL_DEFAULT_ONLY__")
        normalized.append(ast.dump(tree, include_attributes=False))
    return normalized[0] == normalized[1]


def resolve_runtime(root, manifest, *, baseline):
    wanted = dict(manifest["source_sha256"])
    wanted.update({path.as_posix(): manifest[field] for field, path in EVALUATION_FILES.items()})
    result = {}
    for relative, sha in wanted.items():
        choices = [root / relative]
        if baseline:
            choices.append(root / BASELINE_ARCHIVE / Path(relative).name)
        match = next((path for path in choices if path.is_file() and digest(path) == sha), None)
        archived_runner = False
        if match is None and not baseline and relative == "evaluate_sac_ottawa.py":
            archive = root / EVALUATION_ARCHIVE
            if (archive.is_file() and digest(archive) == sha
                    and runner_default_only_match(root / relative, archive)):
                match, archived_runner = archive, True
        require(match is not None, f"No verified {'baseline' if baseline else 'candidate'} source: {relative}")
        result[relative] = dict(file=match.relative_to(root).as_posix(), sha256=sha)
        if archived_runner:
            result[relative].update(current_file=relative, current_sha256=digest(root / relative),
                                    equivalence="AST identical after removing only the --model default expression.")
    return result


def validate_runtime_pair(baseline, candidate):
    old, new = baseline["source_sha256"], candidate["source_sha256"]
    require(set(old) == SHARED_RUNTIME_FILES, "Runtime baseline must contain the six shared runtime sources")
    require(SHARED_RUNTIME_FILES <= new.keys() <= SHARED_RUNTIME_FILES | MODEL_RUNTIME_FILES,
            "Candidate may add only train_sac_body_control.py to the six shared runtime sources")
    require(all(old[name] == new[name] for name in SHARED_RUNTIME_FILES),
            "Shared runtime hashes differ between traffic baseline and candidate")
    for field in (*EVALUATION_FILES, "config_sha256", "map_sha256", "routes_sha256", "reused_environment"):
        require(field in baseline and field in candidate and baseline[field] == candidate[field],
                f"Same-runtime comparison {field} differs")
    return dict(shared_source_sha256={name: old[name] for name in sorted(SHARED_RUNTIME_FILES)},
                candidate_only_sources=sorted(new.keys() - old.keys()),
                verification="Six shared sources, adapter, runner, loader, configs, map, routes and reuse mode match exactly.")


def model_record(root, manifest):
    path = next((path for path in sorted((root / "models").glob("*.zip"))
                 if digest(path) == manifest["model_sha256"]), None)
    require(path is not None, "Evaluated model archive is missing or changed")
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("data"))
    require(metadata["num_timesteps"] == manifest["model_timesteps"], "Model archive timestep counter differs")
    record = dict(file=path.relative_to(root).as_posix(), sha256=manifest["model_sha256"],
                  saved_timesteps=metadata["num_timesteps"], saved_sac_updates=metadata.get("_n_updates"))
    if "body_control_parent_timesteps" in metadata:
        record.update(parent_timesteps=metadata["body_control_parent_timesteps"],
                      parent_sac_updates=metadata["body_control_parent_updates"],
                      counter_scope="Saved counters cover residual SAC training; parent training is recorded separately.",
                      training=metadata.get("body_control_training"))
    return record


def compare_weights(root, baseline, candidate):
    if baseline["sha256"] == candidate["sha256"]:
        return dict(weights_unchanged=True, method="identical_model_archive", changed_policy_tensors=[])
    with ZipFile(root / baseline["file"]) as archive:
        old_bytes = archive.read("policy.pth")
    with ZipFile(root / candidate["file"]) as archive:
        new_bytes = archive.read("policy.pth")
    if old_bytes == new_bytes:
        return dict(weights_unchanged=True, method="identical_policy_payload", changed_policy_tensors=[])
    import torch
    old = torch.load(BytesIO(old_bytes), map_location="cpu", weights_only=True)
    new = torch.load(BytesIO(new_bytes), map_location="cpu", weights_only=True)
    changed = []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        equal = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype
                 and a.shape == b.shape and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                                       b.contiguous().reshape(-1).view(torch.uint8)))
        if not equal:
            changed.append(key)
    return dict(weights_unchanged=not changed, method="bitwise_policy_tensor_comparison", changed_policy_tensors=changed)


def summarize(keys, baseline, candidate):
    gain = [key for key in keys if not baseline[key]["ego_success"] and candidate[key]["ego_success"]]
    loss = [key for key in keys if baseline[key]["ego_success"] and not candidate[key]["ego_success"]]
    return dict(episodes=len(keys), baseline=statistics([baseline[key] for key in keys]),
                candidate=statistics([candidate[key] for key in keys]),
                paired=dict(gains=len(gain), regressions=len(loss), net_gain=len(gain) - len(loss),
                            both_successful=sum(baseline[k]["ego_success"] and candidate[k]["ego_success"] for k in keys),
                            both_failed=sum(not baseline[k]["ego_success"] and not candidate[k]["ego_success"] for k in keys)),
                gained_routes=[dict(scenario=k[0], route_id=k[1]) for k in gain],
                regressed_routes=[dict(scenario=k[0], route_id=k[1]) for k in loss])


def inherited_context(root, baseline, expected, hashes):
    path = root / "results/sac_ottawa_comparison.json"
    document = read(path)
    require(document["status"] == "complete", "Historical comparison is incomplete")
    require(document["provenance"]["map_sha256"] == hashes["map_sha256"]
            and document["provenance"]["routes_sha256"] == hashes["routes_sha256"], "Historical benchmark differs")
    for name, sha in hashes["config_sha256"].items():
        require(document["provenance"]["configs"]["files"][Path(name).stem]["sha256"] == sha,
                f"Historical aggregation config differs: {name}")
    previous = indexed(document["routes"])
    require(set(previous) == set(expected), "Historical comparison coverage differs")
    for key, row in baseline.items():
        require(previous[key]["updated_sac"] == compact(row), f"Historical baseline outcome differs: {key}")
        require(previous[key]["seed"] == expected[key]["seed"]
                and abs(previous[key]["length_m"] - expected[key]["length_m"]) < 1e-6,
                f"Historical baseline seed or length differs: {key}")
    return dict(file=path.relative_to(root).as_posix(), sha256=digest(path),
                verification="Historical summary inherited; teacher and original SAC were not rerun for this comparison.",
                original_teacher=document["overall"]["drivers"]["teacher"],
                original_sac=document["overall"]["drivers"]["original_sac"],
                prior_calibration=document["calibration"], prior_comparison_scope=document["comparison_scope"],
                baseline_config_provenance="Baseline runner did not capture config hashes. Current configs match the prior aggregation metadata.")


def comparison_cells(keys, baseline, candidate):
    return dict(overall=summarize(keys, baseline, candidate),
                scenarios={scenario: summarize([key for key in keys if key[0] == scenario], baseline, candidate)
                           for scenario in SCENARIOS},
                long_pooled=summarize([key for key in keys if key[0].startswith("long_")], baseline, candidate))


def build_report(root, candidate_files, label, runtime_baseline_files=None):
    expected, hashes = benchmark(root)
    files = dict(baseline=BASELINE_FILES, candidate=tuple(str(path) for path in candidate_files))
    if runtime_baseline_files is not None:
        files["runtime_baseline"] = tuple(str(path) for path in runtime_baseline_files)
    for name, paths in files.items():
        require(len(set(paths)) == len(paths), f"Repeated {name} input file")
    rows, manifests, sources, models, inputs = {}, {}, {}, {}, {}
    for name, paths in files.items():
        documents = {relative: read(root / relative) for relative in paths}
        rows[name], manifests[name] = validate_documents(documents, expected, hashes, captured_configs=name != "baseline")
        sources[name] = resolve_runtime(root, manifests[name], baseline=name == "baseline")
        models[name] = model_record(root, manifests[name])
        inputs[name] = {relative: digest(root / relative) for relative in paths}
    require(sum(row["ego_success"] for row in rows["baseline"].values()) == 235, "Expected the 235/300 baseline")
    context = inherited_context(root, rows["baseline"], expected, hashes)
    weights = compare_weights(root, models["baseline"], models["candidate"])
    old, new = manifests["baseline"]["source_sha256"], manifests["candidate"]["source_sha256"]
    runtime = dict(changed_sources=sorted(key for key in old.keys() & new.keys() if old[key] != new[key]),
                   added_sources=sorted(new.keys() - old.keys()), removed_sources=sorted(old.keys() - new.keys()),
                   changed_evaluation_sources=[key for key in EVALUATION_FILES
                                               if manifests["baseline"][key] != manifests["candidate"][key]])
    keys = sorted(expected, key=lambda key: (SCENARIOS.index(key[0]), key[1]))
    report = dict(schema_version=1, status="complete", candidate_label=label,
                benchmark_use="Reused development benchmark: these routes have been inspected and used for diagnosis.",
                success_definition="Arrival with no recorded ego failures. Background vehicle issues are counted separately.",
                comparison_scope="Paired system comparison against the archived 235/300 baseline. Runtime and policy changes are reported separately.",
                model_change=dict(**weights, archive_changed=models["baseline"]["sha256"] != models["candidate"]["sha256"],
                                  explanation="Identical policy weights; gains come from runtime changes." if weights["weights_unchanged"]
                                  else "Policy tensors changed; this comparison includes the model and any listed runtime changes."),
                runtime_change=runtime, **comparison_cells(keys, rows["baseline"], rows["candidate"]),
                historical_context=context,
                provenance=dict(**hashes, models=models, source_files=sources,
                                embedded_run_manifests=manifests,
                                manifest_validation="All partitions agree on model, runtime, benchmark, reuse mode and captured candidate configs; rows exactly match declared jobs in order.",
                                baseline_captured_configs=False, candidate_captured_configs=True,
                                inputs=inputs, builder_sha256=digest(Path(__file__))),
                routes=[dict(scenario=key[0], route_id=key[1], **expected[key],
                             baseline=compact(rows["baseline"][key]), candidate=compact(rows["candidate"][key])) for key in keys])
    if "runtime_baseline" in rows:
        verified = validate_runtime_pair(manifests["runtime_baseline"], manifests["candidate"])
        traffic_weights = compare_weights(root, models["baseline"], models["runtime_baseline"])
        require(traffic_weights["weights_unchanged"], "Traffic baseline policy differs from historical baseline")
        model_weights = compare_weights(root, models["runtime_baseline"], models["candidate"])
        report.update(schema_version=2, runtime_baseline_label="Same SAC model + traffic fixes",
                      comparison_scope="Paired historical-to-candidate system comparison, decomposed into traffic-runtime and same-runtime policy changes.",
                      contributions=dict(
                          traffic_fixes=dict(model_change=traffic_weights,
                                             **comparison_cells(keys, rows["baseline"], rows["runtime_baseline"])),
                          trained_model=dict(model_change=model_weights, runtime_verification=verified,
                                             **comparison_cells(keys, rows["runtime_baseline"], rows["candidate"]))))
        report["overall"]["runtime_baseline"] = statistics(list(rows["runtime_baseline"].values()))
        for scenario, cell in report["scenarios"].items():
            cell["runtime_baseline"] = statistics([row for key, row in rows["runtime_baseline"].items() if key[0] == scenario])
        report["long_pooled"]["runtime_baseline"] = statistics(
            [row for key, row in rows["runtime_baseline"].items() if key[0].startswith("long_")])
        for row in report["routes"]:
            row["runtime_baseline"] = compact(rows["runtime_baseline"][job_key(row)])
        report["provenance"]["runtime_baseline_captured_configs"] = True
    return report


def draw_chart(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    x = np.arange(len(SCENARIOS))
    series = [("baseline", "Historical SAC system", "#71849B"),
              ("candidate", report["candidate_label"], "#268B77")]
    if "runtime_baseline_label" in report:
        series.insert(1, ("runtime_baseline", report["runtime_baseline_label"], "#D58B45"))
    spacing = .78 / len(series)
    for offset, (name, label, color) in enumerate(series):
        counts = [report["scenarios"][s][name]["successes"] for s in SCENARIOS]
        bars = ax.bar(x + (offset - (len(series) - 1) / 2) * spacing, np.array(counts) * 2,
                      width=spacing * .91, label=label, color=color)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.3,
                    f"{count}/50\n{count * 2}%", ha="center", va="bottom", fontsize=9 if len(series) == 3 else 10)
    overall = report["overall"]
    totals = " -> ".join(f"{overall[name]['successes']}/300" for name, _, _ in series)
    ax.set_title(f"Ottawa Centretown: successful arrivals\n{totals}", fontsize=16, pad=30)
    ax.set_xticks(x, [f"{s.split('_')[0].title()}\n{'No traffic' if s.endswith('none') else 'Mixed traffic'}" for s in SCENARIOS])
    ax.set_ylim(0, 113)
    ax.set_yticks(range(0, 101, 20), [f"{p}%" for p in range(0, 101, 20)])
    ax.set_ylabel("Success rate")
    ax.legend(ncol=len(series), loc="upper center", bbox_to_anchor=(.5, 1.075), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    paired = overall["paired"]
    weights = "Policy weights unchanged" if report["model_change"]["weights_unchanged"] else "New policy tensors verified"
    footer = f"Paired gains: {paired['gains']}; regressions: {paired['regressions']}. {weights}. Reused development benchmark."
    if "contributions" in report:
        traffic = report["contributions"]["traffic_fixes"]["overall"]["paired"]
        learned = report["contributions"]["trained_model"]["overall"]["paired"]
        footer = (f"Traffic fixes: {traffic['net_gain']:+d} arrivals. New model on the same runtime: "
                  f"{learned['gains']} gains, {learned['regressions']} regressions, net {learned['net_gain']:+d}. "
                  "Reused development benchmark.")
    fig.text(.5, .015, footer,
             ha="center", fontsize=10, color="#444444")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs="+", type=Path, default=[Path(path) for path in CANDIDATE_FILES])
    parser.add_argument("--runtime-baseline", nargs="+", type=Path,
                        default=None if RUNTIME_BASELINE_FILES is None else [Path(path) for path in RUNTIME_BASELINE_FILES],
                        help="Completed same-runtime baseline partitions, such as diagnostics/traffic_short.json etc.")
    parser.add_argument("--label", default="Trained SAC (10k checkpoint)")
    parser.add_argument("--output-json", type=Path, default=Path("results/sac_success_improvement.json"))
    parser.add_argument("--output-png", type=Path, default=Path("results/sac_success_improvement.png"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    require(bool(args.label.strip()), "Candidate label must not be empty")
    report = build_report(ROOT, args.candidate, args.label, runtime_baseline_files=args.runtime_baseline)
    if not args.validate_only:
        json_path, png_path = ROOT / args.output_json, ROOT / args.output_png
        json_path.parent.mkdir(parents=True, exist_ok=True)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        draw_chart(report, png_path)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    summary = dict(status="validated" if args.validate_only else "written", model_change=report["model_change"],
                   overall=report["overall"])
    if "contributions" in report:
        summary["contributions"] = {name: comparison["overall"] for name, comparison in report["contributions"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
