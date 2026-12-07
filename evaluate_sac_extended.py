"""Evaluate explicit routes with frozen SAC weights and reproducible traffic profiles."""

import argparse
import copy
import importlib.metadata
import json
import sys
from pathlib import Path

STRESS_SETTINGS = dict(lead_stations=(21.5, 43., 68., 93., 118., 143.), active_limit=16,
                       crossing_count=8, activation_m=120., release_s=(1.4, 2.0))
EXPOSURE_KEYS = ("peak_active", "mean_active_npcs", "time_with_8plus_npcs_s", "spawned", "lead_spawned",
                 "cross_spawned", "cross_passages", "crossing_streams", "opposing_junctions_encountered",
                 "simultaneous_opposing_steps", "exit_queue_spawned", "exit_queue_wait_steps",
                 "spawn_attempts", "spawn_deferred", "npc_junction_yield_steps", "time_with_12plus_npcs_s",
                 "time_with_13plus_npcs_s", "time_with_16plus_npcs_s", "waited_for_exit_queue",
                 "resumed_after_exit_queue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model", type=Path,
                        help="Checkpoint path, relative to --project unless absolute.")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--cases", nargs="+", metavar="CASE_ID")
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text())["fixtures"]
    if args.cases:
        unknown = set(args.cases) - {fixture["case_id"] for fixture in fixtures}
        if unknown:
            parser.error(f"Unknown case IDs: {', '.join(sorted(unknown))}")
    if args.shard is not None:
        fixtures = fixtures[args.shard::2]
    if args.cases:
        fixtures = [fixture for fixture in fixtures if fixture["case_id"] in args.cases]

    source = args.project.resolve()
    sys.path.insert(0, str(source))
    import evaluate_sac_complex as evaluate
    import train_sac_dense_traffic as d

    class ExposureEnv(d.DenseTrafficEnv):
        def reset(self, *args, **kwargs):
            self.exposure_time = {count: 0. for count in (12, 13, 16)}
            result = super().reset(*args, **kwargs)
            assert self.population.settings == d.DENSITY_SETTINGS[self.density]
            return result

        def step(self, action):
            obs, reward, ended, truncated, info = super().step(action)
            count = len(self.population.active)
            for threshold in self.exposure_time:
                self.exposure_time[threshold] += d.route.DRIVE_DT_S * (count >= threshold)
                info[f"time_with_{threshold}plus_npcs_s"] = self.exposure_time[threshold]
            return obs, reward, ended, truncated, info

    d.DenseTrafficEnv = ExposureEnv
    d.torch.set_num_threads(1)
    model_path = args.model or d.MODEL_FILE
    if not model_path.is_absolute():
        model_path = source / model_path
    if not model_path.is_file():
        parser.error(f"Checkpoint not found: {model_path}")
    model = d.SAC.load(model_path, device="cpu")
    hashes = {name: evaluate.digest(source / name) for name in evaluate.RUNTIME_FILES}
    default = copy.deepcopy(d.DENSITY_SETTINGS)
    profiles = {"dense12": ("dense", default["dense"]),
                "stress16": ("dense", STRESS_SETTINGS),
                "moderate9": ("moderate", default["moderate"])}
    unknown_profiles = {fixture.get("profile", "dense12") for fixture in fixtures} - profiles.keys()
    if unknown_profiles:
        parser.error(f"Unknown traffic profiles: {sorted(unknown_profiles)}")
    report = dict(status="running", source_sha256=hashes, model_file=model_path.name,
        model_sha256=evaluate.digest(model_path),
        saved_timesteps=model.num_timesteps, evaluator_sha256=evaluate.digest(evaluate.__file__),
        runner_sha256=evaluate.digest(__file__), fixture_sha256=evaluate.digest(args.fixtures),
        max_steps=30000, versions={name: importlib.metadata.version(name) for name in
            ("stable-baselines3", "gymnasium", "torch", "numpy")}, rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for fixture in fixtures:
        profile = fixture.get("profile", "dense12")
        density, settings = profiles[profile]
        fixture = dict(fixture, density=density)
        d.DENSITY_SETTINGS[density] = copy.deepcopy(settings)
        try:
            map_path = Path(fixture["map"])
            if not map_path.is_absolute():
                map_path = args.fixtures.resolve().parent / map_path
            row = evaluate.run_case(d, model, fixture, map_path, "mixed", "sac", 30000)
        finally:
            d.DENSITY_SETTINGS[density] = copy.deepcopy(default[density])
        info = row.get("terminal_info", {})
        row.update(cohort=fixture["cohort"], profile=fixture.get("profile", "dense12"), density_settings=settings,
                   exposure={name: info.get(name) for name in EXPOSURE_KEYS})
        row["outcome"] = ("arrived_clean" if row["passed"] else "planning_rejected" if row.get("planning_rejected") else
                          "execution_error" if row.get("error") else "budget_exhausted" if row.get("budget_exhausted") else
                          "timeout" if row.get("truncated") else "violation")
        report["rows"].append(row)
        args.output.write_text(json.dumps(evaluate.clean(report), indent=2, allow_nan=False)+"\n")
        print("RESULT", fixture["case_id"], row["outcome"], row.get("final_station_m"),
              [key for key, value in row.get("flags", {}).items() if value],
              "peak", info.get("peak_active"), "crossings", info.get("cross_passages"), flush=True)
    assert hashes == {name: evaluate.digest(source / name) for name in evaluate.RUNTIME_FILES}
    assert report["model_sha256"] == evaluate.digest(model_path)
    report.update(status="complete", episodes=len(report["rows"]), passed=sum(row["passed"] for row in report["rows"]))
    args.output.write_text(json.dumps(evaluate.clean(report), indent=2, allow_nan=False)+"\n")
    print("COMPLETE", report["passed"], report["episodes"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
