"""Replay fixed Ottawa routes with isolated results and failure traces."""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "ottawa_centretown/experiments"
TRACE_STEPS = 80
PROGRESS_INTERVAL = 1000
FAILURE_KEYS = ("collision", "out_of_lane", "wrong_way", "red_violation", "yellow_violation",
                "goal_overshoot", "yield_violation", "following_violation", "headway_violation")
NPC_KEYS = ("npc_collision", "npc_red_violation", "npc_yellow_violation", "npc_out_of_lane")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def snapshot(env, observation, action):
    d = env_module.dense
    corners = [env.project(point, env.station) for point in d.route.junction.vehicle_corners(env.vehicle)]
    return dict(station_m=env.station, position=env.vehicle.position[:2], heading=env.vehicle.heading_theta,
                speed_mps=env.vehicle.speed, target_speed_mps=env.target_speed, lateral_m=env.lateral,
                heading_error=env.heading_error, segment=env.segment_idx,
                width_m=env.plan.segment_widths[env.segment_idx],
                body_excess_m=max(abs(lat) - env.plan.segment_widths[index] / 2 for _, lat, index in corners),
                light=env.light_state, light_distance_m=env.dist_light, observation=observation,
                action=action, teacher_action=env.teacher_action(),
                reference=[env.position_at(env.station + ahead) for ahead in d.route.PREVIEW_M])


def run_case(scenario, route_id, driver, model):
    global shared_env
    start = time.perf_counter()
    if shared_env is None or not args.reuse_environment:
        env = test_module.OttawaTestEnv(scenario, route_id=route_id)
        env.config["force_destroy"] = True
        if args.reuse_environment:
            shared_env = env
    else:
        env = shared_env
        _, settings, data, selected = test_module.load_scenario(scenario)
        saved, seed = next((route, seed) for route, seed in selected if route["route_id"] == route_id)
        plan = env_module.plan_saved_route(env.net, saved["edges"], start_offset=saved["start_offset_m"])
        assert list(plan.edge_ids) == saved["edges"] and list(plan.lane_ids) == saved["lane_ids"]
        assert abs(plan.length_m - saved["length_m"]) < 1e-6
        assert len(plan.signals) == saved["signal_links"] and len(plan.lane_changes) == saved["lane_changes"]
        env.saved_route, env.episode_seed = saved, seed
        env.scenario_settings, env.test_route_data = settings, data
        env.traffic, env.density = settings["traffic"], settings["density"]
        if env.population is not None:
            env.population.density = env.density
            env.population.settings = env_module.dense.DENSITY_SETTINGS[env.density]
        env.set_route(plan)
        env.ottawa_plan = plan
        if env.sumo_running:
            env_module.dense.junction.libsumo.close()
            env.sumo_running = False
    history = deque(maxlen=TRACE_STEPS)
    failures, npc_issues = set(), set()
    first_issue = None
    try:
        observation, info = env.reset()
        maximum_steps = int(env.config["horizon"])
        terminated = truncated = False
        total_reward = 0.0
        for step in range(1, maximum_steps + 1):
            action = env.teacher_action() if driver == "teacher" else model.predict(observation, deterministic=True)[0]
            history.append(clean(snapshot(env, observation, action)))
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            failures.update(key for key in FAILURE_KEYS if info.get(key))
            if info.get("had_overspeed"):
                failures.add("overspeed")
            npc_issues.update(key for key in NPC_KEYS if info.get(key))
            if failures and first_issue is None:
                first_issue = dict(step=step, failures=sorted(failures), state=clean(snapshot(env, observation, action)))
            if step % PROGRESS_INTERVAL == 0:
                print("PROGRESS", scenario, route_id, driver, step, round(env.station), round(env.length), flush=True)
            if terminated or truncated:
                break
        if truncated or not terminated:
            failures.add("timeout")
        if info.get("failed") and not failures:
            failures.add("unspecified_environment_failure")
        passed = bool(info.get("arrived") and not failures)
        low, high = env.segment(env.station - 30), env.segment(env.station + 30) + 1
        return clean(dict(scenario=scenario, route_id=route_id, driver=driver, seed=env.episode_seed,
            path_length_m=env.length, maximum_steps=maximum_steps, steps=step,
            simulated_time_s=step * env_module.dense.route.DRIVE_DT_S, remaining_m=env.length-env.station,
            arrived=bool(info.get("arrived")), ego_success=passed, failures=sorted(failures), npc_issues=sorted(npc_issues),
            terminated=terminated, truncated=truncated, first_issue=first_issue, total_reward=total_reward,
            terminal_info=info, terminal_trace=list(history) if not passed else list(history)[-5:],
            geometry_window=dict(stations=env.stations[low:high+1], points=env.points[low:high+1],
                                 widths=env.plan.segment_widths[low:high]),
            wall_s=time.perf_counter()-start))
    finally:
        if not args.reuse_environment:
            env.close()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scenario", default="long_none")
parser.add_argument("--routes", nargs="+")
parser.add_argument("--drivers", nargs="+", choices=("sac", "teacher"), default=["sac"])
parser.add_argument("--jobs", type=Path)
parser.add_argument("--reuse-environment", action="store_true")
parser.add_argument("--model", type=Path, default=ROOT.parent / "models/sac_body_control_10k.zip")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(EXPERIMENTS))
adapter = EXPERIMENTS / "ottawa_env.py"
spec = importlib.util.spec_from_file_location("ottawa_env", adapter)
env_module = importlib.util.module_from_spec(spec)
sys.modules["ottawa_env"] = env_module
spec.loader.exec_module(env_module)
import test_env as test_module

env_module.dense.torch.set_num_threads(1)
jobs = json.loads(args.jobs.read_text())["jobs"] if args.jobs else [
    dict(scenario=args.scenario, route_id=route_id, driver=driver)
    for route_id in (args.routes or [route[0]["route_id"] for route in test_module.load_scenario(args.scenario)[3]])
    for driver in args.drivers]
model = env_module.dense.SAC.load(args.model, device="cpu") if any(job["driver"] == "sac" for job in jobs) else None
runtime = ("train_sac_route.py", "train_sac_route_traffic.py", "train_sac_city_traffic.py",
           "train_sac_dense_traffic.py", "train_sac_signals.py", "merge_geometry.py")
if model is not None and type(model.policy).__module__ == "train_sac_body_control":
    runtime += ("train_sac_body_control.py",)
hashes = {name: digest(ROOT / name) for name in runtime}
config_hashes = {path.name: digest(path) for path in sorted((EXPERIMENTS / "configs").glob("*.json"))}
report = dict(status="running", adapter_sha256=digest(adapter), runner_sha256=digest(__file__),
              reused_environment=args.reuse_environment,
              test_loader_sha256=digest(EXPERIMENTS / "test_env.py"), source_sha256=hashes,
              map_sha256=digest(ROOT / "ottawa_centretown/map/centretown.net.xml"),
              routes_sha256=digest(EXPERIMENTS / "routes/test_routes.json"), model_sha256=digest(args.model),
              config_sha256=config_hashes,
              model_timesteps=model.num_timesteps if model is not None else None, jobs=jobs, rows=[])
args.output.parent.mkdir(parents=True, exist_ok=True)
shared_env = None
try:
    for job in jobs:
        row = run_case(**job, model=model)
        report["rows"].append(row)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("RESULT", job, row["ego_success"], row["failures"], row["simulated_time_s"], flush=True)
finally:
    if shared_env is not None:
        shared_env.close()
assert hashes == {name: digest(ROOT / name) for name in runtime}
assert report["adapter_sha256"] == digest(adapter)
assert report["runner_sha256"] == digest(__file__)
assert report["test_loader_sha256"] == digest(EXPERIMENTS / "test_env.py")
assert report["map_sha256"] == digest(ROOT / "ottawa_centretown/map/centretown.net.xml")
assert report["routes_sha256"] == digest(EXPERIMENTS / "routes/test_routes.json")
assert report["model_sha256"] == digest(args.model)
assert config_hashes == {path.name: digest(path) for path in sorted((EXPERIMENTS / "configs").glob("*.json"))}
report.update(status="complete", episodes=len(report["rows"]), successes=sum(row["ego_success"] for row in report["rows"]))
args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
print("COMPLETE", report["successes"], report["episodes"], flush=True)
