"""Evaluate a frozen SAC checkpoint on explicit SUMO routes and retain failure evidence."""

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from collections import deque
from pathlib import Path

FLAGS = (
    "collision", "out_of_lane", "wrong_way", "red_violation", "yellow_violation", "had_overspeed",
    "following_violation", "headway_violation", "yield_violation", "npc_collision", "npc_out_of_lane",
    "npc_red_violation", "npc_yellow_violation", "blocked_entry_violation", "npc_blocked_entry_violation",
    "closure_stop_violation", "closed_road_violation", "npc_closure_stop_violation", "npc_closed_road_violation",
    "goal_overshoot",
)
RUNTIME_FILES = ("train_sac_dense_traffic.py", "train_sac_city_traffic.py", "train_sac_route.py",
                 "train_sac_route_traffic.py", "train_sac_signals.py")
TRACE_STEPS = 60
PROGRESS_INTERVAL = 1000
MAX_STEPS = 15000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def state(d, env, obs):
    i = env.segment_idx
    v = env.vehicle
    lead = env.nearest_lead()
    return clean(dict(
        time_s=env.elapsed, station_m=env.station, position=v.position, speed_mps=v.speed,
        lateral_m=env.lateral, heading_error_rad=math.atan2(math.sin(env.heading_error), math.cos(env.heading_error)),
        lane_width_m=env.plan.segment_widths[i], segment=i,
        speed_limit_mps=env.speed_limit, target_speed_mps=env.target_speed,
        light=env.light_state, light_distance_m=env.dist_light, should_stop=env.should_stop,
        observation=obs, teacher_action=env.teacher_action(),
        lead=None if lead is None else env.lead_state(lead),
        conflict=env.conflict_state, active_npcs=len(env.population.active),
    ))


def geometry_evidence(d, env):
    lo, hi = env.segment(env.station - 20), env.segment(env.station + 25) + 2
    corners = list(d.junction.vehicle_corners(env.vehicle))
    nearby = []
    for driver in env.population.active:
        distance = float(d.np.linalg.norm(driver.vehicle.position - env.vehicle.position))
        if distance < 35:
            nearby.append(dict(kind=driver.kind, position=driver.vehicle.position, speed_mps=driver.speed,
                               clearance_m=d.traffic.rectangle_clearance(env.vehicle, driver.vehicle),
                               corners=list(d.junction.vehicle_corners(driver.vehicle))))
    npc_failures = []
    for driver in env.population.active:
        flags = [k for k in ("collision", "out_of_lane", "red_violation", "yellow_violation") if getattr(driver, k)]
        if flags:
            geom = driver.geometry
            begin, end = geom.segment(driver.station - 10), geom.segment(driver.station + 15) + 2
            npc_failures.append(dict(kind=driver.kind, flags=flags, station_m=driver.station,
                                     position=driver.vehicle.position, speed_mps=driver.speed,
                                     boundary_excess_m=driver.max_boundary_excess_m,
                                     corners=list(d.junction.vehicle_corners(driver.vehicle)),
                                     route_points=geom.points[begin:end]))
    return clean(dict(route_points=env.points[lo:hi], route_stations=env.stations[lo:hi],
                      widths=env.plan.segment_widths[lo:hi-1], ego_corners=corners,
                      corner_projections=[env.project(p, env.station) for p in corners], nearby_vehicles=nearby,
                      npc_failures=npc_failures, active_crossings=[dict(kind=x.kind, station=x.station,
                                            junction_id=getattr(x, "junction_id", None))
                                        for x in env.population.active if x.kind == "cross"]))


def run_case(d, model, fixture, map_path, traffic, controller, max_steps):
    env = None
    planning = False
    started = time.perf_counter()
    row = dict(case_id=fixture["case_id"], traffic=traffic, controller=controller,
               fixture=fixture, map_sha256=digest(map_path), passed=False)
    try:
        env = d.DenseTrafficEnv(map_path, traffic=traffic, density=fixture.get("density", "dense"),
                                exit_queue=fixture.get("exit_queue", False))
        planning = True
        plan = d.route.plan_route(env.net, fixture["start"], fixture["end"],
                                  start_offset=fixture.get("start_offset"), end_offset=fixture.get("end_offset"),
                                  turn_penalty_m=fixture.get("turn_penalty_m", d.route.TURN_PENALTY_M))
        planning = False
        env.set_route(plan)
        obs, _ = env.reset(seed=fixture["seed"])
        history = {name: False for name in FLAGS}
        tail, sampled, first, bins = deque(maxlen=TRACE_STEPS), [], None, {}
        first_occurrences, new_flag_events = {}, []
        total_reward, maximum_lateral = 0., 0.
        maximum_speed_excess, minimum_clearance = 0., math.inf
        ended = truncated = False
        info = {}
        for step in range(1, min(max_steps, env.config["horizon"] + 1) + 1):
            before = state(d, env, obs)
            sac_action, _ = model.predict(obs, deterministic=True)
            action = sac_action.copy()
            teacher = env.teacher_action()
            if controller == "teacher_steer":
                action[0] = teacher[0]
            elif controller == "teacher":
                action = teacher
            obs, reward, ended, truncated, info = env.step(action)
            total_reward += float(reward)
            current = {key: bool(info.get(key, False)) for key in FLAGS}
            history = {key: history[key] or current[key] for key in FLAGS}
            after = state(d, env, obs)
            record = dict(step=step, before=before, sac_action=sac_action.tolist(), applied_action=action.tolist(),
                          reward=float(reward), after=after, flags=[k for k, v in current.items() if v])
            tail.append(record)
            new_flags = [key for key, value in current.items() if value and key not in first_occurrences]
            if new_flags:
                event_index = len(new_flag_events)
                new_flag_events.append(dict(flags=new_flags, step=step, time_s=env.elapsed,
                                            station_m=env.station, trace=list(tail), geometry=geometry_evidence(d, env)))
                first_occurrences.update({key: event_index for key in new_flags})
            maximum_lateral = max(maximum_lateral, abs(env.lateral))
            maximum_speed_excess = max(maximum_speed_excess, env.vehicle.speed - env.speed_limit)
            minimum_clearance = min(minimum_clearance, env.min_clearance_m)
            segment = bins.setdefault(str(int(env.station // 100) * 100), dict(steps=0, max_lateral_m=0.,
                max_speed_mps=0., steer_difference_sum=0., min_width_m=math.inf))
            segment["steps"] += 1
            segment["max_lateral_m"] = max(segment["max_lateral_m"], abs(env.lateral))
            segment["max_speed_mps"] = max(segment["max_speed_mps"], env.vehicle.speed)
            segment["steer_difference_sum"] += abs(float(sac_action[0] - teacher[0]))
            segment["min_width_m"] = min(segment["min_width_m"], float(env.plan.segment_widths[env.segment_idx]))
            if step % 25 == 0:
                sampled.append(dict(t=env.elapsed, s=env.station, xy=env.vehicle.position.tolist(),
                                    speed=env.vehicle.speed, lateral=env.lateral))
            if first is None and any(current.values()):
                first = dict(step=step, flags=[k for k,v in current.items() if v], trace=list(tail),
                             geometry=geometry_evidence(d, env))
            if step % PROGRESS_INTERVAL == 0:
                print("PROGRESS", fixture["case_id"], traffic, controller, step, round(env.station), round(env.length), flush=True)
            if ended or truncated:
                break
        for segment in bins.values():
            segment["mean_steer_difference"] = segment.pop("steer_difference_sum") / segment["steps"]
        budget_exhausted = not ended and not truncated
        row.update(passed=bool(info.get("arrived") and not any(history.values()) and not budget_exhausted),
                   arrived=bool(info.get("arrived")), steps=step, simulation_s=env.elapsed,
                   final_station_m=env.station, route_length_m=env.length, route_completion=min(1., env.station / env.length),
                   signals=len(env.signals), junctions=len(plan.junctions), goal_error_m=info.get("endpoint_distance_m"),
                   flags=history, ended=ended, truncated=truncated, budget_exhausted=budget_exhausted,
                   max_lateral_m=maximum_lateral, max_speed_excess_mps=maximum_speed_excess,
                   min_clearance_m=minimum_clearance, total_reward=total_reward,
                   first_violation=first, first_occurrences=first_occurrences, new_flag_events=new_flag_events,
                   terminal_trace=list(tail), terminal_info=info, progress_bins=bins,
                   sampled_trajectory=sampled, final_geometry=geometry_evidence(d, env))
    except d.route.RouteUnavailableError as exc:
        if planning:
            row.update(planning_rejected=True, rejection_reason=str(exc), arrived=False, steps=0,
                       simulation_s=0.0, flags={key: False for key in FLAGS})
        else:
            row["error"] = traceback.format_exc()
    except Exception:
        row["error"] = traceback.format_exc()
    finally:
        if env is not None:
            env.close()
        row["wall_s"] = time.perf_counter() - started
    return clean(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--traffic", nargs="+", choices=("none", "mixed", "cross", "queue"), default=("none", "mixed"))
    parser.add_argument("--controller", choices=("sac", "teacher_steer", "teacher"), default="sac")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    import train_sac_dense_traffic as d
    d.torch.set_num_threads(1)
    source = {name: digest(args.project / name) for name in RUNTIME_FILES}
    model_path = d.MODEL_FILE
    model = d.SAC.load(model_path, device="cpu")
    data = json.loads(args.fixtures.read_text())
    fixtures = data["fixtures"]
    report = dict(status="running", source_sha256=source, checkpoint_sha256=digest(model_path),
                  checkpoint_timesteps=model.num_timesteps, evaluator_sha256=digest(__file__),
                  fixture_sha256=digest(args.fixtures), rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for fixture in fixtures:
        if args.cases and fixture["case_id"] not in args.cases:
            continue
        map_path = Path(fixture["map"])
        if not map_path.is_absolute():
            map_path = args.fixtures.resolve().parent / map_path
        for traffic in args.traffic:
            row = run_case(d, model, fixture, map_path, traffic, args.controller, args.max_steps)
            report["rows"].append(row)
            args.output.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + "\n")
            print("RESULT", fixture["case_id"], traffic, args.controller, row["passed"],
                  row.get("final_station_m"), [k for k,v in row.get("flags", {}).items() if v], row.get("error", ""), flush=True)
    assert source == {name: digest(args.project / name) for name in RUNTIME_FILES}
    report.update(status="complete", passed=sum(r["passed"] for r in report["rows"]), episodes=len(report["rows"]))
    args.output.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + "\n")
    print("COMPLETE", report["passed"], "/", report["episodes"], flush=True)


if __name__ == "__main__":
    main()
