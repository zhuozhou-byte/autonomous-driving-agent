"""Run one fixed test episode and save its outcome."""

import argparse
import math
from datetime import datetime, timezone

from test_env import OttawaTestEnv, SCENARIOS, load_scenario
from ottawa_env import EXPERIMENT_DIR, PROJECT_DIR, ENVIRONMENT_VERSION, dense
from result_store import result_path, save_result, expected_hashes, evaluation_lock

FAILURE_KEYS = (
    "collision", "out_of_lane", "wrong_way", "red_violation",
    "yellow_violation", "goal_overshoot", "yield_violation",
    "following_violation", "headway_violation"
)
NPC_KEYS = ("npc_collision", "npc_red_violation", "npc_yellow_violation", "npc_out_of_lane")
METRIC_KEYS = (
    "endpoint_distance_m", "signals_crossed", "spawned", "lead_spawned",
    "cross_spawned", "peak_active", "cross_encounters", "mean_active_npcs",
    "min_gap_m", "min_time_headway_s", "min_clearance_m"
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_value(value):
    """Convert scalar metrics to JSON values; use null for non-finite numbers."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_episode(scenario_name, driver, route_id):
    """Run and save one episode while preventing simultaneous writes."""
    with evaluation_lock():
        return _run_episode(scenario_name, driver, route_id)


def _run_episode(scenario_name, driver, route_id):
    """Run the selected driver and record outcomes"""
    common, scenario, data, selected = load_scenario(scenario_name)
    matches = [(route, seed) for route, seed in selected if route["route_id"] == route_id]
    if len(matches) != 1:
        raise ValueError(f"Route {route_id} does not belong to {scenario_name}.")

    saved_route, seed = matches[0]
    model_file = PROJECT_DIR / "models" / "sac_dense_traffic.zip"
    output_file = result_path(scenario_name, driver)

    result = {
        "schema_version": 1,
        "status": "running",
        "started_at_utc": utc_now(),
        "scenario": scenario_name,
        "route_id": route_id,
        "route_group": saved_route["group"],
        "driver": driver,
        "seed": seed,
        "traffic": scenario["traffic"],
        "density": scenario["density"],
        "environment_version": ENVIRONMENT_VERSION,
        "file_sha256": expected_hashes(common, scenario, driver),
        "path_length_m": saved_route["length_m"],
        "planned_signal_links": saved_route["signal_links"],
        "planned_lane_changes": saved_route["lane_changes"],
        "arrived": False,
        "ego_success": None,
        "background_status": "not_assessed",
        "failures": [],
        "npc_issues": [],
        "first_issue_events": [],
        "steps": 0,
        "simulated_time_s": 0.0
    }

    save_result(output_file, result, create=True)

    env = None
    failures, npc_issues = set(), set()
    info = {}

    try:
        env = OttawaTestEnv(scenario_name, route_id=route_id)
        observation, info = env.reset()

        if not env.observation_space.contains(observation):
            raise RuntimeError("Initial observation is outside the observation space.")

        model = None
        if driver == "sac":
            model = dense.SAC.load(str(model_file), device="cpu")
            if model.observation_space != env.observation_space or model.action_space != env.action_space:
                raise RuntimeError("Model and environment spaces do not match.")

        dt = dense.route.DRIVE_DT_S
        maximum_steps = int(env.config["horizon"])
        result["maximum_simulated_time_s"] = maximum_steps * dt
        terminated = truncated = False

        print(f"Scenario: {scenario_name} | Route: {route_id} | Driver: {driver}")
        print(f"Seed: {seed} | Maximum simulated time: {maximum_steps * dt:.1f} s")
        print(f"Result: {output_file}", flush=True)

        for step in range(1, maximum_steps + 1):
            action = env.teacher_action() if model is None else model.predict(observation, deterministic=True)[0]
            observation, reward, terminated, truncated, info = env.step(action)

            new_failures = {key for key in FAILURE_KEYS if info.get(key)} - failures
            if info.get("had_overspeed") and "overspeed" not in failures:
                new_failures.add("overspeed")
            new_npc_issues = {key for key in NPC_KEYS if info.get(key)} - npc_issues

            if new_failures or new_npc_issues:
                result["first_issue_events"].append({
                    "time_s": round(step * dt, 2),
                    "ego_failures": sorted(new_failures),
                    "npc_issues": sorted(new_npc_issues),
                    "ego_position": [float(value) for value in env.vehicle.position[:2]],
                    "remaining_m": float(env.length - env.station)
                })

            failures.update(new_failures)
            npc_issues.update(new_npc_issues)
            result.update({
                "steps": step,
                "simulated_time_s": round(step * dt, 2),
                "remaining_m": float(env.length - env.station),
                "arrived": bool(info.get("arrived")),
                "failures": sorted(failures),
                "npc_issues": sorted(npc_issues)
            })
            result.update({key: json_value(info.get(key)) for key in METRIC_KEYS})

            if step % 100 == 0 or terminated or truncated:
                save_result(output_file, result)
                print(f"Time: {step * dt:.1f} s | Remaining: {result['remaining_m']:.1f} m | Speed: {env.vehicle.speed:.2f} m/s", flush=True)

            if terminated or truncated:
                break

        if truncated or not terminated:
            failures.add("timeout")
        if info.get("failed") and not failures:
            failures.add("unspecified_environment_failure")

        result.update({
            "status": "completed",
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "failures": sorted(failures),
            "ego_success": bool(result["arrived"] and not failures),
            "background_status": "review_required" if npc_issues else "no_detected_issue"
        })

    except (Exception, KeyboardInterrupt) as error:
        result["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        result["error"] = f"{type(error).__name__}: {error}"
        result["ego_success"] = None
        result["background_status"] = "not_assessed"
        raise
    finally:
        try:
            if env is not None:
                env.close()
        except Exception as error:
            result["cleanup_error"] = f"{type(error).__name__}: {error}"
        finally:
            result["finished_at_utc"] = utc_now()
            save_result(output_file, result)

    print("\nEpisode result:")
    print(f"Arrived: {result['arrived']}")
    print(f"Ego success: {result['ego_success']}")
    print(f"Failures: {result['failures']}")
    print(f"Background status: {result['background_status']}")
    print(f"Background issues: {result['npc_issues']}")
    print(f"Simulated time: {result['simulated_time_s']:.1f} s")
    print(f"Saved: {output_file}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--driver", choices=("teacher", "sac"), required=True)
    parser.add_argument("--route", required=True)
    args = parser.parse_args()
    run_episode(args.scenario, args.driver, args.route)


if __name__ == "__main__":
    main()